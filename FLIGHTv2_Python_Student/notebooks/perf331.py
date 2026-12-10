"""perf331 -- point-mass aircraft performance for MAE 331.

Reference implementation for the performance labs (L8 jet, L9 propeller).  The
labs derive every equation longhand in the cell and then assert the result
against this module, the way the atmosphere lab asserts against ``ussa1976.py``.
This file is therefore the *referee*, not the working code: it is deliberately
plain, numpy-only, and short enough to read end to end.

    from perf331 import *
    ac = MB339();   print(ac.LDmax, kt(V_corner(ac)))
    tr = light_trainer();  print(tr.prop.efficiency(50.0, 0.0))

Two propulsion types, one set of performance functions.  ``Aircraft`` carries a
quadratic polar and a ``prop``; with ``prop=None`` it is the flat-thrust jet of
the original lecture notes and every MB 339 number is unchanged.  Attach a
``Propeller`` and thrust comes from actuator-disk momentum theory instead, which
is what removes the T = eta P / V singularity at V = 0.

**Signature change from the 2022 version.**  ``Aircraft.thrust`` now takes
``(V, h)``, because a propeller's thrust depends on speed.  Old code calling
``ac.thrust(h)`` raises TypeError immediately rather than silently reading the
altitude as an airspeed.

Certification is out of scope by decision -- it belongs to the follow-on course.
There are no FAR gradient, Loftin or wing-loading-limit constraint modes here,
and the obstacle height in ``FieldParams`` is a screen height, not a regulation.
"""
import numpy as np
from dataclasses import dataclass, replace

# ----------------------------------------------------------------------
# units and constants
# ----------------------------------------------------------------------
G0   = 9.80665                    # m/s^2
KT   = 1852.0 / 3600.0            # m/s per knot          = 0.5144444...
FT   = 0.3048                     # m per foot            (exact)
LBF  = 0.45359237 * G0            # N per pound force     = 4.44822161...
FPM  = FT / 60.0                  # m/s per foot/minute   = 0.00508
HP   = 76.0402249 * G0            # W per horsepower       = 745.69987...
PSF  = LBF / FT ** 2              # N/m^2 per lb/ft^2     = 47.8802589...

# Air, and sea level.  RHO0 is DERIVED, not quoted: the 2022 version divided by
# a hardcoded 1.225 while computing rho from these same three constants, which
# gave sigma(0) = 1.0000003 instead of 1.  sigma(0) = 1 is an identity, and a
# reference module that misses it by 3e-7 makes every check on the lapse either
# loose or wrong.  The fix moves every lapse-derived MB 339 number by 2.6e-7
# relative -- six figures below anything the lecture quotes.
R_AIR = 287.0528                  # J/(kg K)
GAMMA = 1.4
T0    = 288.15                    # K
P0    = 101325.0                  # Pa
RHO0  = P0 / (R_AIR * T0)         # 1.2250003 kg/m^3
A0    = np.sqrt(GAMMA * R_AIR * T0)

def kt(v):   return v / KT
def fpm(v):  return v / FPM
def lbf(f):  return f / LBF
def hp(p):   return p / HP
def psf(w):  return w / PSF


# ----------------------------------------------------------------------
# ISA atmosphere
# ----------------------------------------------------------------------
def isa(h):
    """International Standard Atmosphere to 20 km.

    h : geometric altitude [m] (scalar or array)
    returns T [K], p [Pa], rho [kg/m^3], a [m/s]
    """
    h  = np.asarray(h, dtype=float)
    RE = 6356766.0
    H  = RE * h / (RE + h)                 # geopotential altitude
    R, g, L = R_AIR, G0, 0.0065
    T11 = T0 - L * 11000.0                 # 216.65 K
    p11 = P0 * (T11 / T0) ** (g / (R * L))

    T = np.where(H < 11000.0, T0 - L * H, T11)
    p = np.where(H < 11000.0,
                 P0 * np.clip(T / T0, 1e-6, None) ** (g / (R * L)),
                 p11 * np.exp(-g * (H - 11000.0) / (R * T11)))
    rho = p / (R * T)
    a   = np.sqrt(GAMMA * R * T)
    return T, p, rho, a

def rho_of(h):  return isa(h)[2]
def a_of(h):    return isa(h)[3]
def sigma(h):   return isa(h)[2] / RHO0
def mach(V, h): return np.asarray(V, float) / a_of(h)


# ----------------------------------------------------------------------
# a 1-D maximiser, so the numerical answers do not need scipy
#
# Kept dependency-free on purpose.  The labs cross-check their closed forms with
# scipy.optimize; if this module used scipy too, the two routes would share an
# implementation and the check would be weaker than it looks.
# ----------------------------------------------------------------------
def golden_max(f, a, b, tol=1e-8, maxiter=300):
    """(x, f(x)) at the maximum of a unimodal f on [a, b].  Golden section."""
    invphi = 0.6180339887498949
    a, b = float(a), float(b)
    c, d = b - invphi * (b - a), a + invphi * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(maxiter):
        if b - a < tol * max(1.0, abs(a) + abs(b)):
            break
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = f(d)
    x = 0.5 * (a + b)
    return x, f(x)


def bisect_root(f, lo, hi, tol=1e-12, maxiter=200):
    """Root of a monotone f on [lo, hi].  Scalar; bisection."""
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0.0:
        raise ValueError(f"f(lo) and f(hi) must straddle zero "
                         f"(got {flo:g}, {fhi:g})")
    for _ in range(maxiter):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm == 0.0 or 0.5 * (hi - lo) < tol:
            return mid
        if flo * fm < 0.0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------
# propulsion
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Jet:
    """Turbojet / turbofan.  Thrust does not depend on speed.

    T_sl    installed sea-level static thrust [N]
    lapse   T = T_sl sigma^lapse.  1.0 is the lecture default.
    cT      thrust specific fuel consumption [1/s], weight basis
    """
    T_sl: float = 21800.0
    lapse: float = 1.0
    cT: float = 2.5e-4
    name: str = "jet"

    def thrust(self, V, h):
        return self.T_sl * sigma(h) ** self.lapse * np.ones_like(
            np.asarray(V, dtype=float))

    @property
    def is_prop(self):
        return False


@dataclass(frozen=True)
class Propeller:
    """Piston or turboprop driving a propeller, via the ideal actuator disk.

    P_sl        installed sea-level shaft power [W]
    D           propeller diameter [m]
    eta_inst    installed efficiency applied to the ideal disk thrust
    lapse       P = P_sl sigma^lapse.  1.0 normally aspirated piston.
    cP          brake-power specific fuel consumption [1/m], weight basis.
                0.45 lb/(hp h) = 7.46e-7 1/m.

    **eta_inst is not the propulsive efficiency, and confusing the two is the
    single most expensive error in this file.**  eta_inst multiplies the *ideal
    disk thrust*; the propulsive efficiency is eta_p = T V / P, and eta_inst is
    only its high-speed asymptote.  For the light trainer eta_inst is 0.80 while
    eta_p is 0.68 at minimum-drag speed and 0.49 at 20 m/s.  Sizing an engine on
    eta_inst under-sizes it by about 23 %, worst exactly where it hurts -- on the
    climb requirement.  Use ``efficiency(V, h)``.

    Why the disk at all: T = eta P / V diverges as V -> 0, and a takeoff
    calculation starts there.  Momentum and energy across a disk of area A give

        P = 2 rho A (V + w)^2 w ,       T = 2 rho A (V + w) w

    which is finite at V = 0, tends to P/V at high speed, and needs the diameter
    as an extra input.  The diameter is therefore physics, not bookkeeping: it
    sets the static thrust, which is why a trainer's propeller is as large as
    ground clearance allows.
    """
    P_sl: float = 134 * HP
    D: float = 1.93
    eta_inst: float = 0.80
    lapse: float = 1.0
    cP: float = 7.46e-7
    name: str = "propeller"

    @property
    def is_prop(self):
        return True

    @property
    def A_disk(self):
        return 0.25 * np.pi * self.D ** 2

    def shaft_power(self, h):
        return self.P_sl * sigma(h) ** self.lapse

    def induced_velocity(self, V, h):
        """w [m/s] from P = 2 rho A (V + w)^2 w.

        f(w) is strictly increasing for w > 0 -- df/dw = 2 rho A (V+w)(V+3w) --
        so bisection is unconditionally safe and vectorizes over V and h.  The
        static limit w = (P / 2 rho A)^(1/3) is exact and is used to bracket.
        """
        V = np.abs(np.asarray(V, dtype=float))
        rho = np.asarray(rho_of(h), dtype=float)
        P = np.asarray(self.shaft_power(h), dtype=float)
        V, rho, P = np.broadcast_arrays(V, rho, P)
        c = 2.0 * rho * self.A_disk
        w_static = (P / c) ** (1.0 / 3.0)
        lo = np.zeros_like(w_static)
        # w is largest at V = 0, so the static value brackets from above; a
        # little headroom costs nothing and guards against round-off.
        hi = w_static * 1.000001 + 1e-12
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            too_small = c * (V + mid) ** 2 * mid < P
            lo = np.where(too_small, mid, lo)
            hi = np.where(too_small, hi, mid)
        w = 0.5 * (lo + hi)
        return w if w.ndim else float(w)

    def thrust(self, V, h):
        V = np.abs(np.asarray(V, dtype=float))
        rho = np.asarray(rho_of(h), dtype=float)
        w = np.asarray(self.induced_velocity(V, h), dtype=float)
        T = self.eta_inst * 2.0 * rho * self.A_disk * (V + w) * w
        return T if T.ndim else float(T)

    def efficiency(self, V, h):
        """Realized propulsive efficiency eta_p = T V / P_shaft."""
        V = np.asarray(V, dtype=float)
        P = np.asarray(self.shaft_power(h), dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.where(P > 0, np.asarray(self.thrust(V, h)) * V / P, 0.0)
        return e if e.ndim else float(e)


# ----------------------------------------------------------------------
# aircraft
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Aircraft:
    """Point-mass aircraft with a quadratic drag polar CD = CD0 + k1 CL + k2 CL^2.

    ``prop=None`` keeps the flat-thrust jet of the original lecture notes, using
    T_sl / lapse / cT below, so every MB 339 number is bit-for-bit what it was.
    Pass ``prop=Jet(...)`` or ``prop=Propeller(...)`` for anything else.
    """
    W:      float                 # weight [N]
    S:      float                 # reference area [m^2]
    CD0:    float
    k2:     float
    k1:     float = 0.0
    CLmax:  float = 1.4
    CLmin:  float = -0.7          # negative-lift stall (for the V-n diagram)
    n_lim:  float = 8.0           # positive limit load factor
    n_lim_neg: float = -4.0
    T_sl:   float = 21800.0       # installed sea-level static thrust [N]
    lapse:  float = 1.0           # T(h) = T_sl (rho/rho_sl)^lapse
    cT:     float = 2.5e-4        # thrust specific fuel consumption [1/s]
    VNE:    float = 520 * KT      # never-exceed speed [m/s TAS]
    M_max:  float = None          # Mach limit on V_limit; None -> no Mach cap
    name:   str = "aircraft"
    # -- added for the labs
    prop:   object = None         # Jet or Propeller; None -> the fields above
    b:      float = None          # span [m], for the ground-effect factor
    CLmax_TO: float = None        # takeoff flap; None -> 1.45 x clean
    CLmax_LD: float = None        # landing flap; None -> 1.80 x clean
    oew:    float = None          # operating empty weight [N]
    max_payload: float = None     # [N]
    fuel_weight: float = None     # usable fuel weight [N]
    mtow:   float = None          # [N]

    # ---- basic geometry / loading
    @property
    def WS(self):  return self.W / self.S            # wing loading [N/m^2]

    @property
    def AR(self):
        """Aspect ratio, or None when no span was given."""
        return None if self.b is None else self.b ** 2 / self.S

    @property
    def is_prop(self):
        return self.prop is not None and self.prop.is_prop

    def at_weight(self, W):
        """A copy at a different weight.  The aircraft is frozen; make variants."""
        return replace(self, W=float(W))

    def CD(self, CL):
        CL = np.asarray(CL, dtype=float)
        return self.CD0 + self.k1 * CL + self.k2 * CL ** 2

    def LD(self, CL):
        CL = np.asarray(CL, dtype=float)
        return CL / self.CD(CL)

    # ---- the shifted-form equivalents
    #
    # Two conventions are in circulation and mixing them is the commonest error
    # with a cambered polar:
    #
    #   expanded  CD = CD0  + k1 CL + k2 CL^2      CD0   is ZERO-LIFT drag
    #   shifted   CD = CDmin + k (CL - CL_minD)^2  CDmin is MINIMUM drag
    #
    # They coincide only when k1 = 0.
    @property
    def CL_minD(self):
        """CL at which CD is least.  Zero only for an uncambered polar."""
        return -self.k1 / (2.0 * self.k2)

    @property
    def CDmin(self):
        return self.CD0 - self.k1 ** 2 / (4.0 * self.k2)

    # ---- the three polar optima (general, k1 may be non-zero)
    @property
    def CL_LDmax(self):
        """CL for maximum L/D.  Parasite drag = induced drag."""
        return np.sqrt(self.CD0 / self.k2)

    @property
    def LDmax(self):
        return 1.0 / (self.k1 + 2.0 * np.sqrt(self.k2 * self.CD0))

    @property
    def CL_minROD(self):
        """CL maximizing CL^{3/2}/CD  ->  minimum rate of descent / best endurance (prop)."""
        return (self.k1 + np.sqrt(self.k1 ** 2 + 12 * self.k2 * self.CD0)) / (2 * self.k2)

    @property
    def CL_bestrange(self):
        """CL maximizing CL^{1/2}/CD  ->  best range for a jet at constant altitude."""
        return (-self.k1 + np.sqrt(self.k1 ** 2 + 12 * self.k2 * self.CD0)) / (6 * self.k2)

    def lam(self, CL):
        """Ratio of induced to parasite drag, k2 CL^2 / CD0.

        Exactly 3, 1 and 1/3 at minimum sink, best L/D and best jet range -- for
        an UNCAMBERED polar.  Only the middle one survives camber, and it
        survives because CL_LDmax is *defined* by CD0 = k2 CL^2.
        """
        return self.k2 * np.asarray(CL, dtype=float) ** 2 / self.CD0

    # ---- high-lift configurations
    #: Multiples of the clean CLmax, used only when the flapped values are absent.
    CLMAX_FLAP_FACTORS = {"takeoff": 1.45, "landing": 1.80}

    def CLmax_for(self, config="clean"):
        """Clean, takeoff or landing CLmax.  Never flaps an already-flapped value."""
        if config == "clean":
            return float(self.CLmax)
        given = {"takeoff": self.CLmax_TO, "landing": self.CLmax_LD}
        if config not in given:
            raise ValueError("config must be 'clean', 'takeoff' or 'landing'")
        if given[config] is not None:
            return float(given[config])
        return float(self.CLmax * self.CLMAX_FLAP_FACTORS[config])

    # ---- speeds
    def V_for_CL(self, CL, h, n=1.0):
        """Speed to fly a given CL:  L = nW  =>  1/2 rho V^2 S CL = nW."""
        return np.sqrt(2.0 * n * self.WS / (rho_of(h) * np.asarray(CL, float)))

    def V_limit(self, h):
        """The speed limit [m/s TAS]: VNE, and M_max times the local speed of sound.

        VNE is a constant TRUE airspeed, so without a Mach cap the allowed Mach
        number climbs with altitude as the air cools -- for the MB 339 from 0.79
        at sea level to 0.91 above the tropopause, deep into the drag rise that
        this module's Mach-independent polar cannot represent.  ``M_max`` caps
        it.  It is a MODEL-VALIDITY limit, not a certified M_MO: for the MB 339 it
        is set at 0.82, just above the fastest condition the labs design for
        (the 500 kt cruise at 6 km, M 0.81).  Added 2026-10-04.
        """
        if self.M_max is None:
            return self.VNE if np.ndim(h) == 0 else self.VNE * np.ones_like(
                np.asarray(h, dtype=float))
        lim = np.minimum(self.VNE, self.M_max * a_of(h))
        return float(lim) if np.ndim(lim) == 0 else lim

    # ---- thrust available
    def thrust(self, V, h):
        """Thrust [N] at airspeed V and altitude h.

        NOTE the signature: (V, h).  A propeller's thrust depends on speed, so
        the 2022 one-argument form ``thrust(h)`` is gone rather than silently
        reinterpreted.
        """
        if self.prop is None:
            return self.T_sl * sigma(h) ** self.lapse * np.ones_like(
                np.asarray(V, dtype=float))
        return self.prop.thrust(V, h)

    def shaft_power(self, h):
        """Available shaft power [W].  Propellers only."""
        if not self.is_prop:
            raise TypeError(f"{self.name} has no shaft power -- it is not a "
                            "propeller aircraft")
        return self.prop.shaft_power(h)

    def summary(self):
        d = {"name": self.name, "W [N]": self.W, "S [m^2]": self.S,
             "W/S [N/m^2]": self.WS, "CD0": self.CD0, "k1": self.k1,
             "k2": self.k2, "(L/D)max": self.LDmax, "CLmax": self.CLmax,
             "n_lim": self.n_lim, "VNE [m/s]": self.VNE}
        if self.M_max is not None:
            d["M_max"] = self.M_max
        if self.AR is not None:
            d["aspect ratio"] = self.AR
        if self.is_prop:
            d["P_sl [hp]"] = self.prop.P_sl / HP
            d["W/P [N/W]"] = self.W / self.prop.P_sl
        else:
            d["T_sl [N]"] = float(np.asarray(self.thrust(0.0, 0.0)))
            d["T/W"] = float(np.asarray(self.thrust(0.0, 0.0))) / self.W
        return d


def from_shifted(CDmin, k, CL_minD, **kw):
    """Build the polar fields from  CD = CDmin + k (CL - CL_minD)^2.

    Returns the (CD0, k1, k2) triple to hand to ``Aircraft``:
        CD0 = CDmin + k CL_minD^2,   k1 = -2 k CL_minD,   k2 = k
    """
    return dict(CD0=CDmin + k * CL_minD ** 2, k1=-2.0 * k * CL_minD, k2=k, **kw)


# ----------------------------------------------------------------------
# level flight
# ----------------------------------------------------------------------
def q_dyn(V, h):        return 0.5 * rho_of(h) * np.asarray(V, float) ** 2

def CL_level(ac, V, h, n=1.0):
    return n * ac.W / (q_dyn(V, h) * ac.S)

def drag(ac, V, h, n=1.0):
    """Total drag in steady flight at load factor n."""
    q = q_dyn(V, h)
    CL = n * ac.W / (q * ac.S)
    return q * ac.S * ac.CD(CL)

def drag_split(ac, V, h, n=1.0):
    """(parasite, induced) drag -- the two terms plotted in the deck."""
    q  = q_dyn(V, h)
    CL = n * ac.W / (q * ac.S)
    return q * ac.S * ac.CD0, q * ac.S * (ac.k1 * CL + ac.k2 * CL ** 2)

def power_required(ac, V, h, n=1.0):  return drag(ac, V, h, n) * np.asarray(V, float)

def V_Dmin(ac, h, n=1.0):
    """Speed for minimum drag = maximum L/D."""
    return np.sqrt(2 * n * ac.WS / (rho_of(h) * ac.CL_LDmax))

def V_Pmin(ac, h, n=1.0):
    """Speed for minimum POWER required -- the minimum-sink speed.

    Slower than V_Dmin (0.76 of it for an uncambered polar), and the speed a
    pilot is taught to hold to stay up longest.  Note that minimum drag and
    minimum power are different speeds: P = D V, so the extra factor of V moves
    the stationary point.
    """
    return np.sqrt(2 * n * ac.WS / (rho_of(h) * ac.CL_minROD))

def V_stall(ac, h, n=1.0, config="clean"):
    return np.sqrt(2 * n * ac.WS / (rho_of(h) * ac.CLmax_for(config)))

def V_corner(ac, h=0.0):
    """Corner (maneuver) velocity: stall and structural limits meet."""
    return V_stall(ac, h, n=ac.n_lim)


# ----------------------------------------------------------------------
# glide
# ----------------------------------------------------------------------
def glide(ac, CL, h=0.0):
    """Steady glide at a chosen CL.  Returns V [m/s], gamma [rad, negative], ROD [m/s]."""
    CL = np.asarray(CL, float)
    CD = ac.CD(CL)
    V  = np.sqrt(2 * ac.WS / (rho_of(h) * np.sqrt(CL ** 2 + CD ** 2)))
    gam = -np.arctan2(CD, CL)
    return V, gam, -V * np.sin(gam)

def glide_best_angle(ac, h=0.0):   return glide(ac, ac.CL_LDmax, h)
def glide_min_sink(ac, h=0.0):     return glide(ac, ac.CL_minROD, h)

def glide_range(ac, h):
    """Still-air glide range [m] = h (L/D)max.

    No density anywhere: the glide RATIO is a pure aerodynamic property, so the
    distance does not depend on weight or altitude.  The time aloft does.
    """
    return float(h) * ac.LDmax

def glide_endurance(ac, h, n=400):
    """Time aloft [s] descending at minimum sink from h to the ground.

    dt = -dh / ROD(h), and ROD depends on density, so unlike the range this is
    an integral rather than a division.
    """
    hs = np.linspace(0.0, float(h), n)
    _, _, rod = glide(ac, ac.CL_minROD, hs)
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integ(1.0 / rod, hs))


# ----------------------------------------------------------------------
# turning flight
# ----------------------------------------------------------------------
def bank_from_n(n):        return np.arccos(1.0 / np.asarray(n, float))
def turn_rate(V, n, g=G0): return g * np.sqrt(np.asarray(n, float) ** 2 - 1) / np.asarray(V, float)
def turn_radius(V, n, g=G0):
    V = np.asarray(V, float)
    return V ** 2 / (g * np.sqrt(np.asarray(n, float) ** 2 - 1))

def n_from_radius(V, r, g=G0):
    """Load factor demanded by a given radius -- note the OUTER square."""
    return np.sqrt(1.0 + (np.asarray(V, float) ** 2 / (np.asarray(r, float) * g)) ** 2)

def n_aero(ac, V, h=0.0):
    """Largest load factor the wing can generate at this speed."""
    return q_dyn(V, h) * ac.CLmax / ac.WS

def n_available(ac, V, h=0.0):
    """Instantaneous limit: the lesser of aerodynamic and structural."""
    return np.minimum(n_aero(ac, V, h), ac.n_lim)

def n_sustained(ac, V, h=0.0):
    """Largest n for which thrust still balances drag (T = D)."""
    q = q_dyn(V, h)
    T = np.asarray(ac.thrust(V, h), dtype=float)
    # q S (CD0 + k1 CL + k2 CL^2) = T  with CL = n W /(q S)
    A = ac.k2 * ac.W ** 2 / (q * ac.S)
    B = ac.k1 * ac.W
    C = q * ac.S * ac.CD0 - T
    disc = B ** 2 - 4 * A * C
    n = np.where(disc >= 0, (-B + np.sqrt(np.clip(disc, 0, None))) / (2 * A), np.nan)
    return np.maximum(n, 0.0)

def best_instantaneous_turn(ac, h=0.0):
    """The fastest instantaneous turn: at the corner velocity, at limit load.

    Returns (V, n, rate [rad/s], radius [m]).  Below V* you stall before you
    break; above it you break before you stall, so V* is where the two ceilings
    cross and where the turn rate is greatest.
    """
    V = V_corner(ac, h)
    n = ac.n_lim
    return float(V), float(n), float(turn_rate(V, n)), float(turn_radius(V, n))

def best_sustained_turn(ac, h=0.0, n_scan=600):
    """The fastest turn the engine will hold.  Returns (V, n, rate, radius).

    Scans speed, capping n at what the wing and the airframe allow as well as
    what thrust sustains: a sustained turn is limited by whichever of the three
    binds, and for a trainer it is usually not the engine.
    """
    lo, hi = V_stall(ac, h), ac.V_limit(h)
    V = np.linspace(lo, hi, n_scan)
    n = np.minimum(n_sustained(ac, V, h), n_available(ac, V, h))
    ok = np.isfinite(n) & (n > 1.0)
    if not ok.any():
        return np.nan, np.nan, np.nan, np.nan
    V, n = V[ok], n[ok]
    i = int(np.argmax(turn_rate(V, n)))
    return (float(V[i]), float(n[i]), float(turn_rate(V[i], n[i])),
            float(turn_radius(V[i], n[i])))


# ----------------------------------------------------------------------
# envelope and excess power
# ----------------------------------------------------------------------
def Ps(ac, V, h, n=1.0):
    """Specific excess power [m/s] = d/dt (h + V^2/2g)."""
    V = np.asarray(V, float)
    return (np.asarray(ac.thrust(V, h), dtype=float) - drag(ac, V, h, n)) * V / ac.W

def energy_height(V, h):
    """he = h + V^2 / 2g.  Ps is its time derivative, which is the whole point."""
    return np.asarray(h, float) + np.asarray(V, float) ** 2 / (2.0 * G0)

def level_speed_range(ac, h, Vlo=5.0, N=2000):
    """(Vmin, Vmax) for steady level flight at altitude h.

    The lower bound is whichever of stall and thrust-limit binds; the upper
    bound is whichever of thrust-limit and V_NE binds.  Returns (nan, nan) if
    level flight is impossible -- i.e. above the absolute ceiling.

    A coarse scan LOCATES the sign changes of T - D and a root find then pins
    them down.  The scan alone is not good enough: interpolating linearly across
    a grid interval leaves a relative error of order 1e-3, which is a hundred
    times larger than the closed-form answer a jet's quadratic-in-q actually
    has, and it shows up as a failed check the moment anyone compares the two.
    A propeller's T(V) makes T = D transcendental, so a root find is needed
    there in any case.
    """
    Vtop = float(ac.V_limit(h))
    if Vtop <= Vlo:
        return np.nan, np.nan
    V   = np.linspace(Vlo, Vtop, N)
    exc_grid = np.asarray(ac.thrust(V, h), dtype=float) - drag(ac, V, h)
    ok  = exc_grid > 0
    if not ok.any():
        return np.nan, np.nan

    def exc(v):
        return float(np.asarray(ac.thrust(v, h))) - float(drag(ac, v, h))

    first, last = int(np.argmax(ok)), len(V) - 1 - int(np.argmax(ok[::-1]))
    Vmin = (bisect_root(exc, V[first - 1], V[first]) if first > 0
            else V[0])                                     # else thrust-rich at Vlo
    Vmax = (bisect_root(exc, V[last], V[last + 1]) if last < len(V) - 1
            else Vtop)                                     # else the speed limit binds
    Vmin = max(Vmin, float(V_stall(ac, h)))
    return (Vmin, Vmax) if Vmax > Vmin else (np.nan, np.nan)

def ceiling(ac, roc_target=0.0, hmax=25000.0, N=100):
    """Altitude at which the best rate of climb falls to roc_target [m/s].

    A coarse scan in h LOCATES the crossing and a root find on best_roc then
    pins it down.  The earlier version took the max of Ps over an 800-point
    speed grid and interpolated linearly in h: its accuracy depended on the
    width of the speed window, so an airplane with the speed limits removed
    (VNE = 1e4, a 12 m/s grid) came out 7 m below the closed-form thrust
    ceiling, and a check at 1e-4 failed for no physical reason.
    """
    def excess(h):
        Vs, Vtop = float(V_stall(ac, h)), float(ac.V_limit(h))
        if Vtop <= Vs:                 # the speed limit is below stall: no flight
            return -np.inf
        return best_roc(ac, h)[0] - roc_target

    hs = np.linspace(0.0, hmax, N)
    f0 = excess(hs[0])
    if f0 < 0.0:
        return 0.0
    for h0, h1 in zip(hs[:-1], hs[1:]):
        f1 = excess(h1)
        if f1 < 0.0:
            if not np.isfinite(f1):    # speed limit, not thrust, ends the climb
                return bisect_root(lambda h: 1.0 if np.isfinite(excess(h)) else -1.0,
                                   h0, h1, tol=1e-6)
            return bisect_root(excess, h0, h1, tol=1e-6)
    return hmax


# ----------------------------------------------------------------------
# climb
# ----------------------------------------------------------------------
def _speed_window(ac, h):
    Vs = V_stall(ac, h)
    return Vs, max(ac.V_limit(h), Vs * 1.01)

def best_roc(ac, h):
    """(max rate of climb [m/s], the speed for it [m/s]).

    Quasi-steady: ROC = Ps with dV/dt neglected, which is what the lecture
    assumes.
    """
    lo, hi = _speed_window(ac, h)
    V, p = golden_max(lambda v: float(Ps(ac, v, h)), lo, hi)
    return float(p), float(V)

def best_climb_angle(ac, h):
    """(steepest climb angle [rad], the speed for it [m/s]).

    Maximizes (T - D)/W = sin(gamma), which is a DIFFERENT speed from best rate
    -- slower, and what clears the obstacle.
    """
    lo, hi = _speed_window(ac, h)

    def sin_gamma(v):
        v = float(v)
        return float((np.asarray(ac.thrust(v, h), dtype=float)
                      - drag(ac, v, h)) / ac.W)

    V, s = golden_max(sin_gamma, lo, hi)
    return float(np.arcsin(min(max(s, -1.0), 1.0))), float(V)

def time_to_climb(ac, h0, h1, n=120):
    """Time [s] to climb h0 -> h1 at the best-rate speed at each altitude.

    dt = dh / ROC.  Returns (time, altitudes, rates).  Raises rather than
    returning a large number if the aircraft cannot climb somewhere inside the
    interval: a finite time for an airplane sitting at its ceiling is a lie.
    """
    hs = np.linspace(h0, h1, n)
    rates = np.array([best_roc(ac, hh)[0] for hh in hs])
    if np.any(rates <= 0.0):
        bad = hs[np.argmax(rates <= 0.0)]
        raise ValueError(f"cannot climb at h = {bad:,.0f} m (ceiling reached)")
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integ(1.0 / rates, hs)), hs, rates


def energy_climb_path(ac, he_lo=None, he_hi=None, n_he=240, n_h=600):
    """The Rutowski minimum-time climb schedule.

    Because Ps *is* dhe/dt, the fastest route to a given energy height is to sit,
    at every instant, at the point of maximum Ps on the current constant-he
    curve.  So for each he we search along

        h from 0 to he,      V = sqrt(2 g (he - h))

    subject to stall and VNE, and keep the point of largest Ps.  That locus --
    NOT the best-rate-of-climb speed at each altitude -- is the minimum-time
    path, and the difference between the two is what energy methods buy you.

    Returns (V, h, he, Ps), ordered by increasing energy height, covering only
    the energy heights the aircraft can actually reach.
    """
    Vs0 = V_stall(ac, 0.0)
    if he_lo is None:
        he_lo = Vs0 ** 2 / (2.0 * G0) * 1.05
    if he_hi is None:
        hc = ceiling(ac, 0.0)
        he_hi = hc + ac.V_limit(hc * 0.9) ** 2 / (2.0 * G0)

    out_V, out_h, out_he, out_Ps = [], [], [], []
    # Spaced in sqrt(he) so the low end, where the schedule turns fastest, is
    # resolved without wasting points near the ceiling.
    for he in np.linspace(np.sqrt(he_lo), np.sqrt(he_hi), n_he) ** 2:
        hs = np.linspace(0.0, he, n_h)
        V = np.sqrt(np.clip(2.0 * G0 * (he - hs), 0.0, None))
        feasible = (V >= V_stall(ac, hs)) & (V <= ac.V_limit(hs))
        vals = np.full(hs.shape, -np.inf)
        if feasible.any():
            # Ps would divide by zero at V = 0, i.e. at h = he
            vals[feasible] = Ps(ac, V[feasible], hs[feasible])
        i = int(np.argmax(vals))
        if not np.isfinite(vals[i]) or vals[i] <= 0.0:
            continue
        # Ps is very flat along an he curve near the top of the climb, so the
        # coarse argmax alone gives a visibly ragged schedule.  Refine to the
        # nearest meter, far below plotting resolution.
        a, b = hs[max(i - 1, 0)], hs[min(i + 1, len(hs) - 1)]
        best_h, best_p = float(hs[i]), float(vals[i])
        if b > a:
            def ps_at(x):
                vv = np.sqrt(max(2.0 * G0 * (he - x), 0.0))
                if vv < float(V_stall(ac, x)) or vv > float(ac.V_limit(x)):
                    return -np.inf
                return float(Ps(ac, vv, x))
            hh, pp = golden_max(ps_at, a, b, tol=1.0)
            if np.isfinite(pp) and pp >= best_p:
                best_h, best_p = float(hh), float(pp)
        out_Ps.append(best_p)
        out_V.append(float(np.sqrt(max(2.0 * G0 * (he - best_h), 0.0))))
        out_h.append(best_h)
        out_he.append(he)
    return (np.array(out_V), np.array(out_h),
            np.array(out_he), np.array(out_Ps))


def time_to_energy_height(ac, he_target=None, he_start=None, **kw):
    """Minimum time [s] from one energy height to another, along the schedule.

    Integrates dt = dhe / Ps.  ``he_start`` matters whenever the answer is being
    compared with another trajectory: a steady best-rate climb starting at sea
    level is already at its climb speed, so it begins with V_br^2/2g of energy
    height it never paid for.  Compare that against a schedule starting from
    stall and the steady climb appears to win.

    The two ends are INTERPOLATED onto the schedule, not snapped to the nearest
    point on it.  That matters more than it sounds: truncating with a mask makes
    the limits of integration jump by up to one grid spacing as the resolution
    changes, and since 1/Ps is of order 0.03-0.05 s/m the answer then wanders by
    one or two per cent with no physical cause.  Interpolating the ends makes the
    integral converge cleanly as O(n^-2), the way the trapezoid rule should.

    Returns (time, he array, Ps array).
    """
    _, _, he, ps = energy_climb_path(ac, **kw)
    if len(he) < 2:
        raise ValueError("no climb is possible")
    lo = float(he[0]) if he_start is None else float(he_start)
    hi = float(he[-1]) if he_target is None else float(he_target)
    if not (he[0] - 1e-9 <= lo < hi <= he[-1] + 1e-9):
        raise ValueError(
            f"the interval he = {lo:,.0f} -> {hi:,.0f} m is not reachable; the "
            f"schedule covers {he[0]:,.0f} -> {he[-1]:,.0f} m")
    interior = he[(he > lo) & (he < hi)]
    grid = np.concatenate(([lo], interior, [hi]))
    ps_g = np.interp(grid, he, ps)
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integ(1.0 / ps_g, grid)), grid, ps_g


# ----------------------------------------------------------------------
# loops (dimensionless)
# ----------------------------------------------------------------------
def loop(nx, nz, gamma_max=2 * np.pi, nstep=2000, nu0=1.0):
    """Integrate the dimensionless loop equations with gamma as independent variable.

        dnu/dgamma  = nu (nx - sin g)/(nz - cos g)
        deta/dgamma = nu^2 sin g /(nz - cos g)
        dxi/dgamma  = nu^2 cos g /(nz - cos g)

    Returns gamma, nu, eta, xi.  RK4, no external dependencies.
    """
    if nz <= 1.0:
        raise ValueError("nz must exceed 1 at the bottom of the loop, else the pull-up stalls out")
    g = np.linspace(0.0, gamma_max, nstep + 1)
    dg = g[1] - g[0]
    y = np.zeros((nstep + 1, 3))
    y[0] = [nu0, 0.0, 0.0]

    def f(gam, y):
        nu = y[0]
        den = nz - np.cos(gam)
        return np.array([nu * (nx - np.sin(gam)) / den,
                         nu ** 2 * np.sin(gam) / den,
                         nu ** 2 * np.cos(gam) / den])

    for i in range(nstep):
        k1 = f(g[i], y[i])
        k2_ = f(g[i] + dg / 2, y[i] + dg / 2 * k1)
        k3 = f(g[i] + dg / 2, y[i] + dg / 2 * k2_)
        k4 = f(g[i] + dg, y[i] + dg * k3)
        y[i + 1] = y[i] + dg / 6 * (k1 + 2 * k2_ + 2 * k3 + k4)
    return g, y[:, 0], y[:, 1], y[:, 2]


# ----------------------------------------------------------------------
# range and endurance
# ----------------------------------------------------------------------
def breguet_jet(ac, W1, W2, V, LD, cT=None):
    """Constant-speed, constant-L/D cruise.  Returns (range [m], endurance [s])."""
    cT = ac.cT if cT is None else cT
    ln = np.log(W1 / W2)
    return V / cT * LD * ln, LD / cT * ln

def range_jet_constCL(ac, W1, W2, h, CL=None, cT=None):
    """Constant-CL, constant-altitude cruise: the exact integral from 'Range Revisited'."""
    cT = ac.cT if cT is None else cT
    CL = ac.CL_bestrange if CL is None else CL
    CD = ac.CD(CL)
    return (2.0 / cT) * np.sqrt(2.0 / (rho_of(h) * ac.S)) * (np.sqrt(CL) / CD) * \
           (np.sqrt(W1) - np.sqrt(W2))

def breguet_prop(ac, W1, W2, h, eta=0.85, c=8.0e-7, CL_R=None, CL_E=None):
    """Propeller range [m] and endurance [s], each at its own optimum.

    c is the brake-power specific fuel consumption in SI, i.e. weight of fuel
    per unit energy [1/m].  0.45 lb/(hp h) = 7.5e-7 1/m.

    Range maximizes CL/CD; endurance maximizes CL^{3/2}/CD -- the reverse of the
    jet.  Pass CL_R / CL_E to force an off-optimum condition.

    Note what is ABSENT from the range expression: density, and therefore
    altitude.  A propeller's still-air range at constant CL does not depend on
    how high it flies -- the same statement as "glide range is h x L/D".
    Endurance does depend on altitude, and favors flying low.
    """
    CL_R = ac.CL_LDmax  if CL_R is None else CL_R
    CL_E = ac.CL_minROD if CL_E is None else CL_E
    R = eta / c * (CL_R / ac.CD(CL_R)) * np.log(W1 / W2)
    E = eta / c * (CL_E ** 1.5 / ac.CD(CL_E)) * np.sqrt(2 * rho_of(h) * ac.S) * \
        (W2 ** -0.5 - W1 ** -0.5)
    return R, E


def best_cruise_CL(ac, kind="range"):
    """The CL to fly for the stated objective, given the propulsion type.

    The two propulsion types genuinely swap optima:

                    endurance        range
        jet         max CL/CD        max CL^{1/2}/CD
        propeller   max CL^{3/2}/CD  max CL/CD

    so best L/D -- the flattest-glide point -- is the RANGE speed for a
    propeller and the ENDURANCE speed for a jet.  A jet is paid in thrust and a
    propeller in power, and power carries the extra factor of V; follow that one
    difference through and the table above falls out.
    """
    if kind not in ("range", "endurance"):
        raise ValueError("kind must be 'range' or 'endurance'")
    if ac.is_prop:
        return ac.CL_LDmax if kind == "range" else ac.CL_minROD
    return ac.CL_bestrange if kind == "range" else ac.CL_LDmax


def range_for_fuel(ac, W_to, fuel, h):
    """Still-air range [m] burning ``fuel`` [N] from takeoff weight ``W_to``.

    All-cruise, at the aircraft's own best-range CL, using whichever closed form
    the propulsion calls for.  Zero fuel gives zero range rather than raising --
    it is vertex A of the payload-range diagram.

    For a propeller the Breguet eta is the REALIZED propulsive efficiency
    T V / P at the start-of-cruise speed, not ``eta_inst``.  Until 2026-10-04
    this passed eta_inst (0.80), which overstated the light trainer's range by
    14 % -- the same trap the ``Propeller`` docstring warns about, in the one
    place it was not avoided.  eta is held at its start-of-cruise value; it
    drifts by about 2 % as the speed decays with weight.
    """
    if fuel <= 0.0:
        return 0.0
    W1, W2 = float(W_to), float(W_to) - float(fuel)
    if W2 <= 0.0:
        raise ValueError("burning that much fuel leaves a non-positive weight")
    if ac.is_prop:
        CL = best_cruise_CL(ac, "range")
        V1 = float(ac.V_for_CL(CL, h, n=W1 / ac.W))
        eta = float(ac.prop.efficiency(V1, h))
        return float(breguet_prop(ac, W1, W2, h, eta=eta, c=ac.prop.cP, CL_R=CL)[0])
    return float(range_jet_constCL(ac, W1, W2, h))


def payload_range(ac, h, reserve_frac=0.05):
    """The four-point payload-range diagram.

    The vertices, in the order they are flown outward along the range axis:

        A  max payload, no fuel                  range 0, the y-intercept
        B  max payload, tanks filled until MTOW  the flat top ends here
        C  full tanks, payload cut to hold MTOW  the trade-off leg ends here
        D  full tanks, no payload                the ferry range

    Between B and C every extra kilogram of fuel costs a kilogram of payload.
    That leg is the diagram's reason to exist.  Between C and D nothing is
    traded: the tanks are already full, so the airplane simply gets lighter.

    Each vertex is WEIGHT ARITHMETIC, so B and C sitting exactly at MTOW is an
    identity to assert, not a number to check against a tolerance.  If the tanks
    are too small to reach MTOW with max payload, B and C coincide -- the
    airplane is volume-limited, not weight-limited -- and that is reported in
    ``fuel_limited`` rather than hidden.

    ``reserve_frac`` is held back out of LOADED fuel, not out of trip fuel.

    Returns (ranges [m], payloads [N], list of dicts, fuel_limited).
    """
    for nm in ("oew", "max_payload", "fuel_weight", "mtow"):
        if getattr(ac, nm) is None:
            raise ValueError(f"payload_range needs a weight breakdown; "
                             f"{ac.name} has {nm} = None")
    oew, Pmax, F, mtow = ac.oew, ac.max_payload, ac.fuel_weight, ac.mtow
    usable = 1.0 - reserve_frac

    fuel_B = min(F, max(0.0, mtow - oew - Pmax))      # MTOW-limited, or all of it
    payload_C = max(0.0, min(Pmax, mtow - oew - F))   # what fits beside full fuel
    fuel_limited = fuel_B >= F - 1e-9                 # tanks empty before MTOW

    pts = [("A  max payload, no fuel",   0.0,    Pmax,      oew + Pmax),
           ("B  max payload, MTOW",      fuel_B, Pmax,      oew + Pmax + fuel_B),
           ("C  full fuel, MTOW",        F,      payload_C, oew + payload_C + F),
           ("D  full fuel, no payload",  F,      0.0,       oew + F)]

    ranges, payloads, detail = [], [], []
    for label, fuel, payload, W_to in pts:
        R = range_for_fuel(ac, W_to, fuel * usable, h)
        ranges.append(R)
        payloads.append(payload)
        detail.append({"label": label, "W_to": W_to, "fuel": fuel,
                       "payload": payload, "range_m": R})
    return np.array(ranges), np.array(payloads), detail, bool(fuel_limited)


# ----------------------------------------------------------------------
# takeoff and landing
#
# All-engines distances over a screen height.  A certificated BALANCED field
# length allows for an engine failure at V1 and is 1.4-1.6x longer for a twin;
# that is a certification calculation and belongs to the follow-on course.  The
# obstacle height here is a screen height, not a regulation: 35 ft is the
# transport convention, 50 ft the light-aircraft one, and using the transport
# number for a trainer flatters it.
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class FieldParams:
    """Everything the field calculation needs that the Aircraft does not carry.

    Round numbers from the lecture for a clean-ish trainer on dry pavement, not
    measured data for any airframe.
    """
    CL_roll: float = 0.1            # CL held on the ground roll, wheels down
    dCD0_gear: float = 0.020        # gear + flap parasite increment, takeoff
    dCD0_gear_LD: float = 0.055     # gear + full flap, landing
    mu_roll: float = 0.03           # rolling friction, dry paved
    mu_brake: float = 0.40          # braking friction, dry paved
    k_LOF: float = 1.10             # V_LOF / V_stall_TO
    k_TR: float = 1.15              # V_transition / V_stall_TO
    k_app: float = 1.30             # V_approach / V_stall_LD
    k_TD: float = 1.15              # V_touchdown / V_stall_LD
    t_rotate: float = 1.0           # s held at V_LOF before the arc begins
    t_freeroll: float = 2.0         # s after touchdown before brakes bite
    h_obstacle: float = 35 * FT     # 35 ft; use 50*FT for light aircraft
    thrust_frac_land: float = 0.0   # idle/reverse thrust as a fraction of max
    ground_effect: bool = True      # needs Aircraft.b; else silently off
    h_wheel: float = 1.5            # wing height above ground on the roll [m]
    n_flare: float = 1.2            # load factor in the landing flare


def ground_effect_factor(ac, prm=FieldParams()):
    """McCormick's factor on the induced term near the ground.

        phi = (16 h/b)^2 / (1 + (16 h/b)^2)

    The image vortex system reduces the downwash at the wing, so induced drag
    FALLS near the ground: phi < 1 always, phi -> 1 as the aircraft climbs away.
    At h/b = 0.14, typical of a wing on its gear, phi is about 0.83.

    This shortens the ground roll, which surprises students told that ground
    effect is a nuisance on landing.  Both are true: less induced drag helps you
    accelerate and hurts you when you are trying to stop flying.

    Returns 1.0 -- silently off -- when no span was given, since b is the only
    geometry the factor needs.
    """
    if not prm.ground_effect or ac.b is None:
        return 1.0
    r = (16.0 * prm.h_wheel / ac.b) ** 2
    return r / (1.0 + r)


def _roll(ac, h, V_start, V_end, wind, slope, mu, thrust_frac, CD_roll,
          CL_roll, n=400):
    """Distance [m] and a(V) on a ground roll between two AIRSPEEDS.

        a(V) = (g/W) [ T(V) - D(V) - mu (W - L(V)) ] - g sin(theta)
        s    = integral (V - V_wind) dV / a

    Note (V - V_wind) dV, not V dV: GROUND SPEED is what covers runway, so a
    headwind shortens the roll twice over -- it starts the airplane at a
    non-zero airspeed AND discounts every meter.

    The distance comes out positive whether the roll accelerates or brakes:
    reversing the limits flips the sign of dV at the same moment as the sign
    of a.  Returns (V grid, a grid, distance).
    """
    V = np.linspace(float(V_start), float(V_end), int(n))
    q = 0.5 * float(rho_of(h)) * V ** 2
    L = q * ac.S * CL_roll
    D = q * ac.S * CD_roll
    T = thrust_frac * np.asarray(ac.thrust(V, h), dtype=float)
    a = G0 / ac.W * (T - D - mu * (ac.W - L)) - G0 * slope
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return V, a, float(integ((V - wind) / a, V))


@dataclass(frozen=True)
class TakeoffResult:
    """total = ground_roll + rotation + air_distance.

    ``transition`` is the horizontal projection of the arc and is PART OF
    ``air_distance``, not an extra term.
    """
    ground_roll: float
    rotation: float
    transition: float
    air_distance: float
    total: float
    V_stall: float
    V_LOF: float
    V_TR: float
    gamma_climb: float
    R_transition: float
    h_transition: float
    cleared_in_arc: bool


@dataclass(frozen=True)
class LandingResult:
    """ground_roll = free_roll + braking_roll;  total = air_distance + ground_roll."""
    air_distance: float
    free_roll: float
    braking_roll: float
    ground_roll: float
    total: float
    V_stall: float
    V_app: float
    V_TD: float
    gamma_approach: float
    note: str = ""


def takeoff(ac, h=0.0, prm=FieldParams(), wind=0.0, slope=0.0, n=400):
    """All-engines takeoff distance over ``prm.h_obstacle``.

    ``wind`` is the headwind component [m/s], negative for a tailwind; ``slope``
    is the runway gradient as sin(theta), positive uphill.

    The transition-arc radius is not free.  Flying the arc at V_TR with the wing
    at CLmax gives n = q S CLmax / W = k_TR^2, so

        R = V_TR^2 / (g (n - 1)) = V_TR^2 / (g (k_TR^2 - 1))

    which is why k_TR must exceed 1: at k_TR = 1 the wing has nothing left over
    to curve the flight path with and R is infinite.

    Raises -- rather than returning a large number -- when the airplane cannot
    accelerate to lift-off or cannot climb away.  A finite distance for an
    airplane that never leaves the ground is a lie that propagates into a plot.
    """
    if prm.k_TR <= 1.0:
        raise ValueError(f"k_TR must exceed 1 (got {prm.k_TR:g}): at k_TR = 1 "
                         "the transition arc has infinite radius")
    rho = float(rho_of(h))
    W, S = ac.W, ac.S
    CLmax = ac.CLmax_for("takeoff")
    V_s = float(np.sqrt(2.0 * W / (rho * S * CLmax)))
    V_LOF = prm.k_LOF * V_s
    if wind >= V_LOF:
        raise ValueError(f"headwind {wind:g} m/s exceeds V_LOF {V_LOF:.1f} m/s")

    # -- ground roll
    k2_eff = ac.k2 * ground_effect_factor(ac, prm)
    CD_roll = (ac.CD0 + prm.dCD0_gear + ac.k1 * prm.CL_roll
               + k2_eff * prm.CL_roll ** 2)
    V, a, s_g = _roll(ac, h, wind, V_LOF, wind, slope, prm.mu_roll, 1.0,
                      CD_roll, prm.CL_roll, n)
    if np.any(a <= 0.0):
        i = int(np.argmax(a <= 0.0))
        raise ValueError(
            f"{ac.name} cannot accelerate to lift-off at h = {h:,.0f} m: "
            f"a = {a[i]:.3f} m/s^2 at V = {V[i]:.1f} m/s (V_LOF = {V_LOF:.1f})")

    # -- rotation.  Airspeed, not ground speed: t_rotate * V_LOF is the
    # convention in the lecture and in Raymer.
    s_rot = prm.t_rotate * V_LOF

    # -- transition arc and climb-out
    V_TR = prm.k_TR * V_s
    R = V_TR ** 2 / (G0 * (prm.k_TR ** 2 - 1.0))
    q_TR = 0.5 * rho * V_TR ** 2
    # The arc radius above assumes n = k_TR^2, i.e. the wing at CLmax at V_TR.
    # Evaluating the drag at CL = W/(q S) instead would be n = 1 and would
    # understate the induced drag by k_TR^4.  Use CLmax, consistently.
    CD_TR = ac.CD0 + prm.dCD0_gear + ac.k1 * CLmax + ac.k2 * CLmax ** 2
    D_TR = q_TR * S * CD_TR
    T_TR = float(np.asarray(ac.thrust(V_TR, h)))
    sin_gamma = (T_TR - D_TR) / W
    if sin_gamma <= 0.0:
        raise ValueError(f"{ac.name} cannot climb away at V_TR = {V_TR:.1f} m/s, "
                         f"h = {h:,.0f} m: T - D = {T_TR - D_TR:,.0f} N")
    gamma = float(np.arcsin(min(sin_gamma, 1.0)))
    h_TR = R * (1.0 - np.cos(gamma))

    if h_TR >= prm.h_obstacle:
        # The arc alone lifts the airplane past the obstacle: no straight
        # segment, and the angle at the obstacle is the arc angle there.
        cleared = True
        s_air = float(np.sqrt(R ** 2 - (R - prm.h_obstacle) ** 2))
        s_trans = s_air
        gamma_report = float(np.arccos(1.0 - prm.h_obstacle / R))
    else:
        cleared = False
        s_trans = float(R * np.sin(gamma))
        s_air = s_trans + (prm.h_obstacle - h_TR) / np.tan(gamma)
        gamma_report = gamma

    return TakeoffResult(
        ground_roll=float(s_g), rotation=float(s_rot), transition=float(s_trans),
        air_distance=float(s_air), total=float(s_g + s_rot + s_air),
        V_stall=V_s, V_LOF=float(V_LOF), V_TR=float(V_TR),
        gamma_climb=gamma_report, R_transition=float(R),
        h_transition=float(h_TR), cleared_in_arc=cleared)


def landing(ac, h=0.0, prm=FieldParams(), wind=0.0, slope=0.0, n=400):
    """Landing distance from ``prm.h_obstacle`` to a full stop.

    The approach angle comes out of the force balance, not out of a table: at
    V_app with ``thrust_frac_land`` of maximum thrust,

        sin(gamma_a) = (D - T) / W

    A clean airplane at idle on a shallow polar can have D <= T, i.e. no steady
    descent angle at all.  Rather than divide by tan(0) the routine substitutes
    3 degrees -- the standard ILS glideslope, which is what such an airplane
    would be flown down -- and records the substitution in ``note``.  Read
    ``note`` before quoting the air distance.

    The flare is an ``n_flare`` arc, R = V_f^2 / ((n-1) g), at the mean of
    approach and touchdown speed.  1.2 is convention -- the load factor a pilot
    pulls without thinking about it -- and the flare distance is proportional to
    it, which makes it the least defensible number here and the first to change
    if a measured landing distance disagrees.
    """
    rho = float(rho_of(h))
    W, S = ac.W, ac.S
    CLmax = ac.CLmax_for("landing")
    V_s = float(np.sqrt(2.0 * W / (rho * S * CLmax)))
    V_app = prm.k_app * V_s
    V_TD = prm.k_TD * V_s
    if wind >= V_TD:
        raise ValueError(f"headwind {wind:g} m/s exceeds V_TD {V_TD:.1f} m/s")

    # -- approach angle
    q_app = 0.5 * rho * V_app ** 2
    CL_app = W / (q_app * S)
    CD_app = ac.CD0 + prm.dCD0_gear_LD + ac.k1 * CL_app + ac.k2 * CL_app ** 2
    D_app = q_app * S * CD_app
    T_app = prm.thrust_frac_land * float(np.asarray(ac.thrust(V_app, h)))
    sin_ga = (D_app - T_app) / W
    note = ""
    if sin_ga <= 0.0:
        gamma_a = float(np.radians(3.0))
        note = ("drag does not exceed thrust at V_app, so there is no steady "
                "descent; substituted the 3 deg ILS glideslope")
    else:
        gamma_a = float(np.arcsin(min(sin_ga, 1.0)))

    # -- flare arc
    V_f = 0.5 * (V_app + V_TD)
    R = V_f ** 2 / ((prm.n_flare - 1.0) * G0)
    h_f = R * (1.0 - np.cos(gamma_a))
    s_flare = float(R * np.sin(gamma_a))
    if h_f >= prm.h_obstacle:
        # A shallow approach on a big flare radius starts the flare ABOVE the
        # obstacle, so the airplane crosses the gate already in the arc.  The
        # distance from gate to touchdown is then the arc's horizontal extent
        # between h_obstacle and 0 -- not the whole flare, which would charge
        # the runway for distance flown before the gate.
        s_air = float(np.sqrt(R ** 2 - (R - prm.h_obstacle) ** 2))
    else:
        s_air = float((prm.h_obstacle - h_f) / np.tan(gamma_a) + s_flare)

    # -- free roll.  Ground speed: nothing is integrated, it is time x speed
    # over the ground while the pilot lowers the nose and gets on the brakes.
    s_fr = prm.t_freeroll * (V_TD - wind)

    # -- braking roll
    k2_eff = ac.k2 * ground_effect_factor(ac, prm)
    CD_roll = (ac.CD0 + prm.dCD0_gear_LD + ac.k1 * prm.CL_roll
               + k2_eff * prm.CL_roll ** 2)
    V, a, s_br = _roll(ac, h, V_TD, wind, wind, slope, prm.mu_brake,
                       prm.thrust_frac_land, CD_roll, prm.CL_roll, n)
    assert np.all(a < 0.0), "braking roll is not decelerating -- check mu_brake"

    s_g = s_fr + s_br
    return LandingResult(
        air_distance=float(s_air), free_roll=float(s_fr),
        braking_roll=float(s_br), ground_roll=float(s_g),
        total=float(s_air + s_g), V_stall=V_s, V_app=float(V_app),
        V_TD=float(V_TD), gamma_approach=gamma_a, note=note)


# ----------------------------------------------------------------------
# constraint diagram
# ----------------------------------------------------------------------
def TW_required(WS, q, CD0, k2, k1=0.0, n=1.0, Ps_req=0.0, V=1.0, alpha=1.0, beta=1.0):
    """Master constraint equation (slide 'Jet Propulsion Case').

    WS     wing loading at takeoff [N/m^2]
    q      dynamic pressure at the condition [Pa]
    alpha  thrust lapse rho/rho_sl (or with the afterburner form)
    beta   instantaneous weight fraction W/W_to
    """
    WS = np.asarray(WS, float)
    CL = n * beta * WS / q
    return (beta / alpha) * (q / (beta * WS) * (CD0 + k1 * CL + k2 * CL ** 2) + Ps_req / V)


@dataclass(frozen=True)
class Requirement:
    """One curve on the constraint diagram.

    ``CL_fixed`` marks a requirement flown at a fixed LIFT COEFFICIENT rather
    than a fixed speed.  A ceiling is the case: the airplane flies at CL for
    best L/D, so the speed -- and therefore q -- depend on the wing loading the
    diagram is sweeping.  Freeze q at a reference W/S instead and the curve turns
    from monotonically falling into U-shaped, so "ceiling" gets reported as
    binding where it physically never binds hardest.
    """
    label: str
    q: float = 1.0            # dynamic pressure at the condition [Pa]
    n: float = 1.0            # load factor
    Ps: float = 0.0           # required specific excess power [m/s]
    V: float = 1.0            # speed; used with Ps, and by the power form
    alpha: float = 1.0        # lapse: thrust for a jet, POWER for a propeller
    beta: float = 1.0         # weight fraction W/W_to
    CL_fixed: float = None    # fly at this CL, letting q follow W/S
    rho: float = None         # density, needed only with CL_fixed


def _flight_condition(WS, req):
    """(q, V, CL) at each swept wing loading.

    Extracted because ``tw_required`` and ``pw_required`` must agree on it
    exactly.  The fixed-CL branch is the reason it is not a one-liner.
    """
    WS = np.asarray(WS, dtype=float)
    if req.CL_fixed is not None:
        if req.rho is None:
            raise ValueError("a fixed-CL requirement needs rho")
        CL = float(req.CL_fixed) * np.ones_like(WS)
        q = req.n * req.beta * WS / CL
        return q, np.sqrt(2.0 * q / req.rho), CL
    return req.q, req.V, req.n * req.beta * WS / req.q


def tw_required(WS, ac, req):
    """T_sl/W_to needed to meet ``req`` at wing loading WS [N/m^2].

        T_sl/W_to = (beta/alpha) [ q/(beta W/S) CD + Ps/V ],   CL = n beta (W/S)/q
    """
    WS = np.asarray(WS, dtype=float)
    q, V, CL = _flight_condition(WS, req)
    return (req.beta / req.alpha) * (q / (req.beta * WS) * ac.CD(CL) + req.Ps / V)


def pw_required(WS, ac, req, eta):
    """P_sl/W_to [W/N] needed to meet ``req`` -- the propeller sizing metric.

        P_sl/W_to = (beta / (alpha eta)) [ q V/(beta W/S) CD + Ps ]

    the master equation multiplied through by V/eta, since T = eta P / V.  Two
    things are worth seeing in that form rather than taking on trust:

    * the excess-power term LOSES its 1/V and becomes simply Ps.  Not algebra
      tidying itself up: Ps *is* specific excess power, so a climb requirement
      costs a propeller a fixed power per unit weight at any speed, while it
      costs a jet a thrust that RISES as the speed falls.  That is why the two
      diagrams have different shapes.
    * ``alpha`` must be the POWER lapse.  Passing a jet's thrust-lapse exponent
      would be wrong, and silently so.

    ``eta`` is the PROPULSIVE efficiency T V / P -- not ``Propeller.eta_inst``.
    Pass a float for the textbook constant-efficiency chart, or a callable
    eta(V) evaluated at each requirement's own speed; ``sizing_eta`` returns the
    callable form.  Even the callable is a first iterate of a fixed point: the
    disk's efficiency depends on the power being absorbed, which is the thing
    being sized.
    """
    if eta is None:
        raise ValueError("eta must be a propulsive efficiency or a callable")
    if not callable(eta) and not (0.0 < float(eta) <= 1.0):
        raise ValueError(f"eta must lie in (0, 1]; got {eta!r}")
    WS = np.asarray(WS, dtype=float)
    q, V, CL = _flight_condition(WS, req)
    e = np.asarray(eta(V), dtype=float) if callable(eta) else float(eta)
    if np.any(np.asarray(e) <= 0.0):
        raise ValueError(f"eta(V) is non-positive for '{req.label}' -- a "
                         "propeller cannot be sized where it does no useful work")
    return (req.beta / (req.alpha * e)) * (q * V / (req.beta * WS) * ac.CD(CL) + req.Ps)


def _alpha(h, lapse=1.0):  return float(sigma(h) ** lapse)

def req_level_flight(label, V, h, lapse=1.0, beta=1.0):
    return Requirement(label=label, q=float(q_dyn(V, h)), n=1.0, V=float(V),
                       alpha=_alpha(h, lapse), beta=beta)

def req_climb(label, V, h, roc, lapse=1.0, beta=1.0):
    """Sustained rate of climb ``roc`` [m/s] at (V, h).

    A climb requirement MUST name its speed.  "Climb at 40 m/s" is not yet a
    requirement: ROC is Ps = (T-D)V/W, so the thrust it demands depends on the
    speed you fly it at, and for a jet the best-rate speed is nowhere near the
    minimum-drag speed.  Stating the same rate at the wrong speed changes the
    engine you buy by nearly 40 %.
    """
    return Requirement(label=label, q=float(q_dyn(V, h)), n=1.0, Ps=float(roc),
                       V=float(V), alpha=_alpha(h, lapse), beta=beta)

def req_turn(label, V, h, n, lapse=1.0, beta=1.0):
    """Sustained level turn at load factor n."""
    return Requirement(label=label, q=float(q_dyn(V, h)), n=float(n), V=float(V),
                       alpha=_alpha(h, lapse), beta=beta)

def req_ceiling(label, h, ac, lapse=1.0, beta=1.0, roc=0.0):
    """Level flight at the best-L/D speed at h -- a ceiling requirement.

    Exact, not approximated: at a ceiling the airplane flies at CL for best
    L/D, so the drag term is independent of wing loading and the climb term
    falls with it.
    """
    return Requirement(label=label, q=1.0, n=1.0, Ps=roc, V=1.0,
                       alpha=_alpha(h, lapse), beta=beta,
                       CL_fixed=float(ac.CL_LDmax), rho=float(rho_of(h)))


def sizing_eta(ac, h=0.0):
    """The ``eta`` to hand the sizing functions for this airplane.

    ``None`` for a jet -- size it on thrust.  For a propeller, a CALLABLE
    eta(V) giving the airplane's own realized T V / P at altitude h, so it is
    sized on installed shaft power, which is what a piston airplane's design
    variable actually is.

    The callable rather than ``eta_inst``: see ``Propeller``.  Taking the
    installation factor for the propulsive efficiency under-sizes the engine by
    about 23 %, and it lands on the climb requirement where it hurts most.
    """
    if not ac.is_prop:
        return None
    return lambda V: np.asarray(ac.prop.efficiency(V, h), dtype=float)


def WS_grid(ac, n=240, lo_factor=0.4, hi_factor=2.0):
    """A wing-loading sweep centered on the airplane's own W/S.

    Centring matters: a fixed 0-8 kN/m^2 grid puts a light trainer in the
    leftmost 5 % of the plot and a fighter off the right edge.
    """
    WS = float(ac.WS)
    return np.linspace(lo_factor * WS, hi_factor * WS, n)


def envelope(WS, ac, reqs, eta=None):
    """Upper envelope of the requirements, and which one binds where.

    ``eta=None`` builds the T/W envelope, for a jet.  Pass an efficiency and it
    builds the P/W envelope in W/N instead.  Everything downstream is identical,
    because it all operates on the envelope's VALUES and none of it cares what
    they measure.

    Returns (envelope, curves, binding labels).
    """
    WS = np.asarray(WS, dtype=float)
    if not reqs:
        raise ValueError("a constraint diagram needs at least one requirement")
    if eta is None:
        curves = np.vstack([tw_required(WS, ac, r) for r in reqs])
    else:
        curves = np.vstack([pw_required(WS, ac, r, eta) for r in reqs])
    env = curves.max(axis=0)
    binding = [reqs[i].label for i in curves.argmax(axis=0)]
    return env, curves, binding


@dataclass(frozen=True)
class DesignPoint:
    """The sizing answer.  ``metric`` says whether ``TW`` is T/W [-] or P/W [W/N]."""
    WS: float
    TW: float
    label: str
    plateau: tuple
    binds_left: str
    binds_right: str
    metric: str = "T/W"

    @property
    def units(self):
        return "-" if self.metric == "T/W" else "W/N"


def design_point(WS, ac, reqs, eta=None):
    """Cheapest feasible engine: the minimum of the upper envelope.

    The design must lie ABOVE every curve, so the feasible region is the upper
    envelope and the cheapest engine is its minimum.  Note that this is NOT, in
    general, where two curves cross.

    **The minimum can be a plateau rather than a point** whenever a requirement
    is flat in W/S.  ``np.argmin`` returns the LEFT end of such a tie; the right
    end is the answer, because along the plateau the engine costs the same and
    the design you want is the one with the smallest wing -- less structure,
    less parasite area, less cruise drag.  Nothing on this diagram prices the
    wing, which is exactly why the tie has to be broken by the argument.
    """
    WS = np.asarray(WS, dtype=float)
    env, _, binding = envelope(WS, ac, reqs, eta)
    best = float(np.min(env))
    tol = 1e-9 + 1e-7 * abs(best)
    idx = np.where(env <= best + tol)[0]
    i = int(idx[-1])                                  # right end: smallest wing
    return DesignPoint(
        WS=float(WS[i]), TW=best, label=binding[i],
        plateau=(float(WS[idx[0]]), float(WS[idx[-1]])),
        binds_left=binding[max(int(idx[0]) - 1, 0)],
        binds_right=binding[min(i + 1, len(WS) - 1)],
        metric="T/W" if eta is None else "P/W")


def envelope_edge_warning(WS, env, frac=0.02):
    """Warn when the optimum sits within ``frac`` of an end of the sweep.

    An optimum on the edge of the grid is usually the grid's fault, not the
    design's, and it is the failure mode a constraint diagram hides best.
    """
    i = int(np.argmin(env))
    n = len(WS)
    if i <= frac * n:
        return ("the optimum is at the LEFT edge of the sweep -- widen it, the "
                "envelope may still be falling")
    if i >= (1.0 - frac) * n:
        return ("the optimum is at the RIGHT edge of the sweep -- widen it, the "
                "envelope may still be falling")
    return ""


# ----------------------------------------------------------------------
# compressibility: Prandtl-Glauert and Ackeret, with no transonic bridge
#
# Linearized compressible theory gives the factor on the lift-curve slope
#
#     subsonic     f(M) = 1 / sqrt(1 - M^2)        (Prandtl-Glauert)
#     supersonic   f(M) = 1 / sqrt(M^2 - 1)        (Ackeret)
#
# Both diverge at M = 1, from opposite sides.  **That singularity is not a
# numerical accident to be papered over -- it is linearized theory announcing
# that it has stopped being valid**, and nothing here makes it valid.  So there
# is deliberately no interpolation across M = 1: ``lift_factor`` returns nan in
# a stated band and says why.  A bridging curve through that band would be an
# interpolation dressed as a prediction.
#
# **f is the factor on LIFT, not on drag due to lift.**  Lift does scale with f.
# But for a thin supersonic wing
#
#     CL = 4 alpha / sqrt(M^2 - 1)   =>   alpha = CL sqrt(M^2-1) / 4
#     CD,wave,L = CL alpha = CL^2 sqrt(M^2-1) / 4
#     =>  k_wave(M) = sqrt(M^2 - 1) / 4
#
# so k RISES with Mach while f FALLS.  Multiplying k by f is simply wrong above
# M = 1.  Note that k_wave is continuous at M = 1 -- it vanishes there -- so the
# POLAR is well behaved across M = 1 even though the lift factor is not.
#
# **There is no wave drag on volume here**, and that is the dominant transonic
# effect.  Treat any drag rise you see as coming from lift alone.
# ----------------------------------------------------------------------
def lift_factor(M, band=(0.95, 1.05)):
    """Prandtl-Glauert / Ackeret factor on the lift-curve slope.

    Returns nan inside ``band``, where linearized theory has no answer.
    """
    M = np.abs(np.asarray(M, dtype=float))
    lo, hi = band
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(M < 1.0, 1.0 / np.sqrt(np.clip(1.0 - M ** 2, 1e-300, None)),
                     1.0 / np.sqrt(np.clip(M ** 2 - 1.0, 1e-300, None)))
    return np.where((M > lo) & (M < hi), np.nan, f)


def k_wave(M):
    """Wave drag due to lift: k_wave = sqrt(M^2 - 1)/4, zero subsonically.

    Continuous at M = 1, unlike the lift factor.
    """
    M = np.abs(np.asarray(M, dtype=float))
    return np.where(M > 1.0, np.sqrt(np.clip(M ** 2 - 1.0, 0.0, None)) / 4.0, 0.0)


def polar_at_mach(ac, M):
    """(CD0, k1, k2) at Mach number M, with wave drag due to lift added to k2.

    CD0 is untouched: this is not a model of wave drag on volume.  k1 follows k2
    in proportion, so the shape of a cambered polar is preserved.
    """
    kw = np.asarray(k_wave(M), dtype=float)
    k2M = ac.k2 + kw
    return ac.CD0 * np.ones_like(k2M), ac.k1 * k2M / ac.k2, k2M


# ----------------------------------------------------------------------
# the airplanes of the lecture
# ----------------------------------------------------------------------
def MB339():
    """Jet trainer -- the lecture case.  CD = 0.0220 + 0.0585 CL^2.

    prop=None keeps the original flat-thrust model, so every number this
    function has ever produced is unchanged.
    """
    return Aircraft(W=14000 * LBF, S=19.3, CD0=0.0220, k2=0.0585, k1=0.0,
                    CLmax=1.4, CLmin=-0.7, n_lim=8.0, n_lim_neg=-4.0,
                    T_sl=0.35 * 14000 * LBF, lapse=1.0, cT=2.5e-4,
                    VNE=520 * KT, M_max=0.82, name="MB 339",
                    CLmax_TO=1.7, CLmax_LD=2.0,
                    oew=6900 * LBF, max_payload=4800 * LBF,
                    fuel_weight=0.20 * 14000 * LBF, mtow=14000 * LBF)


def light_trainer():
    """Light piston trainer: 1,100 kg, 16.2 m^2, 134 hp, fixed-pitch propeller.

    Cambered polar (k1 < 0), so minimum drag sits at positive CL and CD0 is not
    CDmin -- they differ by 7 % here, and quoting one where the other is meant
    is a real and common mistake.  Built from the shifted form, which is how a
    cambered polar is usually published.
    """
    W = 1100.0 * G0
    pol = from_shifted(CDmin=0.030, k=0.055, CL_minD=0.20)
    return Aircraft(W=W, S=16.2, b=10.9, **pol,
                    CLmax=1.6, CLmin=-1.0, n_lim=4.4, n_lim_neg=-1.8,
                    VNE=160 * KT, name="light trainer",
                    prop=Propeller(P_sl=134 * HP, D=1.93, eta_inst=0.80,
                                   lapse=1.0, cP=7.46e-7,
                                   name="piston + fixed pitch"),
                    CLmax_TO=1.8, CLmax_LD=2.1,
                    oew=700.0 * G0, max_payload=340.0 * G0,
                    fuel_weight=1100.0 * G0 * 0.11, mtow=W)
