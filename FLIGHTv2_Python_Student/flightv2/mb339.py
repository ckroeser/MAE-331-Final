"""Aermacchi MB-339 -- a model built from published specifications.

The MB-339 is an Italian tandem-seat military trainer and light attack aircraft,
first flown in 1976 and still flying with the Frecce Tricolori.  It is a
straight-winged, single-turbojet subsonic trainer with permanent tip tanks --
aerodynamically a much simpler aircraft than either of the models ported from
Stengel, and a good demonstration that the framework takes a real aeroplane.

WHAT IS PUBLISHED AND WHAT IS ESTIMATED
=======================================
The distinction matters, so it is marked on every number below.

**Published** (Wikipedia, and the manufacturer figures it cites): wing span and
area, length, height, empty and gross weight, engine and thrust, maximum speed,
never-exceed Mach number, stall speed, service ceiling, g limits.

**Estimated**: everything aerodynamic.  There is no publicly tabulated set of
stability derivatives for the MB-339, so they are built up from the published
geometry by the handbook methods in :mod:`flightv2.handbook` -- the same
approach ``ModelBuildJT.m`` uses.  Expect them to be good to perhaps ten or
twenty percent.  They are not measured data and should not be quoted as such.

Three judgement calls worth knowing about:

*Tail configuration.*  The MB-339 has a **fixed tailplane with a conventional
elevator**, trimmed by a tab -- not an all-moving stabilator.  That matters
because the trim search in ``FLIGHTv2.m`` solves for ``u[6]``, the "stabilator"
channel.  Giving that channel whole-tailplane effectiveness, as an aircraft
with an all-moving tail would have, makes the reported trim deflection an angle
the aeroplane has no surface to produce.  So ``CLdS`` and ``CmdS`` are set equal
to the elevator's here, and the trim solution reads directly as *an equivalent trimmed
elevator angle* -- not trim-tab travel -- with ``u[0]``
carrying a manoeuvre increment on top.  Nothing else changes: halving the
control power exactly doubles the deflection the trim search returns, so the
angle of attack, the throttle and every mode are identical either way.

*Aspect ratio.*  The published span (10.86 m) and area (19.3 m^2) give
``b^2/S = 6.11``, but the same source separately quotes an aspect ratio of
5.26, which is not consistent with either.  The span and area are the primary
measurements and 6.11 matches the MB-326 predecessor (6.08), so they are what
is used here.

*Parasite drag.* The constant parasite term is supplemented by Lock's
fourth-power rise from critical Mach. Drag-divergence Mach is defined by
``dCD/dM=.1`` and is higher by ``(.1/80)^(1/3)``; they are not interchangeable.
The constant and onset are fitted jointly to the published sea-level maximum
speed and the user-provided CFD intercept ``CD0=.0246 at Mach .75``. These are
now calibration constraints, so neither is claimed as independent validation.
The service ceiling remains an independent approximate performance check.

For the subcritical potential-flow approximation, induced drag is expressed
using the Mach-dependent CL with a constant induced factor. Actual transonic
lift-dependent drag can require additional data; neither an inferred span
factor above one nor this limited performance fit proves a universal law.

MODEL FORM
==========
Mach-dependent (``MODEL = 'Mach'``), tabulated to Mach 0.85, just past the
never-exceed Mach of 0.82.  Linear in angle of attack, so it is valid up to the
onset of stall and no further.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .handbook import (
    DragPolar,
    induced_drag_factor,
    downwash_gradient,
    drag_divergence_mach,
    flat_plate_friction,
    helmbold_subsonic,
    induced_drag_factor,
    lifting_surface_slope,
    mean_aerodynamic_chord,
    oswald_factor,
    prandtl_factor,
    roll_damping_taper_factor,
    tail_volume,
    wave_drag_rise,
)
from .models import ModelData

__all__ = [
    "MB339Geometry",
    "mb339_geometry",
    "build_mb339",
    "mb339_model",
    "fit_drag_polar",
    "drag_polar",
    "PUBLISHED",
]

D2R = np.pi / 180.0
KT2MS = 0.514444
GRAVITY = 9.80665

#: Published specifications, in SI. Source: Wikipedia, "Aermacchi MB-339",
#: citing manufacturer data.
PUBLISHED = dict(
    length=10.97,  # m
    wingspan=10.86,  # m, over tip tanks
    wing_area=19.3,  # m^2
    height=3.60,  # m
    empty_mass=3075.0,  # kg
    gross_mass=4400.0,  # kg, clean
    max_takeoff_mass=5897.0,  # kg, with external stores
    fuel_capacity=1413.0,  # litres, internal
    static_thrust=17800.0,  # N, Rolls-Royce Viper Mk. 632 turbojet
    max_speed_sl=485 * KT2MS,  # m/s at sea level
    never_exceed_mach=0.82,
    stall_speed=80.2 * KT2MS,  # m/s (flaps down -- see the note below)
    service_ceiling=14630.0,  # m
    rate_of_climb=33.50,  # m/s
    g_limits=(8.0, -4.0),
)


@dataclass(frozen=True)
class MB339Geometry:
    """Geometry, mass and inertia. Published values, plus estimates where noted."""

    # --- Published ---
    S: float  # Reference wing area, m^2
    b: float  # Wing span, m
    length: float  # Fuselage length, m
    mass: float  # Simulation mass (clean gross), kg
    static_thrust: float  # N

    # --- Estimated from the three-view and the published planform ---
    cBar: float  # Mean aerodynamic chord, m
    taper: float
    dihedral: float  # rad
    Sh: float  # Horizontal tail area, m^2
    ARh: float
    sweep_h: float  # rad
    lh: float  # Horizontal tail arm, m
    Sv: float  # Vertical tail area, m^2
    ARv: float
    sweep_v: float  # rad
    lv: float  # Vertical tail arm, m
    zv: float  # Height of the fin centre of pressure above the c.m., m
    w_fus: float  # Maximum fuselage width, m
    h_fus: float  # Maximum fuselage height, m
    z_wing: float  # c.m. height above the wing plane, m (positive for a low wing)

    # --- Estimated inertia ---
    Ixx: float
    Iyy: float
    Izz: float
    Ixz: float

    @property
    def AR(self) -> float:
        return self.b**2 / self.S

    @property
    def Sbase(self) -> float:
        """Fuselage cross-sectional area, m^2."""
        return np.pi / 4 * self.w_fus * self.h_fus

    @property
    def Sfus(self) -> float:
        """Fuselage plan area, m^2."""
        return 0.70 * self.length * self.w_fus

    @property
    def volume_fus(self) -> float:
        """Fuselage volume, m^3, for the slender-body yaw contribution."""
        return 0.60 * self.length * np.pi / 4 * self.w_fus * self.h_fus

    @property
    def Splan(self) -> float:
        return self.S + self.Sfus + self.Sh

    @property
    def Swet(self) -> float:
        return 2 * (self.Splan + self.Sfus + self.Sv)


def _estimate_inertia(mass: float, b: float, length: float, Sh: float, Sv: float):
    """Radius-of-gyration estimate of the inertia tensor.

    Non-dimensional radii of gyration are remarkably consistent across aircraft
    of a given class; these are mid-range values for a small jet trainer,
    applied to the span and length.  Good to perhaps 20%, which is enough to
    get the rate modes right.
    """
    kx, ky, kz = 0.24, 0.31, 0.38  # fractions of span, length, and the mean
    Ixx = mass * (kx * b) ** 2
    Iyy = mass * (ky * length) ** 2
    Izz = mass * (kz * 0.5 * (b + length)) ** 2
    Ixz = 0.02 * Izz  # small, and positive for a low-set engine
    return Ixx, Iyy, Izz, Ixz


def mb339_geometry() -> MB339Geometry:
    """Assemble the geometry, mixing published dimensions with estimates."""
    S = PUBLISHED["wing_area"]
    b = PUBLISHED["wingspan"]
    length = PUBLISHED["length"]
    mass = PUBLISHED["gross_mass"]

    taper = 0.4  # estimated from the three-view
    c_root = 2 * S / (b * (1 + taper))
    cBar = mean_aerodynamic_chord(c_root, taper)

    Sh, Sv = 4.8, 2.75  # estimated tail areas, m^2
    Ixx, Iyy, Izz, Ixz = _estimate_inertia(mass, b, length, Sh, Sv)

    return MB339Geometry(
        S=S,
        b=b,
        length=length,
        mass=mass,
        static_thrust=PUBLISHED["static_thrust"],
        cBar=cBar,
        taper=taper,
        dihedral=4.0 * D2R,
        Sh=Sh,
        ARh=4.0,
        sweep_h=15.0 * D2R,
        lh=5.26,
        Sv=Sv,
        ARv=1.3,
        sweep_v=38.0 * D2R,
        lv=5.20,
        zv=1.10,
        w_fus=1.10,
        h_fus=1.60,
        z_wing=0.35,
        Ixx=Ixx,
        Iyy=Iyy,
        Izz=Izz,
        Ixz=Ixz,
    )


#: Mach numbers to tabulate. The never-exceed Mach is 0.82; the table runs a
#: little past it so trimming near the limit does not fall off the end.
MACH_TABLE = np.array(
    [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85], float
)

#: Representative lift coefficient at which the CL-dependent lateral
#: derivatives are frozen. The Mach-tabulated form carries constant
#: derivatives, so they have to be evaluated somewhere; this is a mid-cruise
#: value.
CL_REFERENCE = 0.25

#: User-provided CFD zero-lift drag at Mach .75 (reported during validation).
#: This is a calibration input now, not independent validation of this curve.
CFD_REFERENCE = {"mach": 0.75, "CD0": 0.0246, "source": "user-provided CFD"}


def _calibrated_drag_parameters():
    """Fit parasite drag and wave onset to max speed and the CFD intercept.

    Korn's estimate is only a prior. Two high-speed drag constraints identify
    the constant and onset without confusing Mcrit with Mdd. Keep K from the
    geometry; a single CFD intercept cannot determine the lift-dependent drag.
    """
    from scipy.optimize import brentq
    g = mb339_geometry()
    q = .5*1.225*PUBLISHED["max_speed_sl"]**2
    m = PUBLISHED["max_speed_sl"]/340.294
    k = induced_drag_factor(g.AR, oswald_factor(g.AR))
    required = g.static_thrust/(q*g.S)-k*(g.mass*GRAVITY/(q*g.S))**2
    def difference(critical):
        w1=20*max(m-critical,0)**4
        w2=20*max(CFD_REFERENCE["mach"]-critical,0)**4
        return w2-w1-(CFD_REFERENCE["CD0"]-required)
    critical = brentq(difference,0.0,m)
    return required-20*(m-critical)**4, critical+(0.1/80)**(1/3)


# Preserve the public name, but its meaning is now the actual drag-divergence
# Mach. The former value .664 was used as a critical onset, despite its label.
PARASITE_CD0, MACH_DIVERGENCE = _calibrated_drag_parameters()
MACH_CRITICAL = MACH_DIVERGENCE-(0.1/80)**(1/3)

#: Static margin, fraction of the mean aerodynamic chord. Not published;
#: 12% is a conventional value for a trainer, which wants to be stable but
#: responsive.
STATIC_MARGIN = 0.12

#: Control-surface effectiveness factors (deflection-to-incidence ratios) for
#: the chord fractions typical of this class.
TAU_ELEVATOR, TAU_RUDDER, TAU_AILERON = 0.50, 0.50, 0.55
AILERON_INBOARD_FRACTION = 0.50
FIN_ENDPLATE = 1.1  # tailplane end-plate effect on the fin
FUSELAGE_INTERFERENCE = 0.75  # wing-body relief on the fuselage yaw moment


def build_mb339(verbose: bool = False) -> ModelData:
    """Build the MB-339 model. Returns a Mach-dependent :class:`ModelData`."""
    g = mb339_geometry()
    AR, S, b, cBar = g.AR, g.S, g.b, g.cBar

    # --- Lift ------------------------------------------------------------
    CLaw = lifting_surface_slope(AR, 0.0)  # unswept wing
    oswald = oswald_factor(AR)
    epsilon = induced_drag_factor(AR, oswald)
    deda = downwash_gradient(CLaw, AR, oswald)
    CLah_bare = lifting_surface_slope(g.ARh, g.sweep_h) * g.Sh / S
    CLah = (1 - deda) * CLah_bare  # the tail sees the wing's downwash
    CLaf = 2 * g.Sbase / S
    CLa = CLaw + CLah + CLaf

    # --- Drag ------------------------------------------------------------
    reynolds = 1.225 * 100.0 * g.length / 1.725e-5
    CD0_friction = flat_plate_friction(reynolds) * g.Swet / S
    CD0_flat_plate = CD0_friction + 0.12 * g.Sbase / S

    # Parasite drag is essentially constant with Mach until the flow goes
    # transonic, then rises sharply. Calibrate the constant part to the
    # published maximum speed, allowing for the wave drag already present
    # there: at that speed thrust equals drag, so
    #
    #     T / (q S) = CD0 + dCD_wave(M) + epsilon * CL^2
    #
    q_max = 0.5 * 1.225 * PUBLISHED["max_speed_sl"] ** 2
    mach_max = PUBLISHED["max_speed_sl"] / 340.294  # speed of sound at sea level
    CL_at_vmax = g.mass * GRAVITY / (q_max * S)
    CD0 = PARASITE_CD0

    # --- Pitching moment -------------------------------------------------
    Cma = -STATIC_MARGIN * CLa
    CLq = 2 * CLah * g.lh / cBar
    Cmq = -2 * CLah * (g.lh / cBar) ** 2 - 2 * CLaw * (STATIC_MARGIN - 0.75) ** 2

    CLdE = TAU_ELEVATOR * CLah_bare  # no downwash correction on a deflection
    CmdE = -CLdE * g.lh / cBar
    # The MB-339 has a FIXED tailplane with a conventional elevator; it has no
    # all-moving stabilator, and pitch is trimmed with a tab that holds the
    # elevator where it is put. So the u[6] channel -- which is what the trim
    # search solves for -- must carry *elevator* effectiveness, not the whole
    # tailplane's. Setting it equal to the elevator makes the trim solution
    # read directly as the trimmed elevator angle, with u[0] a manoeuvre
    # increment on top of it.
    #
    # ModelBuildJT.m arrives at the same equality for the opposite reason: its
    # trainer has an all-moving tail, so elevator and stabilator are physically
    # the same surface. Here they are the same surface because there is only
    # one of them.
    CLdS = CLdE
    CmdS = CmdE
    CLdF, CmdF, CDdF = 0.90, -0.15, 0.060  # slotted flaps, estimated

    # --- Side force ------------------------------------------------------
    CYbv = -FIN_ENDPLATE * lifting_surface_slope(g.ARv, g.sweep_v) * g.Sv / S
    CYb = CYbv - 2 * g.Sbase / S - 0.002

    # --- Yawing moment ---------------------------------------------------
    Cnb_fin = -CYbv * g.lv / b
    Cnb_fus = -FUSELAGE_INTERFERENCE * 2 * g.volume_fus / (S * b)
    Cnb = Cnb_fin + Cnb_fus
    Cnp = -CL_REFERENCE / 8
    Cnr = -2 * (g.lv / b) ** 2 * abs(CYbv) - 0.1 * CL_REFERENCE**2

    # --- Rolling moment --------------------------------------------------
    taper_factor = roll_damping_taper_factor(g.taper)
    Clb = (
        -CLaw * g.dihedral * (1 + 2 * g.taper) / (6 * (1 + g.taper))  # dihedral
        + 1.2 * np.sqrt(AR) * (2 * g.z_wing * g.h_fus / b**2)  # low wing: adverse
        + CYbv * g.zv / b  # fin, above the c.m.
    )
    Clp = -CLaw * taper_factor
    Clr = CL_REFERENCE / 4

    # --- Lateral-directional control -------------------------------------
    CYdR = TAU_RUDDER * FIN_ENDPLATE * lifting_surface_slope(g.ARv, g.sweep_v) * g.Sv / S
    CndR = -CYdR * g.lv / b
    CldR = CYdR * g.zv / b
    k = AILERON_INBOARD_FRACTION
    CldA = (
        TAU_AILERON
        * (CLaw / (1 + g.taper))
        * ((1 - k**2) / 3 - (1 - k**3) * (1 - g.taper) / 3)
    )
    CndA = -0.8 * CL_REFERENCE * CldA  # adverse yaw

    # --- Spread the derivatives across the Mach table --------------------
    wing = helmbold_subsonic(AR, 0.0, MACH_TABLE)
    htail = helmbold_subsonic(g.ARh, g.sweep_h, MACH_TABLE)
    vtail = helmbold_subsonic(g.ARv, g.sweep_v, MACH_TABLE)
    prandtl = prandtl_factor(MACH_TABLE)
    n = MACH_TABLE.size
    zeros = np.zeros(n)

    md = ModelData(
        ACtype="MB339",
        MODEL="Mach",
        mSim=g.mass,
        Ixx=g.Ixx,
        Iyy=g.Iyy,
        Izz=g.Izz,
        Ixz=g.Ixz,
        cBar=cBar,
        b=b,
        S=S,
        SMsim=STATIC_MARGIN,
        moment_reference="cg",
        trim_label="equivalent elevator",
        StaticThrust=g.static_thrust,
        epsilon=epsilon,
        indep=MACH_TABLE.copy(),
        CLTable=0.08 * wing,  # slight camber
        CLAlphaTable=CLa * wing,
        CLqHatTable=CLq * wing,
        CLdETable=CLdE * htail,
        CLdFTable=CLdF * wing,
        CLdSTable=CLdS * htail,
        CDTable=CD0 + wave_drag_rise(MACH_TABLE, MACH_DIVERGENCE),
        CDAlphaTable=zeros.copy(),
        CDqHatTable=zeros.copy(),
        CDdETable=zeros.copy(),
        CDdFTable=CDdF * np.ones(n),
        CDdSTable=zeros.copy(),
        CmTable=-0.02 * htail,
        CmAlphaTable=Cma * htail,
        CmqHatTable=Cmq * htail,
        CmdETable=CmdE * htail,
        CmdFTable=CmdF * wing,
        CmdSTable=CmdS * htail,
        CYBetaTable=CYb * vtail,
        CYpHatTable=zeros.copy(),
        CYrHatTable=zeros.copy(),
        CYdATable=zeros.copy(),
        CYdRTable=CYdR * vtail,
        CYdASTable=zeros.copy(),
        ClBetaTable=Clb * wing,
        ClpHatTable=Clp * wing,
        ClrHatTable=Clr * wing,
        CldATable=CldA * wing,
        CldRTable=CldR * vtail,
        CldASTable=zeros.copy(),
        CnBetaTable=Cnb * vtail,
        CnpHatTable=Cnp * wing,
        CnrHatTable=Cnr * vtail,
        CndATable=CndA * wing,
        CndRTable=CndR * vtail,
        CndASTable=zeros.copy(),
        geometry=dict(geom=g, published=dict(PUBLISHED)),
    )

    if verbose:
        _report(g, md, CLaw, CLah, CLaf, oswald, deda, CD0, CD0_flat_plate)
    return md


def _report(g, md, CLaw, CLah, CLaf, oswald, deda, CD0, CD0_flat_plate) -> None:
    """Print the build, with the cross-checks against published performance."""
    from .atmosphere import atmos

    print("Aermacchi MB-339")
    print("================")
    print("PUBLISHED")
    print(f"   span {g.b} m, area {g.S} m^2, length {g.length} m")
    print(f"   gross mass {g.mass:.0f} kg, thrust {g.static_thrust/1000:.1f} kN")
    print(
        f"   max speed {PUBLISHED['max_speed_sl']:.0f} m/s at sea level, "
        f"Vne Mach {PUBLISHED['never_exceed_mach']}, "
        f"ceiling {PUBLISHED['service_ceiling']:.0f} m"
    )
    print("\nESTIMATED GEOMETRY")
    print(f"   aspect ratio b^2/S = {g.AR:.3f}   (the quoted 5.26 is inconsistent")
    print("                                     with the quoted span and area)")
    print(f"   mean aerodynamic chord {g.cBar:.3f} m, taper {g.taper}")
    print(
        f"   tail volumes: horizontal "
        f"{tail_volume(g.Sh, g.lh, g.S, g.cBar):.3f}, vertical "
        f"{tail_volume(g.Sv, g.lv, g.S, g.b):.4f}"
    )
    print(
        f"   inertia Ixx {g.Ixx:.0f}, Iyy {g.Iyy:.0f}, Izz {g.Izz:.0f}, "
        f"Ixz {g.Ixz:.0f} kg-m^2"
    )
    print("\nESTIMATED AERODYNAMICS")
    print(
        f"   CLalpha = {CLaw:.3f} (wing) + {CLah:.3f} (tail) + {CLaf:.3f} (fuselage)"
        f" = {CLaw + CLah + CLaf:.3f} /rad"
    )
    print(f"   Oswald factor {oswald:.3f}, downwash gradient {deda:.3f}")
    print(
        f"   CD0 {CD0:.4f} constant, calibrated to the published maximum speed."
    )
    print(
        f"      Skin friction alone gives "
        f"{CD0_flat_plate - 0.12 * g.Sbase / g.S:.4f}; with a blunt-base term "
        f"{CD0_flat_plate:.4f}."
    )
    print(
        f"      Wave drag added above critical Mach {MACH_CRITICAL:.3f} by Lock's "
        "fourth-power law; epsilon is NOT"
    )
    print(
        "      Mach-corrected, since induced drag depends on CL alone and CL "
        "already carries CLAlpha(M)."
    )

    print("\nCROSS-CHECKS against published performance")
    best_ld = 1 / (2 * np.sqrt(CD0 * md.epsilon))
    print(f"   best L/D = {best_ld:.1f}   (trainer, expect 12-16)")
    rho_ceiling = atmos(PUBLISHED["service_ceiling"]).airDens
    thrust_ceiling = (
        g.static_thrust
        * (rho_ceiling / 1.225) ** 0.7
        * (1 - np.exp((PUBLISHED["service_ceiling"] - 17000) / 2000))
    )
    drag_ceiling = g.mass * GRAVITY / best_ld
    print(
        f"   at the published {PUBLISHED['service_ceiling']:.0f} m ceiling: "
        f"thrust {thrust_ceiling:.0f} N vs drag {drag_ceiling:.0f} N -- "
        f"{'consistent' if thrust_ceiling > 0.75 * drag_ceiling else 'MISMATCH'}"
    )
    clmax = g.mass * GRAVITY / (0.5 * 1.225 * PUBLISHED["stall_speed"] ** 2 * g.S)
    print(
        f"   CLmax implied by the published stall speed = {clmax:.2f}, which is a "
        "flaps-down\n      figure, not clean -- it does not enter this linear model"
    )


@lru_cache(maxsize=1)
def mb339_model() -> ModelData:
    """The MB-339 model, built once and cached.

    Named ``mb339_model`` rather than ``mb339`` so it does not shadow this
    module on the package object -- see ``test_no_export_shadows_a_submodule``.
    """
    return build_mb339()


# ======================================================================
#     THE DRAG POLAR
#     ==============
def _thrust_available(altitude: float, static_thrust: float) -> float:
    """Installed thrust at altitude, using the simulation's own lapse model."""
    from .atmosphere import atmos

    rho = atmos(altitude).airDens
    return (
        static_thrust
        * (rho / 1.225) ** 0.7
        * (1 - np.exp((altitude - 17000) / 2000))
    )


def fit_drag_polar(verbose: bool = False) -> DragPolar:
    """Fit ``CD = CD0 + K CL^2`` to the published performance figures.

    Three published numbers each constrain the polar, because each is a
    statement that thrust balances (or exceeds) drag somewhere:

    * **Maximum level speed at sea level** -- thrust equals drag at
      ``CL = W/(qS)``, which is a very low ``CL``, so this point pins ``CD0``
      and says almost nothing about ``K``.
    * **Service ceiling** -- the best rate of climb has fallen to 0.5 m/s, and
      the aircraft is near its best lift-to-drag ratio, so this point
      constrains the *product* ``CD0 K``.
    * **Best rate of climb at sea level** -- excess thrust at the speed that
      maximises ``V(T - D)/W``, which samples the middle of the polar.

    Three equations, two unknowns, solved by least squares.  ``CD0`` is taken
    as constant, which is the classical form -- see the note in the returned
    object about how it relates to the ``CDTable`` the simulation carries.
    """
    from scipy.optimize import least_squares, minimize_scalar

    g = mb339_geometry()
    S, W = g.S, g.mass * GRAVITY

    def rate_of_climb(V, altitude, rho, CD0, K):
        q = 0.5 * rho * V**2
        CD = CD0 + K * (W / (q * S)) ** 2
        return V * (_thrust_available(altitude, g.static_thrust) - q * S * CD) / W

    def best_climb(altitude, rho, CD0, K):
        result = minimize_scalar(
            lambda V: -rate_of_climb(V, altitude, rho, CD0, K),
            bounds=(60.0, 300.0),
            method="bounded",
        )
        return -result.fun

    def residuals(params):
        CD0, K = params
        # 1. Maximum level speed: thrust = drag
        V = PUBLISHED["max_speed_sl"]
        q = 0.5 * 1.225 * V**2
        drag = q * S * (CD0 + K * (W / (q * S)) ** 2)
        thrust = _thrust_available(0.0, g.static_thrust)
        # 2. Service ceiling: best rate of climb down to 0.5 m/s
        from .atmosphere import atmos

        ceiling = PUBLISHED["service_ceiling"]
        climb_at_ceiling = best_climb(ceiling, atmos(ceiling).airDens, CD0, K)
        # 3. Best rate of climb at sea level
        climb_at_sl = best_climb(0.0, 1.225, CD0, K)
        return [
            (drag - thrust) / thrust,
            (climb_at_ceiling - 0.5) / 10.0,
            (climb_at_sl - PUBLISHED["rate_of_climb"]) / PUBLISHED["rate_of_climb"],
        ]

    solution = least_squares(
        residuals, [0.025, 0.06], bounds=([0.005, 0.02], [0.08, 0.15])
    )
    polar = DragPolar(
        CD0=float(solution.x[0]),
        K=float(solution.x[1]),
        aspect_ratio=g.AR,
        source="least squares to published max speed, ceiling and rate of climb",
    )

    if verbose:
        names = ("maximum level speed", "service ceiling", "best rate of climb")
        print(polar)
        print("")
        print("   fit residuals (fractional):")
        for name, value in zip(names, residuals(solution.x)):
            print(f"      {name:22s} {value:+.4f}")
    return polar


@lru_cache(maxsize=1)
def drag_polar() -> DragPolar:
    """The MB-339 drag polar, fitted once and cached."""
    return fit_drag_polar()


if __name__ == "__main__":  # python -m flightv2.mb339
    from .validate import validate_model

    model = build_mb339(verbose=True)
    print("\n\nVALIDATION")
    print("==========")
    validate_model(model, conditions=[(3050.0, "Mach", 0.4), (7500.0, "Mach", 0.6)])

    print("\n\nDRAG POLAR")
    print("==========")
    fit_drag_polar(verbose=True)
