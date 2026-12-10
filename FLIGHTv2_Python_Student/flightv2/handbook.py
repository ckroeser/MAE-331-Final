"""Handbook methods for estimating aerodynamics from geometry.

When there are no published derivatives for an aircraft, they can be estimated
from a three-view drawing and a few weights.  These are the standard
correlations that make that possible, collected in one place so a new aircraft
model can call them rather than copy them.

``modelbuild_jt.py`` is the worked example: it applies these to a jet trainer to
produce a complete twelve-state model.  ``mb339.py`` is the same thing for a
real aircraft.

Every function here is an *estimate*.  The correlations come from lifting-line
and slender-body theory with empirical corrections, and they are good to
perhaps ten or twenty percent on a conventional configuration.  They are not a
substitute for wind-tunnel or flight-test data where you have it.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = [
    "DragPolar",
    "lifting_surface_slope",
    "oswald_factor",
    "induced_drag_factor",
    "downwash_gradient",
    "flat_plate_friction",
    "mean_aerodynamic_chord",
    "prandtl_factor",
    "PRANDTL_GLAUERT_NOTE",
    "drag_divergence_mach",
    "wave_drag_rise",
    "helmbold_subsonic",
    "helmbold_supersonic",
    "roll_damping_taper_factor",
    "newtonian_normal_force",
    "tail_volume",
]


def lifting_surface_slope(aspect_ratio: float, quarter_chord_sweep: float = 0.0) -> float:
    """Lift-curve slope of a lifting surface, per radian.

    The Helmbold equation, which bridges slender-wing theory at low aspect
    ratio and lifting-line theory at high aspect ratio::

        CL_alpha = pi*AR / (1 + sqrt(1 + (AR / (2 cos(sweep)))^2))

    Returns the slope referenced to that surface's *own* area; multiply by
    ``S_surface / S_reference`` to refer it to the wing.

    ``quarter_chord_sweep`` is in radians.
    """
    return (
        np.pi
        * aspect_ratio
        / (1 + np.sqrt(1 + (0.5 * aspect_ratio / np.cos(quarter_chord_sweep)) ** 2))
    )


def oswald_factor(aspect_ratio: float) -> float:
    """Oswald span efficiency factor from aspect ratio alone.

    An empirical fit, ``1.78(1 - 0.045 AR^0.68) - 0.64``, for a straight-winged
    aircraft.  Typically lands between 0.75 and 0.85.
    """
    return 1.78 * (1 - 0.045 * aspect_ratio**0.68) - 0.64


def induced_drag_factor(aspect_ratio: float, oswald: float | None = None) -> float:
    """The ``epsilon`` in ``CD = CD0 + epsilon*CL^2``.

    Defaults to the Oswald factor from :func:`oswald_factor`.
    """
    if oswald is None:
        oswald = oswald_factor(aspect_ratio)
    return 1.0 / (np.pi * oswald * aspect_ratio)


def downwash_gradient(
    wing_slope: float, aspect_ratio: float, oswald: float | None = None
) -> float:
    """``d(epsilon)/d(alpha)``: how much the wing deflects the flow at the tail.

    The tail sees the wing's downwash, so its effective angle of attack changes
    less than one-for-one with the aircraft's.  This is what makes the tail
    contribution to lift and to static stability smaller than its area suggests.
    """
    if oswald is None:
        oswald = oswald_factor(aspect_ratio)
    return wing_slope / (np.pi * oswald * aspect_ratio)


def flat_plate_friction(reynolds: float) -> float:
    """Turbulent flat-plate skin-friction coefficient.

    The Schlichting correlation ``0.46 (log10 Re)^-2.58``.  Multiply by the
    wetted-area ratio ``Swet/S`` to get the friction drag coefficient.
    """
    return 0.46 * (np.log10(reynolds)) ** (-2.58)


def mean_aerodynamic_chord(root_chord: float, taper_ratio: float) -> float:
    """Mean aerodynamic chord of a straight-tapered surface.

    ``cBar = (2/3) c_root (1 + lambda + lambda^2) / (1 + lambda)``
    """
    lam = taper_ratio
    return root_chord * (2 / 3) * (1 + lam + lam**2) / (1 + lam)


def prandtl_factor(mach):
    """``1/sqrt(1 - M^2)``: the subsonic compressibility factor.

    Diverges at Mach 1, which is why a transonic model needs a fit through the
    region rather than the raw formula.
    """
    mach = np.asarray(mach, dtype=float)
    return 1.0 / np.sqrt(1.0 - mach**2)


#: Where the Prandtl-Glauert correction goes, and why it is not on ``K``.
PRANDTL_GLAUERT_NOTE = """Prandtl-Glauert corrects ``Cp``, hence ``CL``, so it is natural to expect
the induced-drag factor ``K`` in ``CDi = K CL^2`` to need correcting too.
It does not.  Carrying Goethert's 3-D rule through to the induced *angle*:

    transformation   x_bar = x,  y_bar = beta y,  z_bar = beta z
                     -> AR_bar = beta AR,  alpha_bar = beta alpha
                     -> Cp_comp = Cp_inc / beta^2,  CL_inc = beta^2 CL_comp

    lifting line     alpha_i,inc = CL_inc / (pi e AR_bar)
                                 = beta^2 CL_comp / (pi e beta AR)
    angles scale     alpha_i,comp = alpha_i,inc / beta
                                  = CL_comp / (pi e AR)

    so               CDi = CL alpha_i = CL^2 / (pi e AR)

The betas cancel: ``K`` is unchanged to first order.  The same conclusion
follows from the Trefftz plane, where the wake crossflow that carries the
induced drag is incompressible.

The correction is real, and it lands on the lift-curve slope:
``CL_alpha(M) = a_inc(beta AR) / beta``, which is exactly what
:func:`helmbold_subsonic` tabulates.  So compressibility reaches the induced
drag *through* ``CL``.  Written against angle of attack the coefficient does
move -- ``CDi = [CL_alpha(M)^2 K] alpha^2``, a factor of 1.9 by Mach 0.8 for
an aspect ratio of 6 -- but the aero models compute ``CL`` first, so that is
already accounted for.  Scaling ``epsilon`` as well applies it twice.

Beyond first order, drag due to lift *does* rise transonically, from
incomplete leading-edge suction and shock-induced separation, and because
:func:`drag_divergence_mach` itself falls as ``CL`` rises.  That is a
separate, larger effect than Prandtl-Glauert, and it needs data to pin down.
"""


def drag_divergence_mach(
    thickness_ratio: float,
    quarter_chord_sweep: float = 0.0,
    lift_coefficient: float = 0.0,
    technology: float = 0.87,
) -> float:
    """Drag-divergence Mach number, by the Korn equation.

    ``M_dd = kappa/cos(L) - (t/c)/cos^2(L) - CL/(10 cos^3(L))``

    ``technology`` is Korn's ``kappa``: about 0.87 for a conventional aerofoil
    and 0.95 for a supercritical one.  Note that ``M_dd`` falls as lift rises,
    which is why the buffet boundary closes in as an aircraft climbs.
    """
    cos_sweep = np.cos(quarter_chord_sweep)
    return (
        technology / cos_sweep
        - thickness_ratio / cos_sweep**2
        - lift_coefficient / (10 * cos_sweep**3)
    )


def wave_drag_rise(mach, divergence_mach: float):
    """Transonic wave-drag increment, by Lock's fourth-power law.

    ``Mcrit = Mdd - (0.1/80)^(1/3)``; ``dCD = 20 (M - Mcrit)^4``
    above critical Mach and zero below it. The input is drag-divergence Mach,
    defined by dCD/dM=0.1, so this conversion is essential (NASA CR-2018-219836,
    equations 6-7).  This is the shape parasite drag actually has: flat, then a sharp
    rise.  It is *not* what the Prandtl-Glauert factor does, and using
    ``CD0/sqrt(1-M^2)`` as a stand-in gets both the level and the shape wrong.
    """
    mach = np.asarray(mach, dtype=float)
    critical_mach = divergence_mach - (0.1/80.0)**(1/3)
    return 20.0 * np.maximum(mach - critical_mach, 0.0) ** 4


def helmbold_subsonic(aspect_ratio: float, quarter_chord_sweep: float, mach, normalise: bool = True):
    """Compressibility factor for a swept lifting surface, subsonic branch.

    With ``normalise=True`` the result is divided by its incompressible value,
    so it is 1 at Mach 0 and can multiply an incompressible derivative directly.
    """
    mach = np.asarray(mach, dtype=float)
    cos_sweep = np.cos(quarter_chord_sweep)
    factor = 1.0 / (
        1.0
        + np.sqrt(1.0 + ((aspect_ratio / (2 * cos_sweep)) ** 2) * (1 - mach**2 * cos_sweep))
    )
    if not normalise:
        return factor
    incompressible = 1.0 / (
        1.0 + np.sqrt(1.0 + ((aspect_ratio / (2 * cos_sweep)) ** 2) * 1.0)
    )
    return factor / incompressible


def helmbold_supersonic(aspect_ratio: float, quarter_chord_sweep: float, mach):
    """Compressibility factor for a swept lifting surface, supersonic branch.

    The Ackeret form, ``1/sqrt(1 + (AR/(2 cos L))^2 M^2 cos L)``.  Not
    normalised; divide by the subsonic incompressible value to match
    :func:`helmbold_subsonic`.
    """
    mach = np.asarray(mach, dtype=float)
    cos_sweep = np.cos(quarter_chord_sweep)
    return 1.0 / np.sqrt(
        1.0 + ((aspect_ratio / (2 * cos_sweep)) ** 2) * (mach**2 * cos_sweep)
    )


def roll_damping_taper_factor(taper_ratio: float) -> float:
    """``(1 + 3*lambda) / (12 (1 + lambda))``.

    The spanwise-loading factor that turns a lift-curve slope into a roll
    damping or cross derivative.  A rectangular wing gives 1/6; a highly
    tapered one rather less.
    """
    return (1 + 3 * taper_ratio) / (12 * (1 + taper_ratio))


def newtonian_normal_force(alpha_rad, plan_area: float, reference_area: float):
    """Normal-force coefficient at very high angle of attack.

    Newtonian impact theory: ``CN = 2 (Splan/S) sin^2(alpha)``.  Crude, but it
    is the right shape once the wing has completely stalled, and it is what the
    high-alpha end of an alpha-dependent table is built from.
    """
    alpha_rad = np.asarray(alpha_rad, dtype=float)
    return 2 * (plan_area / reference_area) * np.sin(alpha_rad) ** 2


def tail_volume(
    tail_area: float, tail_arm: float, reference_area: float, reference_length: float
) -> float:
    """Tail volume coefficient ``S_t l_t / (S c)``.

    Use the mean aerodynamic chord as the reference length for a horizontal
    tail (typical values 0.4 to 0.9) and the span for a vertical tail (0.03 to
    0.09).  It is the single most useful number for sanity-checking an
    estimated tail.
    """
    return tail_area * tail_arm / (reference_area * reference_length)


class DragPolar(NamedTuple):
    """A quadratic (parabolic) drag polar, ``CD = CD0 + K CL^2``.

    ``CD0`` is the parasite drag coefficient and ``K`` the induced-drag factor,
    ``1/(pi e AR)``.  This is the classical form, with ``CD0`` constant --
    which is how a drag polar is normally quoted, and is a good description
    below the drag-divergence Mach number.

    :class:`~flightv2.models.ModelData` stores the same information
    differently: ``CDTable`` against Mach, with ``epsilon`` as the induced
    factor.  Whether ``CD0`` here equals ``CDTable[0]`` there depends on the
    model.  For the MB-339 it does, because that model keeps ``CD0`` constant
    and adds wave drag only above the drag-divergence Mach.  For Stengel's
    business jet it does not, because ``CDTable`` is the incompressible value
    scaled by the Prandtl factor, so the two agree only at Mach 0.

    The compressibility correction belongs on ``CD0``, not on ``K``.  Induced
    drag depends on ``CL`` alone -- the wake crossflow that carries it is
    incompressible -- and the aero models already obtain ``CL`` from a
    Mach-dependent ``CLAlpha``.  Correcting ``K`` as well counts compressibility
    twice.
    """

    CD0: float
    K: float
    aspect_ratio: float = float("nan")
    source: str = ""

    @property
    def oswald(self) -> float:
        """Span efficiency factor implied by ``K`` and the aspect ratio."""
        return 1.0 / (np.pi * self.K * self.aspect_ratio)

    @property
    def CL_best_LD(self) -> float:
        """Lift coefficient for maximum lift-to-drag ratio, ``sqrt(CD0/K)``."""
        return np.sqrt(self.CD0 / self.K)

    @property
    def LD_max(self) -> float:
        """Maximum lift-to-drag ratio, ``1 / (2 sqrt(CD0 K))``."""
        return 1.0 / (2.0 * np.sqrt(self.CD0 * self.K))

    def CD(self, CL):
        """Drag coefficient at lift coefficient ``CL``."""
        return self.CD0 + self.K * np.asarray(CL, dtype=float) ** 2

    def LD(self, CL):
        """Lift-to-drag ratio at ``CL``."""
        CL = np.asarray(CL, dtype=float)
        return CL / self.CD(CL)

    def best_LD_speed(self, air_density: float, wing_loading: float) -> float:
        """True airspeed for best lift-to-drag, m/s.

        ``wing_loading`` is mass per unit reference area, kg/m^2.
        """
        return float(
            np.sqrt(2 * wing_loading * 9.80665 / (air_density * self.CL_best_LD))
        )

    def __repr__(self) -> str:
        text = f"CD = {self.CD0:.5f} + {self.K:.5f} CL^2"
        if np.isfinite(self.aspect_ratio):
            text += f"   (e = {self.oswald:.3f})"
        text += f"   (L/D)max = {self.LD_max:.2f} at CL = {self.CL_best_LD:.3f}"
        return text + (f"   [{self.source}]" if self.source else "")
