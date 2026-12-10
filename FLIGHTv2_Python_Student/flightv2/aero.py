"""AlphaModel.m / MachModel.m -- run-time aerodynamic coefficients and thrust.

Ports of AlphaModel.m and MachModel.m (Copyright 2023 by Robert F. Stengel).
Both take the current state, the total control vector and the flight condition,
and return force and moment coefficients plus available thrust.  Mass and
inertia are constant during a run and live on :class:`~flightv2.models.ModelData`
rather than being returned from here as they are in MATLAB.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .atmosphere import atmos
from .matlab import interp1
from .models import ModelData

__all__ = ["AeroOut", "alpha_model", "mach_model", "aero_model", "STRICT_TABLES"]

R2D = 180.0 / np.pi

#: When True, a table lookup that falls outside its tabulated range raises
#: :class:`TableRangeError` instead of returning NaN.
#:
#: MATLAB propagates the NaN, which quietly poisons the rest of the run: the
#: integrator wanders, the plots come out blank, and nothing says why. False is
#: the faithful default; :func:`flightv2.teaching.fly` turns it on, and it is
#: worth turning on whenever you are exploring the edges of the envelope.
STRICT_TABLES = False


class TableRangeError(ValueError):
    """An aerodynamic lookup ran off the end of its table."""


def _check_range(value: float, table: np.ndarray, quantity: str, md: ModelData) -> None:
    """Raise if ``value`` lies outside ``table``, saying so in plain terms."""
    if table[0] <= value <= table[-1]:
        return
    raise TableRangeError(
        f"{quantity} = {value:.4g} is outside the range tabulated for "
        f"{md.ACtype}, [{table[0]:g}, {table[-1]:g}]. The aerodynamic model has "
        f"no data there, so every coefficient would come back as NaN. Either "
        f"trim closer to the middle of the envelope, choose an aircraft whose "
        f"tables cover this condition, or extend the tables."
    )


class AeroOut(NamedTuple):
    """Force and moment coefficients in the MATLAB return order, plus thrust."""

    CD: float
    CL: float
    CY: float
    Cl: float
    Cm: float
    Cn: float
    Thrust: float  # N


def _thrust(u4: float, ze: float, air_dens: float, static_thrust: float) -> float:
    """Thrust available, N.

    Proportional to throttle and to a power of the density ratio chosen to fit
    both static sea-level thrust and the thrust required at maximum Mach number
    and 13,720 m; independent of angle of attack.
    """
    return (
        u4 * static_thrust * (air_dens / 1.225) ** 0.7 * (1 - np.exp((-ze - 17000) / 2000))
    )


def alpha_model(
    x: np.ndarray, u: np.ndarray, alphar: float, betar: float, V: float, md: ModelData
) -> AeroOut:
    """Angle-of-attack-dependent, Mach-independent aerodynamic model.

    Every coefficient is a table lookup on angle of attack in degrees.  Angle of
    attack outside the tabulated range (-10 to 90 deg) yields NaN, matching
    MATLAB's ``interp1``.
    """
    air_dens = atmos(-x[5]).airDens
    Thrust = _thrust(u[3], x[5], air_dens, md.StaticThrust)

    alphadeg = alphar * R2D
    A = md.indep  # AlphaTable, deg
    if STRICT_TABLES:
        _check_range(alphadeg, A, "Angle of attack, deg", md)

    # --- Current longitudinal characteristics ----------------------------
    # Lift coefficient
    CLstat = interp1(A, md.CLTable, alphadeg)
    # CLalph is looked up in the MATLAB original but never used: the
    # alpha-dependent CLTable already carries the alpha effect.
    CLalph = interp1(A, md.CLAlphaTable, alphadeg)  # noqa: F841
    CLq = interp1(A, md.CLqHatTable, alphadeg) * md.cBar / (2 * V)
    CLdE = interp1(A, md.CLdETable, alphadeg)
    CLdF = interp1(A, md.CLdFTable, alphadeg)
    CLdS = interp1(A, md.CLdSTable, alphadeg)

    CL = CLstat + CLq * x[7] + CLdE * u[0] + CLdF * u[5] + CLdS * u[6]

    # Drag coefficient
    CDo = interp1(A, md.CDTable, alphadeg)
    CDq = interp1(A, md.CDqHatTable, alphadeg) * md.cBar / (2 * V)
    CDdE = interp1(A, md.CDdETable, alphadeg)
    CDdF = interp1(A, md.CDdFTable, alphadeg)
    CDdS = interp1(A, md.CDdSTable, alphadeg)

    baseline_induced = CLstat**2 if md.alpha_drag == "total_baseline" else 0.0
    CD = CDo + md.epsilon * (CL**2 - baseline_induced) + CDq * x[7] + CDdE * u[0] + CDdF * u[5] + CDdS * u[6]

    # Pitching moment coefficient
    CmStat = interp1(A, md.CmTable, alphadeg)
    Cmq = interp1(A, md.CmqHatTable, alphadeg) * md.cBar / (2 * V)
    CmdE = interp1(A, md.CmdETable, alphadeg)
    CmdF = interp1(A, md.CmdFTable, alphadeg)
    CmdS = interp1(A, md.CmdSTable, alphadeg)

    Cm = (
        CmStat
        - (CL * md.SMsim if md.moment_reference == "legacy_shift" else 0.0)
        + Cmq * x[7]
        + CmdE * u[0]
        + CmdF * u[5]
        + CmdS * u[6]
    )

    # --- Current lateral-directional characteristics ---------------------
    # Side-force coefficient
    CYbeta = interp1(A, md.CYBetaTable, alphadeg)
    CYp = interp1(A, md.CYpHatTable, alphadeg) * md.b / (2 * V)
    CYr = interp1(A, md.CYrHatTable, alphadeg) * md.b / (2 * V)
    CYdA = interp1(A, md.CYdATable, alphadeg)
    CYdR = interp1(A, md.CYdRTable, alphadeg)
    CYdAS = interp1(A, md.CYdASTable, alphadeg)

    CY = CYbeta * betar + CYp * x[6] + CYr * x[8] + CYdA * u[1] + CYdR * u[2] + CYdAS * u[4]

    # Rolling moment coefficient
    Clbeta = interp1(A, md.ClBetaTable, alphadeg)
    Clp = interp1(A, md.ClpHatTable, alphadeg) * md.b / (2 * V)
    Clr = interp1(A, md.ClrHatTable, alphadeg) * md.b / (2 * V)
    CldA = interp1(A, md.CldATable, alphadeg)
    CldR = interp1(A, md.CldRTable, alphadeg)
    # AlphaModel.m looks the asymmetric-spoiler rolling-moment derivative up in
    # CYdASTable, not CldASTable. Kept as written so results match MATLAB; the
    # two tables differ by roughly a factor of 20, so this is worth knowing.
    CldAS = interp1(A, md.CYdASTable, alphadeg)

    Cl = Clbeta * betar + Clr * x[8] + Clp * x[6] + (CldA * u[1] + CldR * u[2] + CldAS * u[4])

    # Yawing moment coefficient
    Cnbeta = interp1(A, md.CnBetaTable, alphadeg)
    Cnp = interp1(A, md.CnpHatTable, alphadeg) * md.b / (2 * V)
    Cnr = interp1(A, md.CnrHatTable, alphadeg) * md.b / (2 * V)
    CndA = interp1(A, md.CndATable, alphadeg)
    CndR = interp1(A, md.CndRTable, alphadeg)
    CndAS = interp1(A, md.CndASTable, alphadeg)

    Cn = Cnbeta * betar + Cnp * x[6] + Cnr * x[8] + (CndA * u[1] + CndR * u[2] + CndAS * u[4])

    return AeroOut(CD, CL, CY, Cl, Cm, Cn, float(Thrust))


def mach_model(
    x: np.ndarray, u: np.ndarray, alphar: float, betar: float, V: float, md: ModelData
) -> AeroOut:
    """Mach-dependent, low-angle-of-attack aerodynamic model.

    Coefficients are tabulated against Mach number; the angle-of-attack effect
    enters linearly through ``CLAlpha`` and ``CmAlpha``.  Mach outside the
    tabulated range (0 to 0.9) yields NaN, matching MATLAB's ``interp1``.
    """
    air_dens, _air_pres, _temp, sound_speed = atmos(-x[5])
    Thrust = _thrust(u[3], x[5], air_dens, md.StaticThrust)

    Mach = V / sound_speed
    M = md.indep  # MachTable
    if STRICT_TABLES:
        _check_range(Mach, M, "Mach number", md)

    # --- Current longitudinal characteristics ----------------------------
    # Lift coefficient
    CLStat = interp1(M, md.CLTable, Mach)
    CLAlpha = interp1(M, md.CLAlphaTable, Mach)
    CLq = interp1(M, md.CLqHatTable, Mach) * md.cBar / (2 * V)
    CLdE = interp1(M, md.CLdETable, Mach)
    CLdF = interp1(M, md.CLdFTable, Mach)
    CLdS = interp1(M, md.CLdSTable, Mach)

    CL = CLStat + CLAlpha * alphar + CLq * x[7] + CLdE * u[0] + CLdF * u[5] + CLdS * u[6]

    # Drag coefficient
    CDStat = interp1(M, md.CDTable, Mach)
    CDq = interp1(M, md.CDqHatTable, Mach) * md.cBar / (2 * V)
    CDdE = interp1(M, md.CDdETable, Mach)
    CDdF = interp1(M, md.CDdFTable, Mach)
    CDdS = interp1(M, md.CDdSTable, Mach)

    CD = CDStat + md.epsilon * CL**2 + CDq * x[7] + CDdE * u[0] + CDdF * u[5] + CDdS * u[6]

    # Pitching moment coefficient
    CmStat = interp1(M, md.CmTable, Mach)
    CmAlpha = interp1(M, md.CmAlphaTable, Mach)
    Cmq = interp1(M, md.CmqHatTable, Mach) * md.cBar / (2 * V)
    CmdE = interp1(M, md.CmdETable, Mach)
    CmdF = interp1(M, md.CmdFTable, Mach)
    CmdS = interp1(M, md.CmdSTable, Mach)

    # MB339 tables already describe moments about the reference c.g. Adding
    # -CL*SMsim would count that static-margin contribution a second time,
    # and would also alter the tabulated rate and control derivatives.
    # Keep the source-derived models' legacy behavior unchanged.
    legacy_sm_term = -CL * md.SMsim if md.moment_reference == "legacy_shift" else 0.0
    Cm = (
        CmStat
        + CmAlpha * alphar
        + legacy_sm_term
        + Cmq * x[7]
        + CmdE * u[0]
        + CmdF * u[5]
        + CmdS * u[6]
    )

    # --- Current lateral-directional characteristics ---------------------
    # Side-force coefficient
    CYBeta = interp1(M, md.CYBetaTable, Mach)
    CYp = interp1(M, md.CYpHatTable, Mach) * md.b / (2 * V)
    CYr = interp1(M, md.CYrHatTable, Mach) * md.b / (2 * V)
    CYdA = interp1(M, md.CYdATable, Mach)
    CYdR = interp1(M, md.CYdRTable, Mach)
    CYdAS = interp1(M, md.CYdASTable, Mach)

    CY = CYBeta * betar + CYp * x[6] + CYr * x[8] + CYdA * u[1] + CYdR * u[2] + CYdAS * u[4]

    # Rolling moment coefficient
    ClBeta = interp1(M, md.ClBetaTable, Mach)
    Clp = interp1(M, md.ClpHatTable, Mach) * md.b / (2 * V)
    Clr = interp1(M, md.ClrHatTable, Mach) * md.b / (2 * V)
    CldA = interp1(M, md.CldATable, Mach)
    CldR = interp1(M, md.CldRTable, Mach)
    CldAS = interp1(M, md.CldASTable, Mach)

    Cl = ClBeta * betar + Clp * x[6] + Clr * x[8] + CldA * u[1] + CldR * u[2] + CldAS * u[4]

    # Yawing moment coefficient
    CnBeta = interp1(M, md.CnBetaTable, Mach)
    Cnp = interp1(M, md.CnpHatTable, Mach) * md.b / (2 * V)
    Cnr = interp1(M, md.CnrHatTable, Mach) * md.b / (2 * V)
    CndA = interp1(M, md.CndATable, Mach)
    CndR = interp1(M, md.CndRTable, Mach)
    CndAS = interp1(M, md.CndASTable, Mach)

    Cn = CnBeta * betar + Cnp * x[6] + Cnr * x[8] + CndA * u[1] + CndR * u[2] + CndAS * u[4]

    return AeroOut(CD, CL, CY, Cl, Cm, Cn, float(Thrust))


def aero_model(
    x: np.ndarray, u: np.ndarray, alphar: float, betar: float, V: float, md: ModelData
) -> AeroOut:
    """Dispatch on ``md.MODEL``, the way the ``switch MODEL`` in EoMv2.m does."""
    if md.MODEL == "Imported":
        from .jsbsim_data import imported_aero
        return imported_aero(x,u,alphar,betar,V,md)
    if md.MODEL == "Alph":
        return alpha_model(x, u, alphar, betar, V, md)
    if md.MODEL == "Mach":
        return mach_model(x, u, alphar, betar, V, md)
    if md.MODEL == "Derivative":
        from .reference_aircraft import reference_aero
        return reference_aero(x, u, alphar, V, md)
    raise ValueError(f"aero_model: unknown MODEL {md.MODEL!r}")
