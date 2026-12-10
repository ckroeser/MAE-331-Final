"""EoMv2.m / EoMQv2.m / TrimCostv2.m / LinModelv2.m / event.m.

Ports of the equations of motion and the two functions layered on top of them
(Copyright 2023-2024 by Robert F. Stengel).

MATLAB carries the vehicle data, the nominal control vector and the control
history in ``global`` variables.  Here they live on a :class:`SimState`, which
is passed explicitly to every function.  ``SimState.u`` and ``SimState.x`` are
still mutated by :func:`trim_cost` and :func:`lin_model`, exactly as the
globals are in MATLAB, because the trim and linearisation code reads them back
afterwards.

State vector, Euler-angle option::

    x[0:3]   Body-axis inertial velocity, [ub vb wb], m/s
    x[3:6]   Position of c.m. WRT Earth, [xe ye ze], m; ze = -altitude
    x[6:9]   Body-axis angular rate, [pr qr rr], rad/s
    x[9:12]  Euler angles WRT Earth, [phir thetar psir], rad

State vector, quaternion option: ``x[9:13]`` becomes ``[q1 q2 q3 q4]``.

Control vector::

    u[0] Elevator, rad, positive trailing edge down
    u[1] Aileron, rad, positive left trailing edge down
    u[2] Rudder, rad, positive trailing edge left
    u[3] Throttle, fraction
    u[4] Asymmetric spoiler, rad
    u[5] Flap, rad
    u[6] Stabilator, rad
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .aero import aero_model
from .atmosphere import atmos
from .matlab import interp1
from .models import ModelData
from .rotation import dcm, rmq, wind_field

__all__ = ["SimState", "event", "eom", "eomq", "trim_cost", "lin_model", "GRAVITY"]

#: Gravitational acceleration, m/s^2
GRAVITY = 9.80665


@dataclass
class SimState:
    """Stand-in for the MATLAB ``global`` block shared by the EoM functions."""

    md: ModelData  # Vehicle data; supplies MODEL, mass, inertia, geometry
    u: np.ndarray  # Nominal control vector, 7 elements
    x: np.ndarray  # Nominal state vector, 12 elements
    V: float  # True airspeed at the trim condition, m/s
    tuHis: np.ndarray  # Times for the control perturbation history, s
    deluHis: np.ndarray  # Control perturbation history, one column per effector
    CONHIS: int = 1  # Apply the stored control history
    RUNNING: int = 0  # Set to 1 only during the flight-path simulation
    TrimHist: list = field(default_factory=list)  # [dS, dT, theta, J] per iteration

    #: EoMQv2.m calls ``WindField(x(3), ...)`` -- the normal body-axis velocity
    #: -- where EoMv2.m passes altitude. Querying below the wind table gives
    #: NaN even with zero wind. False is the corrected default; True is an
    #: explicit source-comparison option for direct SimState users.
    eomq_wind_height_from_w: bool = False

    def total_control(self, t: float) -> np.ndarray:
        """Nominal control plus the interpolated perturbation history at ``t``."""
        if self.CONHIS >= 1 and self.RUNNING == 1:
            u_inc = interp1(self.tuHis, self.deluHis, t)
            return self.u + np.asarray(u_inc, dtype=float).ravel()
        return self.u


def event(t: float, x: np.ndarray, st: SimState | None = None) -> float:
    """Terminal event: altitude passing down through zero.

    MATLAB flags this with ``isterminal = 1`` and ``direction = 1``; the SciPy
    attributes below carry the same meaning for ``solve_ivp``.  ``st`` is
    accepted and ignored so the event can share ``solve_ivp``'s ``args``.
    """
    return float(np.real(x[5]))  # detect x(6) increasing through 0


event.terminal = True
event.direction = 1


def _atmosphere_and_gravity(x: np.ndarray, HEB: np.ndarray):
    """Air density at the current altitude and the body-axis gravity vector.

    ``x`` is modified in place by the altitude limit, so callers must pass a
    copy rather than the integrator's own state.
    """
    # Atmospheric state
    x[5] = min(x[5], 0.0)  # Limit x(6) <= 0 m
    air_dens = atmos(-x[5]).airDens

    # Body-axis gravity components
    gb = HEB @ np.array([0.0, 0.0, GRAVITY])

    return air_dens, gb


def _dynamics(
    st: SimState,
    x: np.ndarray,
    gb: np.ndarray,
    HEB: np.ndarray,
    windb: np.ndarray,
    air_dens: float,
    uTotal: np.ndarray,
):
    """Air-relative flight condition, aero build-up, and the nine common ODEs."""
    md = st.md

    # Air-relative velocity vector
    x[0] = max(x[0], 0.0)  # Limit axial velocity to >= 0 m/s
    Va = x[0:3] + windb
    V = float(np.sqrt(Va @ Va))
    if not np.isfinite(V) or V <= 0:
        raise ValueError("Air-relative velocity must be finite and nonzero; check wind/table bounds")
    alphar = np.arctan2(Va[2], abs(Va[0]))
    betar = np.arcsin(np.clip(Va[1] / V, -1.0, 1.0))
    qbar = 0.5 * air_dens * V**2

    # Force and moment coefficients
    CD, CL, CY, Cl, Cm, Cn, Thrust = aero_model(x, uTotal, alphar, betar, V, md)

    qbarS = qbar * md.S

    CX = -CD * np.cos(alphar) + CL * np.sin(alphar)  # Body-axis X coefficient
    CZ = -CD * np.sin(alphar) - CL * np.cos(alphar)  # Body-axis Z coefficient

    # State accelerations
    Xb = (CX * qbarS + Thrust) / md.mSim
    Yb = CY * qbarS / md.mSim
    Zb = CZ * qbarS / md.mSim
    Lb = Cl * qbarS * md.b
    Mb = Cm * qbarS * md.cBar
    Nb = Cn * qbarS * md.b

    # Dynamic equations
    xd1 = Xb + gb[0] + x[8] * x[1] - x[7] * x[2]
    xd2 = Yb + gb[1] - x[8] * x[0] + x[6] * x[2]
    xd3 = Zb + gb[2] + x[7] * x[0] - x[6] * x[1]

    y = HEB.T @ x[0:3]
    xd4, xd5, xd6 = y[0], y[1], y[2]

    Ixx, Iyy, Izz, Ixz = md.Ixx, md.Iyy, md.Izz, md.Ixz
    denom = Ixx * Izz - Ixz**2

    xd7 = (
        Izz * Lb
        + Ixz * Nb
        - (Ixz * (Iyy - Ixx - Izz) * x[6] + (Ixz**2 + Izz * (Izz - Iyy)) * x[8]) * x[7]
    ) / denom
    xd8 = (Mb - (Ixx - Izz) * x[6] * x[8] - Ixz * (x[6] ** 2 - x[8] ** 2)) / Iyy
    xd9 = (
        Ixz * Lb
        + Ixx * Nb
        + (Ixz * (Iyy - Ixx - Izz) * x[8] + (Ixz**2 + Ixx * (Ixx - Iyy)) * x[6]) * x[7]
    ) / denom

    if md.MODEL == "Imported" and 'inertia_tensor' in md.geometry:
        inertia = md.geometry['inertia_tensor']
        omega = x[6:9]
        xd7, xd8, xd9 = np.linalg.solve(
            inertia, np.array([Lb, Mb, Nb]) - np.cross(omega, inertia @ omega))

    if md.MODEL == "Imported" and md.geometry['imported_aero'].data.get('alpha_dot_coupling'):
        if np.max(np.abs(windb)) > 1e-12:
            raise ValueError('Imported alpha-dot coupling currently requires zero wind')
        from .jsbsim_data import solve_alpha_dot
        xd1, xd2, xd3, xd7, xd8, xd9 = solve_alpha_dot(
            md, x, V, alphar, betar, uTotal, [xd1, xd2, xd3, xd7, xd8, xd9])

    if md.reference is not None:
        # Acceleration derivatives are implicit: E * velocity_rate_dot = RHS.
        # Solve once, after assembling forces, gravity and rigid-body transport.
        xd1, xd2, xd3, xd7, xd8, xd9 = np.linalg.solve(
            md.reference.E, [xd1, xd2, xd3, xd7, xd8, xd9]
        )
    return xd1, xd2, xd3, xd4, xd5, xd6, xd7, xd8, xd9


def eom(t: float, x: np.ndarray, st: SimState) -> np.ndarray:
    """EoMv2.m -- equations of motion using Euler angles.

    Returns the 12-element state derivative.  The caller's ``x`` is not
    modified: the axial-velocity and altitude limits that MATLAB applies to its
    pass-by-value copy are applied to a copy here, so the integrator's state is
    left alone.
    """
    x = np.array(x, dtype=float).ravel()

    # Earth-to-body-axis transformation matrix
    HEB = dcm(x[9], x[10], x[11])

    air_dens, gb = _atmosphere_and_gravity(x, HEB)

    # Body-axis wind field
    windb = wind_field(-x[5], x[9], x[10], x[11])

    # Incremental flight control effects
    uTotal = st.total_control(t)

    xd1, xd2, xd3, xd4, xd5, xd6, xd7, xd8, xd9 = _dynamics(
        st, x, gb, HEB, windb, air_dens, uTotal
    )

    cos_pitch = np.cos(x[10])
    if abs(cos_pitch) <= 0.00001:
        cos_pitch = 0.00001 * np.sign(cos_pitch)
    tan_pitch = np.sin(x[10]) / cos_pitch

    xd10 = x[6] + (np.sin(x[9]) * x[7] + np.cos(x[9]) * x[8]) * tan_pitch
    xd11 = np.cos(x[9]) * x[7] - np.sin(x[9]) * x[8]
    xd12 = (np.sin(x[9]) * x[7] + np.cos(x[9]) * x[8]) / cos_pitch

    return np.array(
        [xd1, xd2, xd3, xd4, xd5, xd6, xd7, xd8, xd9, xd10, xd11, xd12], dtype=float
    )


def eomq(t: float, x: np.ndarray, st: SimState) -> np.ndarray:
    """EoMQv2.m -- equations of motion using the quaternion.

    Returns the 13-element state derivative.  Non-singular throughout the
    flight envelope, unlike the Euler-angle form, which needs the small-angle
    guard on ``cos(theta)``.
    """
    x = np.array(x, dtype=float).ravel()

    # Earth-to-body-axis transformation matrix
    HEB = rmq(x[9], x[10], x[11], x[12])

    air_dens, gb = _atmosphere_and_gravity(x, HEB)

    # Body-axis wind field
    Phi = np.arctan2(
        2 * (x[9] * x[12] + x[10] * x[11]), 1 - 2 * (x[9] ** 2 + x[10] ** 2)
    )
    Theta = np.arcsin(np.clip(2 * (x[10] * x[12] - x[9] * x[11]), -1.0, 1.0))
    Psi = np.arctan2(
        2 * (x[11] * x[12] + x[9] * x[10]), 1 - 2 * (x[10] ** 2 + x[11] ** 2)
    )
    height = x[2] if st.eomq_wind_height_from_w else -x[5]
    windb = wind_field(height, Phi, Theta, Psi)

    # Incremental flight control effects
    uTotal = st.total_control(t)

    xd1, xd2, xd3, xd4, xd5, xd6, xd7, xd8, xd9 = _dynamics(
        st, x, gb, HEB, windb, air_dens, uTotal
    )

    # Quaternion propagation
    p, q, r = x[6], x[7], x[8]
    Q = 0.5 * np.array(
        [
            [0.0, r, -q, p],
            [-r, 0.0, p, q],
            [q, -p, 0.0, r],
            [-p, -q, -r, 0.0],
        ]
    )
    qd = Q @ x[9:13]

    return np.array(
        [xd1, xd2, xd3, xd4, xd5, xd6, xd7, xd8, xd9, qd[0], qd[1], qd[2], qd[3]],
        dtype=float,
    )


#: Weighting matrix R in the trim cost; identity, as in TrimCostv2.m.
_TRIM_R = np.eye(3)


def trim_cost(opt_param, st: SimState) -> float:
    """TrimCostv2.m -- quadratic cost for longitudinal trim in level flight.

    ``opt_param`` is ``[stabilator (rad), throttle (fraction), pitch angle (rad)]``.
    The cost is the squared norm of the axial, normal and pitch accelerations,
    so a perfect trim scores zero.  Like MATLAB, this writes the trial control
    and state back onto the shared state and appends to ``TrimHist``.
    """
    opt_param = np.asarray(opt_param, dtype=float).ravel()

    u = st.u.copy()
    u[3] = opt_param[1]
    u[6] = opt_param[0]
    st.u = u

    x = st.x.copy()
    x[10] = opt_param[2]
    windb = wind_field(-x[5], x[9], x[10], x[11])
    x[:3] = np.array([st.V*np.cos(opt_param[2]), 0.0,
                     st.V*np.sin(opt_param[2])]) - windb
    st.x = x

    # Call to equations of motion (using DCM)
    xdot = eom(1.0, x, st)

    x_cost = np.array([xdot[0], xdot[2], xdot[7]])
    J = float(x_cost @ _TRIM_R @ x_cost)

    st.TrimHist.append([opt_param[0], opt_param[1], opt_param[2], J])
    return J


def lin_model(tj: float, xj: np.ndarray, st: SimState) -> np.ndarray:
    """LinModelv2.m -- EoM with the controls appended as dummy states.

    The Jacobian of this 19-element function at the trim point gives
    ``[F | G]``: the first twelve columns are the stability derivatives, the
    last seven the control derivatives.  Mutates ``st.u``, as MATLAB does.
    """
    xj = np.asarray(xj, dtype=float).ravel()
    x = xj[0:12]
    st.u = xj[12:19].copy()
    xdot = eom(tj, x, st)
    return np.concatenate([xdot, np.zeros(7)])
