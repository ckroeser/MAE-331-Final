"""Exercise 4 -- the equations of motion.

This is the centre of the whole simulation: twelve first-order differential
equations that say how the aircraft's state changes from one instant to the
next.  Everything else in the program -- the trim search, the linear model, the
integrator, the plots -- exists to feed these equations or to look at what they
produce.

WHAT YOU ARE GIVEN
    The flight condition has already been worked out for you: air density,
    the wind, the rotation matrix, the aerodynamic coefficients and the thrust.
    They arrive as ordinary numbers, in SI units.

WHAT YOU WRITE
    The twelve derivatives, in the marked block.  Three translational, three
    for position, three rotational, three for attitude.

HOW TO CHECK YOUR WORK
    python exercises/ex4_equations_of_motion.py

    The checker runs your function at five flight conditions, starting from
    straight and level -- where only the forces and gravity matter -- and
    working up to a general manoeuvre.  The first case that fails tells you
    which group of terms to look at.  When all five pass, the script flies your
    equations and plots the result.

STATE VECTOR x                      CONTROL VECTOR u
    x[0]  u,     m/s                    u[0]  elevator,   rad
    x[1]  v,     m/s                    u[1]  aileron,    rad
    x[2]  w,     m/s                    u[2]  rudder,     rad
    x[3]  x north, m                    u[3]  throttle,   fraction
    x[4]  y east,  m                    u[4]  spoiler,    rad
    x[5]  z down,  m  (z = -altitude)   u[5]  flap,       rad
    x[6]  p,     rad/s                  u[6]  stabilator, rad
    x[7]  q,     rad/s
    x[8]  r,     rad/s
    x[9]  phi,   rad
    x[10] theta, rad
    x[11] psi,   rad
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flightv2.aero import aero_model  # noqa: E402
from flightv2.atmosphere import atmos  # noqa: E402
from flightv2.rotation import dcm, wind_field  # noqa: E402
from flightv2.teaching import check, fly  # noqa: E402

GRAVITY = 9.80665  # m/s^2


def eom(t, x, st):
    """Return the twelve state derivatives at time ``t`` and state ``x``.

    ``st`` carries the vehicle: ``st.md.mSim`` is the mass in kg,
    ``st.md.Ixx``, ``Iyy``, ``Izz``, ``Ixz`` the inertias in kg-m^2,
    ``st.md.S`` the reference area in m^2, ``st.md.b`` the span and
    ``st.md.cBar`` the mean aerodynamic chord, both in m.
    """
    x = np.array(x, dtype=float).ravel()
    md = st.md

    # ------------------------------------------------------------------
    # GIVEN -- the flight condition.  Read it, but you do not have to write it.
    # ------------------------------------------------------------------
    HEB = dcm(x[9], x[10], x[11])  # Earth axes -> body axes

    x[5] = min(x[5], 0.0)  # never let the aircraft go underground
    air_dens = atmos(-x[5]).airDens  # kg/m^3

    windb = wind_field(-x[5], x[9], x[10], x[11])  # body-axis wind, m/s
    gb = HEB @ np.array([0.0, 0.0, GRAVITY])  # gravity in body axes, m/s^2

    x[0] = max(x[0], 0.0)  # no flying backwards
    Va = x[0:3] + windb  # air-relative velocity, m/s
    V = float(np.sqrt(Va @ Va))  # true airspeed, m/s
    alphar = np.arctan(Va[2] / abs(Va[0]))  # angle of attack, rad
    betar = np.arcsin(Va[1] / V)  # sideslip angle, rad
    qbar = 0.5 * air_dens * V**2  # dynamic pressure, N/m^2

    uTotal = st.total_control(t)  # the control vector being flown
    CD, CL, CY, Cl, Cm, Cn, Thrust = aero_model(x, uTotal, alphar, betar, V, md)

    # Lift and drag act along the wind axes; rotate them into body axes.
    qbarS = qbar * md.S
    CX = -CD * np.cos(alphar) + CL * np.sin(alphar)
    CZ = -CD * np.sin(alphar) - CL * np.cos(alphar)

    # Body-axis specific forces, m/s^2, and moments, N-m
    Xb = (CX * qbarS + Thrust) / md.mSim
    Yb = CY * qbarS / md.mSim
    Zb = CZ * qbarS / md.mSim
    Lb = Cl * qbarS * md.b  # rolling moment
    Mb = Cm * qbarS * md.cBar  # pitching moment
    Nb = Cn * qbarS * md.b  # yawing moment

    Ixx, Iyy, Izz, Ixz = md.Ixx, md.Iyy, md.Izz, md.Ixz

    # ==================================================================
    # YOUR CODE STARTS HERE
    # ==================================================================

    # --- Translational acceleration in body axes ----------------------
    # The body frame is rotating, so the acceleration of the aircraft is not
    # simply force over mass: there is a term coupling the body rates to the
    # velocity components.  Add the body-axis gravity gb as well.
    xd1 = 0.0  # du/dt
    xd2 = 0.0  # dv/dt
    xd3 = 0.0  # dw/dt

    # --- Position rate in Earth axes ----------------------------------
    # The velocity is known in body axes; the position is wanted in Earth
    # axes.  HEB takes Earth to body, so you need to go the other way.
    xd4 = 0.0  # dx/dt, north
    xd5 = 0.0  # dy/dt, east
    xd6 = 0.0  # dz/dt, down

    # --- Angular acceleration in body axes ----------------------------
    # Roll and yaw are coupled by the product of inertia Ixz, so those two
    # equations have to be solved together; both end up divided by
    # (Ixx*Izz - Ixz^2).  Pitch is uncoupled and much simpler.
    xd7 = 0.0  # dp/dt
    xd8 = 0.0  # dq/dt
    xd9 = 0.0  # dr/dt

    # --- Euler angle rates --------------------------------------------
    # The body rates p, q, r are NOT the rates of change of the Euler
    # angles.  Write the kinematic relation between them.
    #
    # Guard against the singularity at 90 deg of pitch first: the reference
    # implementation floors |cos(theta)| at 1e-5, and the checker expects the
    # same, so keep this.
    cos_pitch = np.cos(x[10])
    if abs(cos_pitch) <= 0.00001:
        cos_pitch = 0.00001 * np.sign(cos_pitch)
    tan_pitch = np.sin(x[10]) / cos_pitch

    xd10 = 0.0  # dphi/dt
    xd11 = 0.0  # dtheta/dt
    xd12 = 0.0  # dpsi/dt

    # ==================================================================
    # YOUR CODE ENDS HERE
    # ==================================================================

    return np.array(
        [xd1, xd2, xd3, xd4, xd5, xd6, xd7, xd8, xd9, xd10, xd11, xd12],
        dtype=float,
    )


if __name__ == "__main__":
    report = check(eom=eom)
    if report:
        print("\nAll cases passed. Flying your equations of motion...\n")
        from flightv2 import Config

        fly(Config(LINEAR=1), eom=eom)
