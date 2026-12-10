"""Exercise 3 -- the aerodynamic build-up.

The equations of motion need six force and moment coefficients and a thrust.
This is where they come from: a table lookup for the value at the current
flight condition, plus a linear correction for every angular rate and every
control deflection.

This is the Mach-dependent model, so every table is indexed by Mach number and
the angle of attack enters explicitly through ``CLAlpha`` and ``CmAlpha``.
(The alpha-dependent model tabulates against angle of attack instead, and then
the alpha effect is already inside the table.)

WHAT YOU WRITE
    Each coefficient as a sum of contributions.  The pattern is the same every
    time -- a value from the table, plus rate terms, plus control terms:

        C = C_table + C_alpha*alpha + C_q*q + C_dE*dE + C_dF*dF + C_dS*dS

    Two things to get right:

      * NON-DIMENSIONALISING THE RATES.  A pitch rate of 0.1 rad/s means
        something quite different at 60 m/s than at 300 m/s.  Longitudinal
        rate derivatives are made dimensionless with cBar/(2V), lateral ones
        with b/(2V).  Mixing the two up is the classic error, and it shows up
        as a damping ratio that is wrong by roughly the ratio of span to chord.

      * DRAG DEPENDS ON LIFT.  The induced drag term is epsilon*CL^2, so you
        must compute CL before CD.

HOW TO CHECK YOUR WORK
    python exercises/ex3_aerodynamic_model.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flightv2.aero import AeroOut  # noqa: E402
from flightv2.atmosphere import atmos  # noqa: E402
from flightv2.matlab import interp1  # noqa: E402
from flightv2.teaching import check, fly  # noqa: E402


def mach_model(x, u, alphar, betar, V, md):
    """Return ``AeroOut(CD, CL, CY, Cl, Cm, Cn, Thrust)``.

    ``x`` is the state, ``u`` the control vector, ``alphar`` and ``betar`` the
    angle of attack and sideslip angle in radians, ``V`` the true airspeed in
    m/s, and ``md`` the vehicle data.

    Useful members of ``md``: ``md.indep`` is the Mach table, ``md.cBar`` the
    mean aerodynamic chord, ``md.b`` the span, ``md.SMsim`` the static margin,
    ``md.epsilon`` the induced-drag factor, ``md.StaticThrust`` the sea-level
    static thrust, and every coefficient table by name, e.g. ``md.CLdETable``.

    Body rates are ``x[6]``, ``x[7]``, ``x[8]`` (p, q, r); the controls are
    ``u[0]`` elevator, ``u[1]`` aileron, ``u[2]`` rudder, ``u[3]`` throttle,
    ``u[4]`` spoiler, ``u[5]`` flap, ``u[6]`` stabilator.
    """
    air_dens, _air_pres, _temp, sound_speed = atmos(-x[5])
    Mach = V / sound_speed
    M = md.indep  # the Mach table every lookup is indexed on

    # ==================================================================
    # YOUR CODE STARTS HERE
    # ==================================================================

    # --- Thrust -------------------------------------------------------
    # Proportional to throttle and to the density ratio raised to the power
    # 0.7, with a lapse term (1 - exp((h - 17000)/2000)) where h = -x[5].
    Thrust = 0.0

    # --- Lift ---------------------------------------------------------
    # CLStat from the table, plus CLAlpha*alphar, plus the pitch-rate term
    # (remember cBar/(2V)), plus elevator, flap and stabilator.
    CL = 0.0

    # --- Drag ---------------------------------------------------------
    # Parasite drag from the table, plus epsilon*CL^2, plus rate and control
    # terms.  CL must already be computed.
    CD = 0.0

    # --- Pitching moment ----------------------------------------------
    # CmStat + CmAlpha*alphar, then subtract CL*md.SMsim to account for the
    # centre of mass sitting away from the reference point, then the rate and
    # control terms.
    Cm = 0.0

    # --- Side force ---------------------------------------------------
    # CYBeta*betar plus roll- and yaw-rate terms -- these use b/(2V) -- plus
    # aileron, rudder and spoiler.
    CY = 0.0

    # --- Rolling moment -----------------------------------------------
    Cl = 0.0

    # --- Yawing moment ------------------------------------------------
    Cn = 0.0

    # ==================================================================
    # YOUR CODE ENDS HERE
    # ==================================================================

    return AeroOut(CD, CL, CY, Cl, Cm, Cn, float(Thrust))


def self_test(fn, md):
    """Signs you can reason about before checking any numbers."""
    x = np.zeros(12)
    x[0], x[5] = 150.0, -3050.0
    u = np.zeros(7)
    u[3] = 0.5
    base = fn(x, u, 0.0, 0.0, 150.0, md)

    up = fn(x, u, 0.05, 0.0, 150.0, md)  # +2.9 deg angle of attack
    checks = [
        ("angle of attack raises lift", up.CL > base.CL),
        ("angle of attack raises drag", up.CD > base.CD),
        ("angle of attack gives a nose-down moment", up.Cm < base.Cm),
        ("throttle produces positive thrust", base.Thrust > 0),
    ]
    slip = fn(x, u, 0.0, 0.05, 150.0, md)
    checks.append(("sideslip gives a restoring side force", slip.CY < 0))
    checks.append(("sideslip gives a weathercock yawing moment", slip.Cn > 0))
    for name, ok in checks:
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")


if __name__ == "__main__":
    from flightv2 import load_model

    print("Signs:")
    self_test(mach_model, load_model("BusinJetM"))
    print()
    report = check(mach_model=mach_model)
    if report:
        print("\nAll cases passed. Flying with your aerodynamic model...\n")
        from flightv2 import Config

        fly(Config(ACtype="BusinJetM", LINEAR=1), mach_model=mach_model)
