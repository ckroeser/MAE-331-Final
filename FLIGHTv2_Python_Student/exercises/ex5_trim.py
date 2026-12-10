"""Exercise 5 -- trimming for steady, level flight.

Before you can simulate anything interesting you have to start somewhere
sensible.  "Trimmed" means the accelerations are all zero: the aircraft will go
on doing exactly what it is doing.  Finding that condition is an optimisation,
and this is the function being optimised.

THE IDEA
    There are three unknowns -- stabilator angle, throttle setting and pitch
    angle -- and three accelerations that have to vanish: axial, normal, and
    pitch.  So define a cost that is zero only when all three are zero,

        J = udot^2 + wdot^2 + qdot^2

    and hand it to a search routine.  The downhill simplex method drives J down
    to about 1e-12, and the answer is the trim condition.

    Notice what this buys you: you never had to derive the trim equations.  You
    only had to say what "trimmed" means, and let the equations of motion you
    already wrote tell you when you are there.

WHAT YOU WRITE
    Given a trial ``[stabilator, throttle, pitch angle]``, build the control
    and state vectors it implies, call the equations of motion, and return the
    cost.

WHY LEVEL FLIGHT PINS THE STATE
    At a given airspeed V with no flight path angle, choosing the pitch angle
    theta fixes the body-axis velocity components: the aircraft is flying
    horizontally at V, so u = V*cos(theta) and w = V*sin(theta).

HOW TO CHECK YOUR WORK
    python exercises/ex5_trim.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flightv2.equations_of_motion import eom  # noqa: E402
from flightv2.teaching import check, fly  # noqa: E402


def trim_cost(opt_param, st):
    """Return the scalar trim cost for the trial ``opt_param``.

    ``opt_param`` is ``[stabilator (rad), throttle (fraction), pitch (rad)]``.

    ``st`` holds the current nominal control ``st.u`` and state ``st.x``, and
    the airspeed ``st.V`` being trimmed for.  Write the trial values back onto
    ``st.u`` and ``st.x`` before calling the equations of motion, and append
    ``[dS, dT, theta, J]`` to ``st.TrimHist`` so the iteration can be plotted.
    """
    opt_param = np.asarray(opt_param, dtype=float).ravel()

    # ==================================================================
    # YOUR CODE STARTS HERE
    # ==================================================================

    # Build the trial control vector: copy st.u, then set the throttle
    # (index 3) and the stabilator (index 6) from opt_param.
    u = st.u.copy()
    st.u = u

    # Build the trial state vector: copy st.x, then set u (index 0),
    # w (index 2) and theta (index 10) for level flight at st.V.
    x = st.x.copy()
    st.x = x

    # Call the equations of motion.  Any time argument will do -- the model has
    # no explicit time dependence at a fixed control setting.
    xdot = eom(1.0, x, st)

    # The cost: the squared magnitude of the axial, normal and pitch
    # accelerations, i.e. xdot[0], xdot[2] and xdot[7].
    J = 0.0

    # ==================================================================
    # YOUR CODE ENDS HERE
    # ==================================================================

    st.TrimHist.append([opt_param[0], opt_param[1], opt_param[2], J])
    return float(J)


def self_test(fn):
    """The cost must be non-negative, and lowest at the known solution."""
    from flightv2.teaching import reference_state

    solution = np.array([-0.048562, 0.189208, 0.077368])
    guesses = [
        ("the known solution", solution),
        ("stabilator 3 deg off", solution + [0.05, 0, 0]),
        ("throttle 20% off", solution + [0, 0.20, 0]),
        ("pitch 5 deg off", solution + [0, 0, 0.087]),
    ]
    costs = []
    for name, param in guesses:
        st, _x, _u = reference_state("BusinJetM")
        st.TrimHist = []
        J = fn(param, st)
        costs.append(J)
        print(f"  J = {J:12.6g}   {name}")

    if all(c == costs[0] for c in costs):
        print("  FAIL every guess costs the same -- the cost is not being computed")
    elif any(c < 0 for c in costs):
        print("  FAIL a cost came out negative -- did you square the terms?")
    elif costs[0] >= min(costs[1:]):
        print("  FAIL a wrong guess scores at least as well as the solution")
    else:
        print("  ok   non-negative, and lowest at the known solution")


if __name__ == "__main__":
    print("Cost surface:")
    self_test(trim_cost)
    print()
    report = check(trim_cost=trim_cost)
    if report:
        print("\nAll cases passed. Trimming and flying with your cost function...\n")
        from flightv2 import Config

        fly(Config(ACtype="BusinJetM", LINEAR=1), trim_cost=trim_cost)
