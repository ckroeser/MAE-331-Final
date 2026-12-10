"""Support for writing the formulas yourself.

The simulation is a lot of scaffolding -- integrators, table lookups, trim
searches, plotting -- wrapped around a small core of physics. This module lets
you replace any one piece of that core with your own function, check it against
the reference, and then fly it.

Three entry points:

:func:`check`
    Grade your function against the reference on a set of flight conditions
    chosen to isolate one group of terms at a time, and say which output is
    wrong and what usually causes it.
:func:`fly`
    Run the whole simulation -- trim, linear model, flight path, plots -- with
    your function in place of the reference.
:func:`summary`
    A compact readout of a result: flight condition, trim, and the named modes.

Typical use in a problem set::

    from flightv2.teaching import check, fly

    def eom(t, x, st):
        ...                      # your equations of motion
        return xdot

    check(eom=eom)               # is it right?
    fly(eom=eom)                 # fly it

Replacements are installed by rebinding the name inside the modules that use
it, and undone afterwards. That is deliberate: it keeps the library itself free
of teaching hooks, so what you read in ``equations_of_motion.py`` is the physics
and nothing else.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

import numpy as np

# The modules a replacement has to be installed into.
from . import aero as _aero_mod
from . import atmosphere as _atmos_mod
from . import equations_of_motion as _eom_mod
from . import flight as _flight_mod
from . import rotation as _rotation_mod
from .flight import Config, Result, run
from .models import load_model
from .natfreq import classify_modes

__all__ = [
    "check",
    "fly",
    "summary",
    "using",
    "reference_state",
    "Report",
    "REPLACEABLE",
]

D2R = np.pi / 180.0
R2D = 180.0 / np.pi

# ---------------------------------------------------------------------------
# What can be replaced, and where each name is used
# ---------------------------------------------------------------------------
#: Every piece you can write yourself, mapped to the places it is referenced.
#: Each module does ``from .rotation import dcm`` and so on, so the name has to
#: be rebound in each importer, not just where it is defined.
REPLACEABLE: dict[str, list[tuple[object, str]]] = {
    "dcm": [
        (_rotation_mod, "dcm"),
        (_eom_mod, "dcm"),
        (_flight_mod, "dcm"),
    ],
    "rmq": [
        (_rotation_mod, "rmq"),
        (_eom_mod, "rmq"),
    ],
    "wind_field": [
        (_rotation_mod, "wind_field"),
        (_eom_mod, "wind_field"),
        (_flight_mod, "wind_field"),
    ],
    "atmos": [
        (_atmos_mod, "atmos"),
        (_aero_mod, "atmos"),
        (_eom_mod, "atmos"),
        (_flight_mod, "atmos"),
    ],
    "alpha_model": [(_aero_mod, "alpha_model")],
    "mach_model": [(_aero_mod, "mach_model")],
    "eom": [
        (_eom_mod, "eom"),
        (_flight_mod, "eom"),
    ],
    "eomq": [
        (_eom_mod, "eomq"),
        (_flight_mod, "eomq"),
    ],
    "trim_cost": [
        (_eom_mod, "trim_cost"),
        (_flight_mod, "trim_cost"),
    ],
}


@contextmanager
def using(**replacements: Callable):
    """Temporarily put your functions in place of the reference ones.

    ``with using(dcm=my_dcm): ...`` runs the block with ``my_dcm`` wherever the
    library would have called :func:`flightv2.rotation.dcm`. Everything is put
    back on the way out, including if the block raises.
    """
    unknown = set(replacements) - set(REPLACEABLE)
    if unknown:
        raise ValueError(
            f"cannot replace {', '.join(sorted(unknown))}; "
            f"available: {', '.join(sorted(REPLACEABLE))}"
        )

    saved: list[tuple[object, str, object]] = []
    try:
        for name, fn in replacements.items():
            for module, attr in REPLACEABLE[name]:
                saved.append((module, attr, getattr(module, attr)))
                setattr(module, attr, fn)
        yield
    finally:
        for module, attr, original in reversed(saved):
            setattr(module, attr, original)


# ---------------------------------------------------------------------------
# Checking
# ---------------------------------------------------------------------------
class Outcome(NamedTuple):
    """How one test case went."""

    case: str
    passed: bool
    bad_outputs: list[str] = []
    detail: str = ""


@dataclass
class Report:
    """The result of :func:`check`, printed as a report card."""

    target: str
    outcomes: list[Outcome] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(o.passed for o in self.outcomes)

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        lines = [f"{self.target}: " + ("PASS" if self.passed else "FAIL")]
        if self.error:
            lines.append(f"  {self.error}")
        for o in self.outcomes:
            mark = "ok  " if o.passed else "FAIL"
            lines.append(f"  {mark} {o.case}")
            if o.detail:
                lines.extend("       " + line for line in o.detail.splitlines())
        return "\n".join(lines)


#: For each replaceable function: the name of every output, and a hint about
#: what is usually wrong when that particular output does not match.
_OUTPUT_INFO: dict[str, list[tuple[str, str]]] = {
    "eom": [
        ("xdot[0]  du/dt, axial acceleration, m/s^2",
         "Body-axis X force over mass, plus the body-axis gravity component, "
         "plus the r*v - q*w rotation term."),
        ("xdot[1]  dv/dt, side acceleration, m/s^2",
         "Y force over mass, plus gravity, plus -r*u + p*w."),
        ("xdot[2]  dw/dt, normal acceleration, m/s^2",
         "Z force over mass, plus gravity, plus q*u - p*v."),
        ("xdot[3]  dx/dt, north speed, m/s",
         "Body velocity rotated into Earth axes: the transpose of H_EB times "
         "[u v w]. A plain H_EB (not transposed) is the usual slip."),
        ("xdot[4]  dy/dt, east speed, m/s",
         "Second row of the same rotation."),
        ("xdot[5]  dz/dt, down speed, m/s",
         "Third row of the same rotation. Remember z is positive down, so a "
         "climb is negative."),
        ("xdot[6]  dp/dt, roll acceleration, rad/s^2",
         "The roll and yaw equations are coupled through the product of "
         "inertia Ixz; both are divided by (Ixx*Izz - Ixz^2). Check the sign "
         "of the Ixz*(Iyy - Ixx - Izz) term."),
        ("xdot[7]  dq/dt, pitch acceleration, rad/s^2",
         "(M - (Ixx - Izz)*p*r - Ixz*(p^2 - r^2)) / Iyy."),
        ("xdot[8]  dr/dt, yaw acceleration, rad/s^2",
         "The other half of the roll-yaw pair; same denominator as xdot[6]."),
        ("xdot[9]  dphi/dt, roll rate of the Euler angle, rad/s",
         "p + (sin(phi)*q + cos(phi)*r)*tan(theta). This is the kinematic "
         "relation, not the body rate p on its own."),
        ("xdot[10] dtheta/dt, rad/s",
         "cos(phi)*q - sin(phi)*r."),
        ("xdot[11] dpsi/dt, rad/s",
         "(sin(phi)*q + cos(phi)*r) / cos(theta). This is the term that blows "
         "up at 90 deg of pitch, which is why the quaternion form exists."),
    ],
    "eomq": [
        ("xdot[0]  du/dt, m/s^2", "As in the Euler form."),
        ("xdot[1]  dv/dt, m/s^2", "As in the Euler form."),
        ("xdot[2]  dw/dt, m/s^2", "As in the Euler form."),
        ("xdot[3]  dx/dt, m/s", "Rotation built from the quaternion, transposed."),
        ("xdot[4]  dy/dt, m/s", "Rotation built from the quaternion, transposed."),
        ("xdot[5]  dz/dt, m/s", "Rotation built from the quaternion, transposed."),
        ("xdot[6]  dp/dt, rad/s^2", "As in the Euler form."),
        ("xdot[7]  dq/dt, rad/s^2", "As in the Euler form."),
        ("xdot[8]  dr/dt, rad/s^2", "As in the Euler form."),
        ("xdot[9]  dq1/dt", "Quaternion propagation: 0.5 * Q * q, with Q built "
                            "from the body rates. Check the signs in Q -- it "
                            "must be skew-symmetric."),
        ("xdot[10] dq2/dt", "Same matrix, second row."),
        ("xdot[11] dq3/dt", "Same matrix, third row."),
        ("xdot[12] dq4/dt", "Same matrix, fourth row: -p*q1 - q*q2 - r*q3, halved."),
    ],
    "dcm": [
        ("H[0,0]", "Row 1 is the body x axis in Earth components."),
        ("H[0,1]", "Row 1 is the body x axis in Earth components."),
        ("H[0,2]", "-sin(theta)."),
        ("H[1,0]", "Row 2 mixes roll and yaw: sin(phi)sin(theta)cos(psi) - "
                   "cos(phi)sin(psi)."),
        ("H[1,1]", "Row 2 mixes roll and yaw."),
        ("H[1,2]", "sin(phi)cos(theta)."),
        ("H[2,0]", "Row 3 mixes roll and yaw with the opposite pairing to row 2."),
        ("H[2,1]", "Row 3 mixes roll and yaw."),
        ("H[2,2]", "cos(phi)cos(theta)."),
    ],
    "rmq": [(f"H[{i},{j}]", "Check the sign convention: this matrix takes Earth "
                            "axes to body axes, so it is the transpose of the "
                            "form most references give.")
            for i in range(3) for j in range(3)],
    "atmos": [
        ("airDens, kg/m^3", "Exponential interpolation in geometric altitude, "
                            "using the density-ratio table."),
        ("airPres, N/m^2", "Exponential interpolation, pressure-ratio table."),
        ("temp, K", "Linear interpolation in geopotential altitude."),
        ("soundSpeed, m/s", "Linear interpolation in geopotential altitude. "
                            "Geopotential, not geometric -- that is the "
                            "R*h/(R + h) correction."),
    ],
    "alpha_model": [
        ("CD", "Parasite drag plus epsilon*CL^2 plus the control terms. It "
               "depends on CL, so compute CL first."),
        ("CL", "Table value at this alpha, plus the pitch-rate and control "
               "terms. The rate term carries a cBar/(2V) factor."),
        ("CY", "CYbeta*beta plus rate and control terms; rate terms carry "
               "b/(2V), not cBar/(2V)."),
        ("Cl", "Rolling moment. Note the sideslip term uses beta in radians."),
        ("Cm", "Table value, minus CL*SMsim for the centre-of-mass shift, plus "
               "the rate and control terms."),
        ("Cn", "Yawing moment; rate terms carry b/(2V)."),
        ("Thrust, N", "Throttle times static thrust, times the density ratio "
                      "to the 0.7 power, times the altitude lapse term."),
    ],
    "mach_model": [
        ("CD", "Parasite drag at this Mach plus epsilon*CL^2 plus control terms."),
        ("CL", "Unlike the alpha model, lift here is CLStat + CLAlpha*alpha: "
               "the angle of attack enters explicitly."),
        ("CY", "CYBeta*beta plus rate and control terms, rate terms in b/(2V)."),
        ("Cl", "Rolling moment."),
        ("Cm", "CmStat + CmAlpha*alpha - CL*SMsim, plus rate and control terms."),
        ("Cn", "Yawing moment."),
        ("Thrust, N", "Same thrust model as the alpha case."),
    ],
    "trim_cost": [
        ("J, the trim cost",
         "Sum of the squares of the axial, normal and pitch accelerations "
         "given the trial stabilator, throttle and pitch angle. Build the "
         "control and state vectors from OptParam, call the equations of "
         "motion, then take xdot[0], xdot[2] and xdot[7]."),
    ],
}


def _sim_state(actype: str = "BusinJetM", trimmed: bool = True):
    """A SimState at a trimmed condition, for exercising the EoM directly."""
    md = load_model(actype)
    if md.reference is not None:
        from .reference_aircraft import reference_state as local_state
        st = local_state(md)
        return st, st.x.copy(), st.u.copy()
    res = run(Config(ACtype=actype, SIMUL=0, TRIM=1 if trimmed else 0), verbose=False)
    md = load_model(actype)
    theta = res.OptParam[2] if trimmed else 0.0
    x = np.array(
        [res.V * np.cos(theta), 0.0, res.V * np.sin(theta),
         0.0, 0.0, -res.hm,
         0.0, 0.0, 0.0,
         0.0, theta, 0.0]
    )
    u = np.array(
        [0.0, 0.0, 0.0,
         res.OptParam[1] if trimmed else 0.3,
         0.0, 0.0,
         res.OptParam[0] if trimmed else 0.0]
    )
    st = _eom_mod.SimState(
        md=md, u=u, x=x, V=res.V,
        tuHis=np.array([0.0, 10.0]), deluHis=np.zeros((2, 7)),
        CONHIS=1, RUNNING=0,
    )
    return st, x, u


def reference_state(actype: str = "BusinJetM", trimmed: bool = True):
    """A trimmed ``(SimState, x, u)`` to try your own functions against.

    Handy when you want to poke at one function on its own::

        st, x, u = reference_state()
        print(my_eom(0.0, x, st))
    """
    return _sim_state(actype, trimmed)


def _eom_cases():
    """Flight conditions that switch on one group of terms at a time."""
    st, x0, _u = _sim_state()

    straight = x0.copy()

    rolling = x0.copy()
    rolling[6:9] = [0.20, 0.10, -0.05]  # p, q, r: turn on the rate coupling

    banked = x0.copy()
    banked[9:12] = [0.35, 0.12, 0.80]  # phi, theta, psi: turn on the kinematics

    sideslipping = x0.copy()
    sideslipping[1] = 8.0  # v: turn on the lateral aerodynamics

    everything = x0.copy()
    everything[1] = -6.0
    everything[6:9] = [-0.15, 0.08, 0.12]
    everything[9:12] = [-0.40, 0.20, 2.10]

    return st, [
        ("straight and level (forces, gravity, thrust only)", straight),
        ("rolling, pitching, yawing (rate coupling terms)", rolling),
        ("banked and climbing (rotation matrix and kinematics)", banked),
        ("sideslipping (lateral-directional aerodynamics)", sideslipping),
        ("all of the above at once", everything),
    ]


def _compare(student, reference, names, rtol, atol):
    """Element-by-element comparison, returning the names that disagree."""
    student = np.asarray(student, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if student.shape != reference.shape:
        return None, (
            f"returned {student.size} numbers, expected {reference.size}; "
            f"shape {student.shape}, expected {reference.shape}"
        )
    student, reference = student.ravel(), reference.ravel()
    bad = []
    detail = []
    for k, (s, r) in enumerate(zip(student, reference)):
        if np.isnan(s) and not np.isnan(r):
            bad.append(k)
            detail.append(f"{names[k][0]}: got NaN, expected {r:.6g}")
        elif not np.isclose(s, r, rtol=rtol, atol=atol):
            bad.append(k)
            detail.append(f"{names[k][0]}: got {s:.6g}, expected {r:.6g}")
    return bad, "\n".join(detail)


def check(rtol: float = 1e-8, atol: float = 1e-10, verbose: bool = True, **replacements):
    """Grade your function against the reference implementation.

    Pass exactly one replacement, e.g. ``check(eom=my_eom)``. Cases run from
    the simplest flight condition to the most general, so the first failure
    usually points straight at the group of terms that is wrong.

    Returns a :class:`Report`, which is truthy when everything passed.
    """
    if len(replacements) != 1:
        raise ValueError("check() takes exactly one replacement, e.g. check(eom=my_eom)")
    (name, fn), = replacements.items()
    if name not in _CHECKERS:
        raise ValueError(
            f"cannot check {name!r}; available: {', '.join(sorted(_CHECKERS))}"
        )

    names = _OUTPUT_INFO.get(name, [])
    report = Report(target=name)

    try:
        cases = _CHECKERS[name](fn, names, rtol, atol)
    except Exception as exc:  # noqa: BLE001 -- surface the student's error
        report.error = f"{type(exc).__name__}: {exc}"
        if verbose:
            print(report)
        return report

    report.outcomes = cases

    if verbose:
        print(report)
        if not report.passed:
            first = next((o for o in report.outcomes if not o.passed), None)
            if first and first.bad_outputs:
                print("\nWhere to look:")
                shown = set()
                for label in first.bad_outputs:
                    hint = dict((n, h) for n, h in names).get(label)
                    if hint and hint not in shown:
                        shown.add(hint)
                        print(f"  - {label}\n      {hint}")
    return report


def _check_pointwise(reference_fn, arg_builder):
    """Build a checker for a function compared on a list of argument tuples."""

    def checker(fn, names, rtol, atol):
        outcomes = []
        for case_name, args in arg_builder():
            expected = np.asarray(reference_fn(*args), dtype=float)
            got = fn(*args)
            bad, detail = _compare(got, expected, names, rtol, atol)
            if bad is None:
                outcomes.append(Outcome(case_name, False, [], detail))
                break
            labels = [names[k][0] for k in bad]
            outcomes.append(Outcome(case_name, not bad, labels, detail))
        return outcomes

    return checker


def _eom_checker(fn, names, rtol, atol):
    st, cases = _eom_cases()
    reference = _eom_mod.eom
    outcomes = []
    for case_name, x in cases:
        expected = reference(0.0, x, st)
        got = fn(0.0, x, st)
        bad, detail = _compare(got, expected, names, rtol, atol)
        if bad is None:
            outcomes.append(Outcome(case_name, False, [], detail))
            break
        outcomes.append(Outcome(case_name, not bad, [names[k][0] for k in bad], detail))
    return outcomes


def _eomq_checker(fn, names, rtol, atol):
    st, cases = _eom_cases()
    reference = _eom_mod.eomq
    outcomes = []
    for case_name, x in cases:
        H = _rotation_mod.dcm(x[9], x[10], x[11])
        q4 = 0.5 * np.sqrt(1 + H[0, 0] + H[1, 1] + H[2, 2])
        xq = np.concatenate(
            [x[0:9],
             [(H[1, 2] - H[2, 1]) / (4 * q4),
              (H[2, 0] - H[0, 2]) / (4 * q4),
              (H[0, 1] - H[1, 0]) / (4 * q4),
              q4]]
        )
        expected = reference(0.0, xq, st)
        got = fn(0.0, xq, st)
        bad, detail = _compare(got, expected, names, rtol, atol)
        if bad is None:
            outcomes.append(Outcome(case_name, False, [], detail))
            break
        outcomes.append(Outcome(case_name, not bad, [names[k][0] for k in bad], detail))
    return outcomes


def _aero_checker(which):
    actype = "BusinJetA" if which == "alpha_model" else "BusinJetM"

    def checker(fn, names, rtol, atol):
        st, x0, u0 = _sim_state(actype)
        reference = getattr(_aero_mod, which)
        outcomes = []
        cases = [
            ("trimmed, wings level", x0, u0, 0.05, 0.0),
            ("with sideslip", x0, u0, 0.05, 0.06),
            ("rolling and yawing", _with_rates(x0), u0, 0.08, -0.04),
            ("with control deflections", x0, _with_controls(u0), 0.03, 0.02),
        ]
        for case_name, x, u, alphar, betar in cases:
            V = float(np.sqrt(x[0] ** 2 + x[1] ** 2 + x[2] ** 2))
            expected = np.asarray(reference(x, u, alphar, betar, V, st.md), float)
            got = fn(x, u, alphar, betar, V, st.md)
            bad, detail = _compare(got, expected, names, rtol, atol)
            if bad is None:
                outcomes.append(Outcome(case_name, False, [], detail))
                break
            outcomes.append(
                Outcome(case_name, not bad, [names[k][0] for k in bad], detail)
            )
        return outcomes

    return checker


def _with_rates(x0):
    x = x0.copy()
    x[6:9] = [0.15, 0.09, -0.06]
    return x


def _with_controls(u0):
    u = u0.copy()
    u[0] += 3 * D2R  # elevator
    u[1] += 5 * D2R  # aileron
    u[2] += -2 * D2R  # rudder
    u[5] += 10 * D2R  # flap
    return u


def _trim_cost_checker(fn, names, rtol, atol):
    outcomes = []
    for case_name, param in [
        ("a poor guess", np.array([-0.10, 0.40, 0.010])),
        ("closer to trim", np.array([-0.05, 0.20, 0.070])),
        ("at the solution", np.array([-0.048562, 0.189208, 0.077368])),
    ]:
        st, _x, _u = _sim_state()
        st.TrimHist = []
        expected = _eom_mod.trim_cost(param, st)
        st2, _x2, _u2 = _sim_state()
        st2.TrimHist = []
        got = fn(param, st2)
        bad, detail = _compare([got], [expected], names, rtol, atol)
        if bad is None:
            outcomes.append(Outcome(case_name, False, [], detail))
            break
        outcomes.append(Outcome(case_name, not bad, [names[k][0] for k in bad], detail))
    return outcomes


_CHECKERS: dict[str, Callable] = {
    "eom": _eom_checker,
    "eomq": _eomq_checker,
    "alpha_model": _aero_checker("alpha_model"),
    "mach_model": _aero_checker("mach_model"),
    "trim_cost": _trim_cost_checker,
    "dcm": _check_pointwise(
        lambda *a: _rotation_mod.dcm(*a),
        lambda: [
            ("wings level, nose level, heading north", (0.0, 0.0, 0.0)),
            ("pitched up", (0.0, 0.30, 0.0)),
            ("banked", (0.45, 0.0, 0.0)),
            ("heading change only", (0.0, 0.0, 1.20)),
            ("all three angles", (0.45, -0.30, 2.10)),
        ],
    ),
    "rmq": _check_pointwise(
        lambda *a: _rotation_mod.rmq(*a),
        lambda: [
            ("identity quaternion", (0.0, 0.0, 0.0, 1.0)),
            ("roll only", (0.2225, 0.0, 0.0, 0.9749)),
            ("pitch only", (0.0, -0.1494, 0.0, 0.9888)),
            ("general attitude", (0.2073, -0.1585, 0.8138, 0.5195)),
        ],
    ),
    "atmos": _check_pointwise(
        lambda h: _atmos_mod.atmos(h),
        lambda: [
            ("sea level", (0.0,)),
            ("1000 m", (1000.0,)),
            ("3050 m, between table points", (3050.0,)),
            ("11000 m, the tropopause", (11000.0,)),
            ("20000 m", (20000.0,)),
        ],
    ),
}


_CHECKERS["table_atmos"] = _check_pointwise(
    _atmos_mod.table_atmos,
    lambda: [(f"table atmosphere at {h:g} m", (h,)) for h in (0,1000,3050,11000,20000)],
)
_OUTPUT_INFO["table_atmos"] = _OUTPUT_INFO["atmos"]
_CHECKERS["wind_field"] = _check_pointwise(
    _rotation_mod.wind_field,
    lambda: [("wind at altitude and attitude", (h,phi,theta,psi))
             for h,phi,theta,psi in ((0,0,0,0),(3050,.3,-.2,.8),(8000,0,0,1.2))],
)
_OUTPUT_INFO["wind_field"] = [(f"windb[{i}]", "Rotate the interpolated Earth-axis wind into body axes.") for i in range(3)]


# ---------------------------------------------------------------------------
# Flying your own code
# ---------------------------------------------------------------------------
def fly(
    cfg: Config | None = None,
    plots: bool = True,
    verbose: bool = False,
    report: bool = True,
    strict_tables: bool = True,
    **replacements: Callable,
) -> Result:
    """Run the full simulation with your functions in place of the reference.

    ``fly(eom=my_eom)`` trims, linearises and integrates using ``my_eom``
    throughout, then prints the summary and draws the figures.

    ``verbose`` prints the full MATLAB transcript instead of the summary;
    ``report=False`` prints neither.  ``strict_tables`` turns a lookup that
    runs off the end of an aerodynamic table into a clear error rather than a
    silent NaN; leave it on unless you are deliberately reproducing the MATLAB
    behaviour.
    """
    cfg = cfg or Config()
    saved_strict = _aero_mod.STRICT_TABLES
    _aero_mod.STRICT_TABLES = strict_tables
    try:
        with using(**replacements):
            res = run(cfg, verbose=verbose)
    finally:
        _aero_mod.STRICT_TABLES = saved_strict

    if report and not verbose:
        summary(res)
    if plots:
        from .plots import make_plots

        make_plots(res)
    return res


# ---------------------------------------------------------------------------
# Reading a result
# ---------------------------------------------------------------------------
def summary(res: Result, show: bool = True) -> str:
    """A compact readout: flight condition, trim, and the named modes.

    The full MATLAB transcript is faithful but long. This is the part you
    actually want to look at after a run.
    """
    lines = []
    cfg = res.config
    lines.append(
        f"{cfg.ACtype}  |  {res.hm:g} m ({res.hft:.0f} ft)  |  "
        f"Mach {res.Mach:.3f}  |  TAS {res.TASms:.1f} m/s  |  "
        f"qbar {res.qBar:.0f} N/m^2"
    )

    if res.OptParam is not None:
        lines.append(
            f"TRIM    alpha {res.TrimAlphaDeg:6.2f} deg   "
            f"{res.md.trim_label} {res.TrimStabDeg:6.2f} deg   "
            f"throttle {res.TrimThrusPer:5.1f} %   "
            f"cost {res.J:.1e}"
        )
        # The trim solver reports the throttle level flight *requires*; it does
        # not know the engine has a limit. Above 100% the condition cannot be
        # held, and the simulation then flies on thrust the aircraft has not
        # got -- which usually shows up as an unexplained climb.
        if res.TrimThrusPer > 100.0:
            lines.append(
                f"        WARNING: level flight here needs "
                f"{res.TrimThrusPer:.1f}% throttle, more than the engine has. "
                f"This condition\n"
                f"        cannot be sustained; trim lower, slower, or pick an "
                f"aircraft with more thrust."
            )
        if res.TrimAlphaDeg > 12.0:
            lines.append(
                f"        WARNING: trimmed at {res.TrimAlphaDeg:.1f} deg angle "
                "of attack, near or beyond stall for most\n        aircraft. "
                "The Mach-dependent models are linear in alpha and have no "
                "stall, so\n        they will not tell you when you have "
                "exceeded it."
            )
    else:
        lines.append("TRIM    not computed (TRIM = 0)")

    if res.Fmodel is not None:
        lines.append("MODES")
        for m in classify_modes(res.Fmodel):
            if m.name.startswith("Neutral"):
                continue
            lines.append(f"  {m.name:<16s} {m.describe()}")
    else:
        lines.append("MODES   not computed (set LINEAR = 1)")

    if res.t is not None:
        lines.append(
            f"FLIGHT  {res.t[0]:g} to {res.t[-1]:.2f} s in {res.kHis} points   "
            f"alpha {res.AlphaDegHis.min():.2f} to {res.AlphaDegHis.max():.2f} deg   "
            f"Mach {res.MachHis.min():.3f} to {res.MachHis.max():.3f}"
        )
        lines.append(
            f"        altitude {-res.x[0, 5]:.0f} to {-res.x[-1, 5]:.0f} m   "
            f"load factor {(-res.nz).min():+.2f} to {(-res.nz).max():+.2f} g"
        )
        if res.t[-1] < cfg.tf - 1e-6:
            lines.append(
                f"        NOTE: stopped early at t = {res.t[-1]:.2f} s "
                f"-- the aircraft reached the ground."
            )

    text = "\n".join(lines)
    if show:
        print(text)
    return text
