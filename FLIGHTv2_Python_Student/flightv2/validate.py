"""Sanity-checking a new aircraft model.

Building a :class:`~flightv2.models.ModelData` for a new aircraft means getting
about forty numbers right, and a wrong sign on any one of them produces an
aeroplane that will not trim, or trims and then diverges, with nothing to say
why.  :func:`validate_model` checks the things that are checkable before you
try to fly:

* **Structure** -- every table the right length, the independent variable
  increasing, no NaN.
* **Mass and inertia** -- positive, and a physically realisable inertia tensor.
  ``Ixx*Izz > Ixz**2`` in particular, since the roll and yaw equations divide
  by it.
* **Signs** -- the dozen sign conventions that make an aircraft stable. These
  are where nearly all the mistakes are.
* **Behaviour** -- does it trim, and are the resulting modes the right shape?

Use it as::

    from flightv2.validate import validate_model
    validate_model(my_model)

It reports errors (physically impossible, fix before flying), warnings
(suspicious, worth a second look) and notes (context). It is deliberately
opinionated about signs; if your aircraft really is, say, statically unstable,
read the warning and move on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .models import ModelData

__all__ = ["Finding", "ValidationReport", "validate_model", "SIGN_CONVENTIONS"]


@dataclass
class Finding:
    """One thing the validator noticed."""

    level: str  # 'error', 'warning' or 'note'
    check: str
    message: str


@dataclass
class ValidationReport:
    """Everything :func:`validate_model` found."""

    aircraft: str
    findings: list[Finding] = field(default_factory=list)

    def add(self, level: str, check: str, message: str) -> None:
        self.findings.append(Finding(level, check, message))

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.level == "warning"]

    @property
    def ok(self) -> bool:
        """True when nothing is outright wrong. Warnings do not fail."""
        return not self.errors

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        mark = {"error": "ERROR  ", "warning": "warning", "note": "note   "}
        lines = [
            f"{self.aircraft}: "
            + ("OK" if self.ok else f"{len(self.errors)} error(s)")
            + (f", {len(self.warnings)} warning(s)" if self.warnings else "")
        ]
        for f in self.findings:
            lines.append(f"  {mark[f.level]}  {f.check}: {f.message}")
        return "\n".join(lines)


#: The sign every derivative should have at the reference condition, with the
#: physical reason. ``None`` where the model's own convention decides it.
#:
#: These are the conventions of this simulation, which is not universal: the
#: elevator is positive trailing-edge-down, so a positive deflection makes lift
#: and a nose-down moment. Check yours against these before transcribing
#: derivatives out of a report.
SIGN_CONVENTIONS = {
    "CLAlphaTable": (+1, "angle of attack must make lift"),
    "CmAlphaTable": (-1, "static stability: nose-up alpha must give nose-down moment"),
    "CmqHatTable": (-1, "pitch damping"),
    "CLdETable": (+1, "elevator trailing-edge-down makes lift"),
    "CmdETable": (-1, "elevator trailing-edge-down gives a nose-down moment"),
    "CmdSTable": (-1, "stabilator acts like the elevator, only more so"),
    "CYBetaTable": (-1, "sideslip must give a restoring side force"),
    "CnBetaTable": (+1, "weathercock stability: sideslip must yaw the nose into the wind"),
    "ClBetaTable": (-1, "dihedral effect: sideslip must roll away from the low wing"),
    "ClpHatTable": (-1, "roll damping"),
    "CnrHatTable": (-1, "yaw damping"),
    "CldATable": (+1, "aileron must roll the aircraft"),
    "CndRTable": (-1, "rudder trailing-edge-left must yaw left"),
}

#: Tables that are legitimately zero in the shipped models, so an all-zero
#: table here is not worth remarking on.
_OFTEN_ZERO = {
    "CDAlphaTable",
    "CDdETable",
    "CDdSTable",
    "CDqHatTable",
    "CDdFTable",
    "CYpHatTable",
    "CYrHatTable",
    "CYdATable",
    "CYdRTable",
    "CYdASTable",
    "CldASTable",
    "CndASTable",
    "CndATable",
    "CLTable",
    "CmTable",
}


def _reference_index(md: ModelData) -> int:
    """Index of the reference condition: alpha = 0 deg, or the lowest Mach."""
    return int(np.argmin(np.abs(md.indep)))


def _check_structure(md: ModelData, rep: ValidationReport) -> list[str]:
    """Table lengths, monotonicity, finiteness. Returns the table names found."""
    tables = sorted(n for n in dir(md) if n.endswith("Table"))
    independent = np.asarray(md.indep)
    n = independent.size
    if independent.ndim != 1 or not np.isfinite(independent).all():
        rep.add("error", "tables", "independent variable must be a finite one-dimensional array")
        return tables
    if md.MODEL not in ("Mach", "Alph", "Derivative"):
        rep.add("error", "MODEL", "must be Mach, Alph or Derivative")
    if md.moment_reference not in ("cg", "legacy_shift"):
        rep.add("error", "moment_reference", "must be cg or legacy_shift")
    if md.alpha_drag not in ("parasite", "total_baseline"):
        rep.add("error", "alpha_drag", "must be parasite or total_baseline")

    if n < 2:
        rep.add("error", "tables", "the independent-variable table needs at least 2 points")
    if not np.all(np.diff(md.indep) > 0):
        rep.add(
            "error",
            "tables",
            "the independent variable must increase monotonically, or interpolation "
            "will silently return nonsense",
        )

    for name in tables:
        arr = np.asarray(getattr(md, name))
        if arr.ndim != 1 or arr.size != n:
            rep.add(
                "error",
                name,
                f"has shape {arr.shape}, {arr.size} entries; expected ({n},)",
            )
        elif not np.all(np.isfinite(arr)):
            rep.add("error", name, "contains NaN or infinity")
        elif np.allclose(arr, 0) and name not in _OFTEN_ZERO:
            rep.add(
                "warning",
                name,
                "is identically zero -- intended, or not filled in yet?",
            )
    return tables


def _check_mass_and_geometry(md: ModelData, rep: ValidationReport) -> None:
    scalars = ("mSim","S","b","cBar","Ixx","Iyy","Izz","Ixz","StaticThrust","epsilon","SMsim")
    invalid = False
    for name in scalars:
        value = np.asarray(getattr(md,name))
        if value.ndim != 0 or not np.isfinite(value).all():
            rep.add("error", name, "must be a finite scalar")
            invalid = True
    if invalid:
        return
    for name in ("mSim", "S", "b", "cBar", "Ixx", "Iyy", "Izz"):
        if getattr(md, name) <= 0:
            rep.add("error", name, f"must be positive, got {getattr(md, name):g}")

    if any(getattr(md,name)<=0 for name in ("mSim","S","b","cBar","Ixx","Iyy","Izz")):
        return
    if md.Ixx * md.Izz <= md.Ixz**2:
        rep.add(
            "error",
            "inertia",
            f"Ixx*Izz = {md.Ixx * md.Izz:.4g} must exceed Ixz^2 = {md.Ixz**2:.4g}; "
            "the roll and yaw equations divide by the difference",
        )
    else:
        # Principal moments must be positive and obey the triangle inequality
        tensor = np.array(
            [[md.Ixx, 0.0, -md.Ixz], [0.0, md.Iyy, 0.0], [-md.Ixz, 0.0, md.Izz]]
        )
        principal = np.sort(np.linalg.eigvalsh(tensor))
        if principal[0] <= 0:
            rep.add("error", "inertia", "the inertia tensor is not positive definite")
        elif principal[0] + principal[1] < principal[2] * (1 - 1e-9):
            rep.add(
                "warning",
                "inertia",
                f"principal moments {principal.round(1)} break the triangle "
                "inequality, so no rigid body has them; check the mass build-up",
            )

    if md.S > 0 and md.b > 0:
        ar = md.b**2 / md.S
        rep.add("note", "geometry", f"aspect ratio b^2/S = {ar:.2f}")
        if not 1.0 <= ar <= 20.0:
            rep.add("warning", "geometry", f"aspect ratio {ar:.2f} is unusual")
        # For a straight-tapered wing cBar is near S/b; a factor of two off
        # usually means a units slip.
        mean_chord = md.S / md.b
        if not 0.5 <= md.cBar / mean_chord <= 2.0:
            rep.add(
                "warning",
                "cBar",
                f"mean aerodynamic chord {md.cBar:.3f} m is far from S/b = "
                f"{mean_chord:.3f} m; check units",
            )

    if md.StaticThrust <= 0:
        rep.add("error", "StaticThrust", "must be positive")
    else:
        twr = md.StaticThrust / (md.mSim * 9.80665)
        proxy = md.geometry.get('imported_aero') if md.MODEL == 'Imported' else None
        if proxy is not None and proxy.data.get('propulsion_model', {}).get('kind') == 'shaft_power_proxy':
            speed = proxy.data['propulsion_model']['reference_speed_m_s']
            rep.add("note", "thrust", f"reference thrust-to-weight at sea level and {speed:g} m/s = {twr:.3f}; power proxy, not static thrust")
        else:
            rep.add("note", "thrust", f"thrust-to-weight at sea level = {twr:.3f}")
        if twr < 0.05:
            rep.add("warning", "StaticThrust", f"thrust-to-weight {twr:.3f} is very low")

    if md.MODEL not in ("Derivative", "Imported") and md.epsilon <= 0:
        rep.add("error", "epsilon", "the induced-drag factor must be positive")
    if md.MODEL not in ("Derivative", "Imported") and md.SMsim <= 0:
        rep.add(
            "warning",
            "SMsim",
            f"static margin {md.SMsim:.4f} is not positive; the aircraft is "
            "statically unstable in pitch, which is intentional only for a "
            "relaxed-stability design",
        )


def _check_signs(md: ModelData, tables: list[str], rep: ValidationReport) -> None:
    i0 = _reference_index(md)
    where = f"{md.indep[i0]:g}" + (" deg" if md.MODEL == "Alph" else " Mach")

    for name, (want, reason) in SIGN_CONVENTIONS.items():
        if name not in tables:
            continue
        arr = np.asarray(getattr(md, name))
        if arr.size != md.indep.size or not np.all(np.isfinite(arr)):
            continue  # already reported
        value = float(arr[i0])
        if value == 0.0:
            continue  # covered by the all-zero check
        if np.sign(value) != want:
            rep.add(
                "warning",
                name,
                f"is {value:+.4g} at {where}, expected {'positive' if want > 0 else 'negative'} "
                f"-- {reason}",
            )


def _check_behaviour(md: ModelData, conditions, rep: ValidationReport) -> None:
    """Try to trim, and look at the modes that come out."""
    from .flight import Config, run
    from .natfreq import classify_modes

    # Always evaluate the instance supplied by the caller, including modified
    # copies that retain a registered name.
    try:
        for altitude, vunit, velocity in conditions:
            label = f"{altitude:g} m, {velocity:g} {vunit}"
            try:
                res = run(
                    Config(
                        ACtype=md.ACtype,
                        ALTITUDE=altitude,
                        Vunit=vunit,
                        VELOCITY=velocity,
                        LINEAR=1,
                        SIMUL=0,
                    ),
                    verbose=False,
                    model=md,
                )
            except Exception as exc:  # noqa: BLE001
                rep.add("error", "trim", f"{label}: {type(exc).__name__}: {exc}")
                continue

            if res.J is None or not np.isfinite(res.J) or res.J > 1e-6:
                rep.add(
                    "error",
                    "trim",
                    f"{label}: did not converge, cost {res.J} (want < 1e-6)",
                )
                continue

            rep.add(
                "note",
                "trim",
                f"{label}: alpha {res.TrimAlphaDeg:.2f} deg, "
                f"{md.trim_label} {res.TrimStabDeg:.2f} deg, "
                f"throttle {res.TrimThrusPer:.1f}%",
            )
            if res.TrimThrusPer > 100:
                rep.add(
                    "warning",
                    "trim",
                    f"{label}: needs {res.TrimThrusPer:.0f}% throttle -- beyond the "
                    "installed thrust, so this condition is not sustainable",
                )
            if not 0.0 <= res.TrimAlphaDeg <= 20.0:
                rep.add(
                    "warning",
                    "trim",
                    f"{label}: trims at {res.TrimAlphaDeg:.1f} deg angle of attack",
                )

            modes = {m.name: m for m in classify_modes(res.Fmodel)}
            for name in ("Short period", "Dutch roll", "Phugoid", "Roll subsidence"):
                mode = modes.get(name)
                if mode is None:
                    rep.add("warning", "modes", f"{label}: no {name} identified")
                    continue
                if mode.wn is not None:
                    rep.add(
                        "note",
                        "modes",
                        f"{label}: {name} wn {mode.wn:.3f} rad/s, zeta {mode.zeta:+.3f}",
                    )
                    if mode.zeta < 0:
                        rep.add(
                            "warning",
                            "modes",
                            f"{label}: {name} is divergent (zeta {mode.zeta:+.3f})",
                        )
                else:
                    rep.add("note", "modes", f"{label}: {name} tau {mode.tau:.2f} s")
    finally:
        pass  # no global registry is changed during validation


def validate_model(
    md: ModelData,
    conditions=None,
    check_behaviour: bool = True,
    verbose: bool = True,
) -> ValidationReport:
    """Check a new aircraft model for the mistakes that are checkable.

    ``conditions`` is a list of ``(altitude_m, velocity_unit, velocity)`` to try
    trimming at; it defaults to two points near the middle of the tabulated
    range.  Set ``check_behaviour=False`` to do the static checks only, which
    is much faster and does not need the model to be trimmable yet.
    """
    rep = ValidationReport(aircraft=f"{md.ACtype} ({md.MODEL})")

    if md.MODEL == "Imported":
        _check_mass_and_geometry(md, rep)
        if "imported_aero" not in md.geometry:
            rep.add("error","data","missing imported aerodynamic evaluator")
        rep.add("note","scope","multidimensional imported tables; inspect JSON configuration and limits")
        rep.add("note","behaviour","trim/modes are not checked here; use run() or the aircraft comparison benchmark; scalar derivative sign checks do not apply")
        if verbose:
            print(rep)
        return rep

    if md.MODEL == "Derivative":
        from .reference_aircraft import reference_state, analytic_matrices, DYN
        from .equations_of_motion import eom
        _check_mass_and_geometry(md, rep)
        r = md.reference
        if r is None or any(a.shape != shape or not np.isfinite(a).all()
                            for a,shape in ((r.J,(6,6)),(r.B,(6,7)),(r.E,(6,6)))):
            rep.add("error","descriptor","missing or invalid local derivative arrays")
        elif np.linalg.cond(r.E) > 1e8:
            rep.add("error","descriptor","singular or ill-conditioned acceleration matrix")
        elif check_behaviour and rep.ok:
            st = reference_state(md)
            if np.max(abs(eom(0,st.x,st)[DYN])) > 1e-8:
                rep.add("error","trim","reference loads do not balance gravity")
            A,_ = analytic_matrices(md)
            numeric = np.column_stack([(eom(0,st.x+np.eye(12)[j]*1e-5,st)
                                        -eom(0,st.x-np.eye(12)[j]*1e-5,st))/2e-5
                                       for j in range(12)])
            if np.max(abs(A-numeric)) > 1e-6:
                rep.add("error","linearization","descriptor assembly disagrees with plant")
            if np.max(np.linalg.eigvals(A).real) > 1e-5:
                rep.add("warning","modes","open-loop divergent mode at this reference condition")
        rep.add("note","scope","fixed-condition local loads; throttle gain is a teaching calibration")
        if verbose:
            print(rep)
        return rep

    tables = _check_structure(md, rep)
    _check_mass_and_geometry(md, rep)
    if rep.ok:
        _check_signs(md, tables, rep)

    if check_behaviour and rep.ok:
        if conditions is None:
            if md.MODEL == "Mach":
                lo, hi = md.indep[0], md.indep[-1]
                conditions = [
                    (3050.0, "Mach", round(lo + 0.35 * (hi - lo), 2)),
                    (6000.0, "Mach", round(lo + 0.55 * (hi - lo), 2)),
                ]
            else:
                conditions = [(3050.0, "TASm", 100.0), (6000.0, "TASm", 130.0)]
        _check_behaviour(md, conditions, rep)
    elif check_behaviour:
        rep.add("note", "trim", "skipped: fix the errors above first")

    if verbose:
        print(rep)
    return rep
