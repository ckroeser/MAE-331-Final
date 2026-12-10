# FLIGHTv2 in Python

A Python port of **FLIGHTv2.m**, the nonlinear six-degree-of-freedom aircraft
simulation from the supplement to Robert F. Stengel's *Flight Dynamics*, Second
Edition (Princeton University Press). The MATLAB original is Copyright 2023 by
Robert F. Stengel, all rights reserved, and is published at
<https://stengel.mycpanel.princeton.edu/FDcodeB.html>. This port follows its
structure and naming. Audit corrections and the MB-339 additions are documented below; the corrected trainer is no longer numerically identical to the original.

The three primary features are intact:

- **Trim** for steady, level flight — minimising a quadratic cost in axial,
  normal and pitch acceleration over stabilator, throttle and pitch angle with
  the downhill simplex algorithm.
- **Linearisation** to the twelfth-order LTI model `dx/dt = F x + G u` from a
  numerical Jacobian at the equilibrium condition, with a modal summary.
- **Simulation** of the nonlinear equations of motion, with the rotation matrix
  formed from either Euler angles or the quaternion.

Five aircraft are available. Four come from Stengel — a business jet and an
advanced jet trainer, each with an angle-of-attack-dependent (`…A`) and a
Mach-dependent (`…M`) model, the trainer supersonic to Mach 1.5. The fifth is
an **Aermacchi MB-339**, built here from published specifications to show that
the framework takes a real aeroplane.

## Install and run

Requires `numpy`, `scipy` and `matplotlib`. The notebooks use Python 3.12+ syntax; validation used the existing `newenv` Python 3.13 environment. Nothing to build.

```bash
python -m flightv2
```

The default introductory flight is the MB-339 at 3050 m and Mach 0.3, with a
1-degree trailing-edge-up elevator step. The generic trainer remains selectable,
but its corrected mass model at the inherited c.g. setting is unstable. Trim
convergence is not a claim of stable or sustainable flight.

Some other runs:

```bash
python -m flightv2 --linear --actype BusinJetA --alt 6000 --vel 0.5
```

```bash
python -m flightv2 --actype JetTrainM --alt 9000 --vel 1.2 --linear --no-simul --no-plots
```

```bash
python -m flightv2 --rm Quate --tf 60 --dda 2 --no-plots
```

To run the jet-trainer model build on its own and see how the tables are
derived:

```bash
python -m flightv2 --build-jt
```

`python -m flightv2 --help` lists every flag.

## Enter your own aircraft

Start with a guided questionnaire; `?` explains an input and `q` saves partial
work. Rerunning the same command resumes the JSON draft:

```bash
python -m flightv2 --new-aircraft my_aircraft.json
python -m flightv2 --aircraft-file my_aircraft.json --alt 1500 --vel-unit TASm --vel 55 --linear
```

[`notebooks/05_build_your_aircraft.ipynb`](notebooks/05_build_your_aircraft.ipynb)
is the equivalent worksheet: geometry/loading, c.g. inertia, propulsion,
longitudinal/lateral derivatives and controls, sources/assumptions, validation,
then trim and flight. Students can enter published derivatives or evaluate the
optional wing/tail geometry estimates. Required physical data have no invented
defaults; optional zeros are labeled as assumptions.

```python
from flightv2 import AircraftDraft, Config, run, load_aircraft

draft = AircraftDraft("MyAircraft")
print(draft.describe())       # units/help are in aircraft_input.FIELDS
# Fill sections with draft.update(...), or follow notebook 05.
draft.save("my_aircraft.json")   # incomplete drafts can be saved too
# Once complete:
# model = load_aircraft("my_aircraft.json")
# result = run(Config(Vunit="TASm", VELOCITY=55), model=model)
```

The input model uses SI, per-radian angle/control derivatives and nondimensional
rate derivatives. Coefficients are constant below the student's declared Mach
limit. This is an introductory subsonic model with the existing jet-thrust
lapse, not an inferred transonic or propeller database. JSON retains each input's
source and estimation assumptions. Neither flight nor validation requires a
registry edit.

## November 2026 audit repairs

The original findings remain in `AUDIT_2026-11-11.txt`. Numerical fixes resolve
input knots during integration, bound fixed outputs by terminal events, repair
both quaternion failures, preserve requested airspeed in horizontal wind,
honor untrimmed climb rate, and expose unsupported banked/vertical-wind trim.
The default MB-339 replaces the now-unstable generic trainer for introductory
runs. Longitudinal trim overrides sideslip; lateral maneuvers belong in
`delx`/`delu` after trim.

Behavioral validation evaluates the supplied instance. Mode fitting preserves
negative damping and reports the observable damped period. Student grading
checks dimensions and has a separate original-table atmosphere reference for
exercise 2; the aircraft still flies in the exact atmosphere.

The MB-339 Lock model distinguishes critical and drag-divergence Mach. Its
constant parasite drag and onset now fit both published maximum speed and the
user's CFD intercept; the CFD point is a calibration input, not a retained
independent check. Static-margin handling is model metadata, not an aircraft-name
special case. See `tests/test_audit_repairs.py` for independent reproductions.

## Use as a library

```python
from flightv2 import Config, run, make_plots

cfg = Config(ACtype="BusinJetM", ALTITUDE=3050, VELOCITY=0.3, LINEAR=1)
res = run(cfg, verbose=False)

print(res.TrimAlphaDeg, res.TrimThrusPer)   # trim solution
print(res.Fmodel.shape, res.Gmodel.shape)   # (12, 12) (12, 7)
for m in res.modes:                         # natural frequencies, damping
    print(m)

make_plots(res, save_dir="figures")
```

Where the MATLAB script asks you to edit the user-input chapters and re-run,
`Config` holds those inputs as fields with the same names (`ACtype`, `ALTITUDE`,
`VELOCITY`, `TRIM`, `LINEAR`, `SIMUL`, `RM`, `delu`, `delx`, `deluHis`,
`tuHis`, …), and `run` returns a `Result` instead of leaving variables in a
workspace. Every quantity the original plots or saves is a field on `Result`.

## For teaching

The simulation is a lot of scaffolding wrapped around a small core of physics.
`flightv2.teaching` lets a student replace any one piece of that core with their
own function, check it, and then fly it — so the formulas become the assignment
and everything else stays out of the way.

```python
from flightv2.teaching import check, fly

def eom(t, x, st):
    ...                     # the twelve equations of motion, written by hand

check(eom=eom)              # graded, with hints
fly(eom=eom)                # trim, linearise and integrate your own equations
```

`check` runs the student's function at flight conditions chosen to switch on one
group of terms at a time, so the report localises the error:

```
eom: FAIL
  ok   straight and level (forces, gravity, thrust only)
  FAIL rolling, pitching, yawing (rate coupling terms)
       xdot[6]  dp/dt, roll acceleration, rad/s^2: got 0.234636, expected -0.234636

Where to look:
  - xdot[6]  dp/dt, roll acceleration, rad/s^2
      The roll and yaw equations are coupled through the product of inertia
      Ixz; both are divided by (Ixx*Izz - Ixz^2). Check the sign of the
      Ixz*(Iyy - Ixx - Izz) term.
```

Replaceable: `dcm`, `rmq`, `wind_field`, `atmos`, `alpha_model`, `mach_model`,
`eom`, `eomq`, `trim_cost`. Replacements are installed by rebinding the name
inside the modules that use it and undone afterwards, so the library itself
carries no teaching hooks — what you read in `equations_of_motion.py` is the
physics and nothing else.

Ready-made problem sets are in [`exercises/`](exercises/README.md): the
rotation matrix, the standard atmosphere, the aerodynamic build-up, the
equations of motion, and the trim cost. Each is a runnable file with the
formulas removed.

### Notebooks

Four notebooks in [`notebooks/`](notebooks/README.md) run the classic
experiments. The exercises build the simulation; the notebooks use it.

| | Notebook | What it does |
| --- | --- | --- |
| 1 | Getting started | Trim, fly, read the result; the state vector; the five aircraft |
| 2 | Longitudinal modes | Excite and *measure* the short period and phugoid, and check them against the eigenvalues |
| 3 | Lateral-directional modes | Dutch roll, roll subsidence, and a spiral divergence you can watch happen |
| 4 | Flight envelope | Trim and stability across speed and altitude, out to Mach 1.4 |

The point of 2 and 3 is that the linear model and the nonlinear simulation are
two views of the same aircraft: the eigenvalues say the short period is
3.76 rad/s at ζ = 0.31, and measuring the disturbed nonlinear response the way
you would from flight-test data gives 3.79 at 0.32. `flightv2.analysis` has the
estimators — log decrement over successive peaks, and a least-squares fit of a
damped sinusoid.

They also show where the hand methods stop working: roll subsidence is over in
about a second and never appears alone, so reading it off a roll-rate trace is
unreliable in a way notebook 3 demonstrates rather than hides.

Two other things aimed at the same audience:

**`summary(res)`** — the MATLAB transcript is faithful but runs to a couple of
hundred lines. This is the part worth reading, with the modes *identified*
rather than listed as eigenvalues:

```
# Example: obtain a current report rather than copying old numerical outputs.
summary(run(Config(ACtype="MB339", LINEAR=1, SIMUL=0), verbose=False))
```

`classify_modes(F)` names modes using longitudinal/lateral state participation.
An independent analytic regression checks nearly coincident frequencies; an
unstable real pitch mode is not assigned a fabricated oscillation frequency.

**`STRICT_TABLES`** — flying off the end of an aerodynamic table gives NaN in
MATLAB, which then propagates until something unrelated falls over with
`atmos: geometric altitude nan m`. With the guard on you get the actual cause:

```
TableRangeError: Mach number = 0.95 is outside the range tabulated for
BusinJetM, [0, 0.9]. The aerodynamic model has no data there, so every
coefficient would come back as NaN. ...
```

It is off by default for fidelity; `fly()` turns it on.

### The two pitch controls

The control vector carries both an elevator (`u[0]`, `Config.dE`) and a
stabilator (`u[6]`, `Config.dS`). They have different jobs:

- the **stabilator trims** — it is one of the three unknowns the trim search
  solves for, so `dS` is overwritten whenever `TRIM = 1`;
- the **elevator manoeuvres** — trim leaves it alone, which is why the default
  test input `delu[0]` goes there.

That mirrors an aircraft with a trimmable horizontal stabiliser. Aerodynamically
the two are the same kind of surface here: each has its own `CLdE`/`CmdE` and
`CLdS`/`CmdS` tables, but in every shipped model the stabilator tables are a
fixed multiple of the elevator's, so the two are interchangeable up to that gain
(verified by test to 0.1%):

| aircraft | CmdS / CmdE | why |
| --- | --- | --- |
| `BusinJetA`, `BusinJetM` | 2.5 | as tabulated in `BusinJetA.m` / `BusinJetM.m` |
| `JetTrainA`, `JetTrainM` | 1.0 | all-moving tail — `ModelBuildJT.m` notes elevator and stabilator *are* the same surface, and `dE` is a deflection from the trimmed `dS` |
| `MB339` | 1.0 | fixed tailplane with a conventional elevator — there is no stabilator, so the trim channel carries elevator effectiveness and its solution reads as the trimmed elevator angle |

What is *not* modelled is anything that would make an all-moving tail behave
differently in kind — hinge moments, separate stall behaviour, or effectiveness
that varies with angle of attack differently from the elevator's. Deflection
limits are tabulated in `ModelBuildJT.m` but, as its own comment says, "not
enabled": nothing clips a commanded deflection.

## MB-339 reference-c.g. pitching moment

The MB-339 pitching-moment tables already include the restoring moment about
its reference center of gravity. For this model, `mach_model` therefore omits
the legacy run-time `-CL * SMsim` term. Keeping it would count the static-margin
contribution twice and change the rate and control derivatives as well.
`SMsim=0.12` remains model metadata. The effective coefficient ratio
`-Cm_alpha/CL_alpha` can vary slightly with Mach because the lift and moment
tables have different Mach scalings.

The convention is explicit metadata: `moment_reference="cg"` for the MB-339,
corrected trainer and guided input models; `"legacy_shift"` for the source
business jets. Renaming a model cannot change its physics. Changing the MB-339 requires re-trimming and regenerating its linear
models and response examples; old numerical outputs are not interchangeable.

## File map

| MATLAB | Python |
| --- | --- |
| `FLIGHTv2.m` | `flightv2/flight.py` — `Config`, `run`, `Result` |
| `EoMv2.m`, `EoMQv2.m` | `flightv2/equations_of_motion.py` — `eom`, `eomq` |
| `TrimCostv2.m` | `flightv2/equations_of_motion.py` — `trim_cost` |
| `LinModelv2.m` | `flightv2/equations_of_motion.py` — `lin_model` |
| `event.m` | `flightv2/equations_of_motion.py` — `event` |
| `AlphaModel.m`, `MachModel.m` | `flightv2/aero.py` |
| `BusinJetA.m`, `BusinJetM.m` | `flightv2/models.py` |
| `ModelBuildJT.m`, `MachSimFcnJT.m` | `flightv2/modelbuild_jt.py` |
| `Atmos.m` | `flightv2/atmosphere.py` |
| `DCM.m`, `RMQ.m`, `WindField.m` | `flightv2/rotation.py` |
| `NatFreq.m` | `flightv2/natfreq.py` |
| Chapter 7 plotting | `flightv2/plots.py` |
| *(no MATLAB counterpart)* | `flightv2/teaching.py`, `flightv2/analysis.py`, `flightv2/validate.py`, `exercises/`, `notebooks/`, `templates/` |
| `interp1`, `esort`, `numjac`, `num2str`, `CubicFit.m` | `flightv2/matlab.py` |

The MATLAB `global` block becomes `SimState`, passed explicitly. `SimState.u`
and `SimState.x` are still mutated by `trim_cost` and `lin_model`, exactly as
the globals are, because the trim and linearisation code reads them back.

`AlphaModelData.mat` / `MachModelData.mat` have no equivalent: `load_model`
returns a `ModelData` directly, so there is no build step and no file on disk to
go stale.

## Numerical equivalents

| MATLAB | Here |
| --- | --- |
| `ode45`, `RelTol`/`AbsTol` 1e-10 | `solve_ivp(method="RK45")`, same tolerances |
| `ode45` default `Refine = 4` | `Config.refine = 4` — four output points per step |
| `odeset('Events', @event)` | `event.terminal = True`, `event.direction = 1` |
| `fminsearch`, `TolX` 1e-6, `TolFun` 1e-10 | `minimize(method="Nelder-Mead")`, `xatol`/`fatol`, `maxiter`/`maxfev` 600 |
| `numjac` | `matlab.numjac` (see below) |
| `interp1` (linear, NaN outside) | `matlab.interp1` — **not** `numpy.interp` |
| `interp1(..., 'pchip')` | `PchipInterpolator` |
| `esort` | `matlab.esort` |
| `save('FmodelFile', ...)` | `scipy.io.savemat`, only when `Config.save_files` |

Two of these deserve a note.

**`interp1` returns NaN outside the tabulated range.** `numpy.interp` clamps to
the end points instead, which would silently extrapolate an aerodynamic model
past the last Mach or alpha it was tabulated for. The NaN is preserved
deliberately: running off the end of a table is a modelling error, and MATLAB
makes it loud.

**`numjac`.** `Config.jacobian_method="forward"` (the default) reproduces
MATLAB's *first-call* behaviour: initial `fac = sqrt(eps)` and the increment
`del = (y + fac*max(|y|, thresh)) - y`, evaluated as written so the step is
exactly representable. MATLAB's `numjac` may then refine `fac` when a column's
difference looks like round-off; with the well-scaled twelfth-order state here
that refinement does not trigger. `"central"` uses the same increment in a
central difference — more accurate, and what `LinModelv2.m`'s own header comment
describes. The two agree to better than 1e-4 relative on `F` and `G`.

## Building a model for a different aircraft

Start from [`templates/new_aircraft.py`](templates/new_aircraft.py). It builds a
complete model, validates it, trims it and flies it:

```bash
python templates/new_aircraft.py
```

**You need about twenty numbers, not thirty-six tables.** That is the thing
worth knowing. A `ModelData` has 36 coefficient tables, which looks daunting,
but `BusinJetM` is really one derivative per table multiplied by a
compressibility factor derived from the geometry — six of the tables are
identically zero, and several more are fixed multiples of others.

**Pick the Mach-dependent form** (`MODEL='Mach'`) unless you need stall.
Every coefficient is a single number at the reference condition; angle of
attack enters linearly. The alpha-dependent form (`MODEL='Alph'`) needs a whole
*curve* per coefficient, and buys you post-stall flight to 90 degrees — worth it
only if that is what you are studying.

**Where the numbers come from**, in order of preference:

1. **Published derivatives.** NASA technical notes, flight-test reports and the
   appendices of most flight-dynamics texts tabulate exactly these quantities.
   Transcribe and go.
2. **A handbook build-up from a three-view.** Lift slopes from aspect ratio and
   sweep, tail contributions from tail volume, damping from tail arm.
   [`flightv2/modelbuild_jt.py`](flightv2/modelbuild_jt.py) is a complete worked
   example — it does exactly this for the jet trainer, and its three-view
   scaling reproduces the independently quoted wing area to four figures.
3. **Scale a similar aircraft.** Start from whichever model here is closest and
   scale by area, span and tail volume.

[`flightv2/handbook.py`](flightv2/handbook.py) collects the estimation
formulas route 2 needs — lifting-surface slope, Oswald factor, downwash
gradient, flat-plate friction, Prandtl and Helmbold factors, Newtonian
high-alpha, tail volume — so a new aircraft calls them rather than copying
them. They are verified to reproduce the MATLAB-checked `ModelBuildJT`
internals exactly.

[`flightv2/mb339.py`](flightv2/mb339.py) is route 2 done for a real aircraft.
Run `python -m flightv2.mb339` to see the build, its provenance, its
cross-checks and its fitted drag polar.

### Drag polars

`handbook.DragPolar` holds a quadratic polar `CD = CD0 + K CL²` and derives the
usual quantities from it — Oswald factor, `(L/D)max`, the lift coefficient and
speed for best lift-to-drag. `mb339.fit_drag_polar()` shows how to obtain one
when you have performance figures but no drag data: each published number
(maximum speed, service ceiling, best rate of climb) is a statement that thrust
balances drag somewhere, which is one equation in `CD0` and `K`.

**Where the compressibility correction belongs.** On `CD0`, not on `K`.
Parasite drag is flat until critical Mach and then rises sharply
(`handbook.wave_drag_rise`, Lock's fourth-power law, with `M_dd` from
`handbook.drag_divergence_mach`). The induced factor needs no Mach correction
at all: induced drag depends on `CL` alone — the trailing wake that carries it
has incompressible crossflow — and the aero models already obtain `CL` from a
Mach-dependent `CLAlpha`, so the effect is present through `CL`. Correcting `K`
as well counts it twice, and fitting that way drives the implied Oswald factor
to 1.04, which no planar wing achieves.

Stengel's business jets instead scale `CD0` by the Prandtl factor
`1/sqrt(1-M²)` as a stand-in for drag divergence. That is kept for fidelity in
the ported models, but it gets both the level and the shape wrong: fitting the
MB-339's published performance three ways, the constant-`CD0` form reduced the
residual in the earlier exploratory fit (RMS 0.070 against 0.153). The MB-339 therefore uses the constant
form, and for it `CD0` and `CDTable[0]` agree; for the business jets they agree
only at Mach 0.

**Then validate it.** Getting forty numbers right by hand does not happen first
time, and a single wrong sign produces an aircraft that will not trim, or trims
and then diverges, with nothing to say why:

```python
from flightv2.validate import validate_model
validate_model(my_model)
```

It checks structure (table lengths, monotonic independent variable, no NaN),
mass and inertia (positive, and a physically realisable tensor — `Ixx*Izz` must
exceed `Ixz²`, since the roll and yaw equations divide by the difference), the
dozen **sign conventions** that make an aircraft stable, and then whether it
actually trims and what modes come out.

The sign conventions are where nearly all the mistakes are, and they are not
universal — a derivative copied from a source that defines the elevator
positive trailing-edge-*up* has the wrong sign here.
`flightv2.validate.SIGN_CONVENTIONS` lists all of them with the physical reason.

The validator earns its keep on the shipped models too: it is what found the
`CnrHatTable` sign problem in the business jet documented below.

## The jet-trainer model build

`ModelBuildJT.m` is the adjunct program of Section B.4: a one-shot handbook
build-up that estimates the mass, inertia, aerodynamics and thrust of a generic
supersonic jet trainer, then writes the tables `FLIGHTv2.m` loads. Dimensions
come from a reference aircraft's three-view scaled by the wingspan ratio; masses
and inertias from simple geometric shapes and the parallel-axis theorem; lift
slopes from lifting-surface theory; and the high-alpha and transonic regions
from cubic fits that match value and slope at both ends.

In MATLAB it writes `AlphaModelData.mat` and `MachModelData.mat`. Here
`build_jet_trainer()` returns the two `ModelData` objects, and `load_model` runs
it on first use and caches the result — so there is no build step to remember
and no `.mat` file to go stale:

```python
from flightv2 import build_jet_trainer, jet_trainer_geometry, mach_sim_fcn_jt

geom = jet_trainer_geometry()      # Chapter 2: dimensions, mass, inertia
alpha_md, mach_md = build_jet_trainer(verbose=True)   # prints the transcript
```

The three-view scaling reproduces the quoted 27.77 m² wing area to four figures,
which is a useful check that the geometry chapter is faithful.

MATLAB opens some seventy separate plot windows, one curve each;
`plot_tables()` draws the same curves grouped into seven panels, keeping the
original figure numbers in the subplot titles.

## Not ported

The MATLAB `disp` transcript is reproduced, including `num2str`'s five-
significant-digit formatting, but matrix echoes print in NumPy's format rather
than MATLAB's. `ModelBuildJT.m`'s transcript is reproduced for the scalar
diagnostics and the tables, not line for line.

## Faithfulness notes

Kept as written in the original, because changing them would change results:

- **`AlphaModel.m` looks the asymmetric-spoiler rolling-moment derivative up in
  `CYdASTable`, not `CldASTable`.** The two differ by roughly a factor of 20.
  Flagged at `aero.py`.
- **`AlphaModel.m` looks up `CLalph` and never uses it** — the alpha-dependent
  `CLTable` already carries the alpha effect.
- The quaternion wind-height error and stale load-factor endpoint indices
  have been corrected. `eomq_wind_height_from_w=True` is an explicit low-level
  source-comparison switch, not the default. Normal load is calculated from
  instantaneous force coefficients, including at the event endpoint.
- **Section 5 is nested inside the `if TRIM >= 1` block**, so `LINEAR = 1` has
  no effect unless `TRIM = 1`.
- **`dE` is labelled "Overridden if TRIM = 1"** in the user-input chapter, but
  it is not: the trim search solves for the *stabilator* `dS`, and the elevator
  is passed through untouched. The comment is corrected in `Config`; the
  behaviour is unchanged. The distinction matters because it is what makes the
  elevator the right place for a test input — see below.

The corrected trainer build is listed in `modelbuild_jt.CORRECTIONS`:
engine mass moments, fin moment arms, dimensionless pitch-rate derivatives,
per-radian pitch slopes, moment-reference convention, single-counted baseline
induced drag, cubic-join slope sign, tail inertia dimensions and flap/rate
couplings. The inherited `CMarb=-1 m` is retained: its corrected mass center is
-9.5952 m and its simulation center is -10.5952 m. It has a negative static
margin; a report must expose its divergent roots rather than assert that every
model has three stable oscillatory mode pairs. A changed loading must be
explicit (`build_jet_trainer(CMarb=...)`).

Remaining MATLAB Mach-function conventions are described in
`modelbuild_jt.FIDELITY_NOTES`.

One that is worth knowing before you draw conclusions from the business jet:

- **`CnrHatTable` has the wrong sign in `BusinJetA` and `BusinJetM`.** Yaw
  damping must be negative; both business-jet models tabulate it positive
  (+0.065 at the reference condition), so the fin feeds the Dutch roll instead
  of damping it. The consequence is not cosmetic: the Dutch roll damping ratio
  is +0.008 at Mach 0.3 and goes **negative above about Mach 0.4** — the mode
  is divergent over most of the envelope. Flipping that one sign gives +0.036
  to +0.012 across the same range, which is light but stable. `BusinJetA`
  builds it as `CnBeta*lvt/b - ...`; `ModelBuildJT.m` builds the equivalent
  term as `2*CnBetaVT*(xCPvt/b)`, and since `xCPvt` is negative the trainer
  comes out correctly. Either a transcription slip or a convention mismatch
  with the source data. The tables are kept as published;
  `flightv2.validate.validate_model` flags the sign.

Corrected here, with the deviation noted in the code:

- **`ALTunit = 'f'` reads an undefined variable** in the original: `hm` is
  computed from `hft` one line before `hft` is assigned. Ordered correctly.
- **`TASfps` is computed with `ft2m` instead of `m2ft`** in the `'IASm'` and
  `'KIAS'` branches. Display-only; computed correctly.
- **Figure 2's flap subplot plots `deluHis(6)`** — a linear index into the
  matrix, yielding a scalar, which cannot plot against a 4-element time vector.
  The flap column is plainly what was meant.

## Tests

```bash
python tests/test_flightv2.py
```

The main suite is runnable with or without pytest. It covers the compatibility shims,
the atmosphere against its own table, rotation-matrix orthonormality and
DCM/quaternion consistency, and then the parts worth actually checking:

- **Trim nulls the accelerations** it claims to null — `udot`, `wdot`, `qdot`
  all below 1e-5, cost below 1e-9, for the five tabulated aircraft models.
- **Euler and quaternion trajectories agree** to integration tolerance over the
  full 30 s run, and the quaternion norm holds to 1e-9.
- **The linear model predicts the nonlinear response.** `F` and `G` integrated
  over 1 s reproduce the pitch-rate response to a 0.1-degree elevator step to
  within 2%.
- **Mode interpretation follows the actual roots:** the stable introductory
  aircraft show oscillatory modes; the aft-loaded trainer has real divergent
  longitudinal roots. Exactly three kinematic eigenvalues sit at the origin.
- **The phugoid matches the textbook `sqrt(2) g / V`** to within 15% across all
  five models, which checks the whole trim-and-linearise chain rather than any
  one set of tables.
- **Trimmed level flight holds altitude** to under a metre over 30 s.
- **The terminal event stops the run at ground contact.**
- **Altitude and velocity unit conversions are self-consistent** — the same
  condition expressed in metres or feet, Mach or true airspeed, gives the same
  trim.
- **The trainer can be analyzed at supersonic trim** at Mach 1.2 and 9000 m;
  that mathematical equilibrium is not a claim of open-loop stable flight.
- **The model build holds together** — the cubic fit matches values and slopes
  at both ends, the three-view scaling reproduces the quoted wing area, the
  component masses sum to the empty mass, the inertia matrix is positive
  definite, the Mach factors are normalised and peak near Mach 1, the fitted
  lift/drag/moment tables have no steps at the segment joins, and unstable static derivatives are identified rather than silently retuned.
- **Measurement agrees with theory.** The mode estimators, run on the
  disturbed nonlinear simulation, recover the linear model's eigenvalues to
  within 2% in frequency — which is what notebooks 2 and 3 are about. The
  spiral's *sign* is checked the same way: bank the aircraft 5 degrees, let go
  for 200 s, and the legacy business jet diverges while the MB-339 converges.
- **The validator catches what it claims to.** A planted unphysical `Ixz`, a
  short table, a NaN and three reversed signs are each found and named; every
  shipped model passes; and the `new_aircraft.py` template builds, validates
  and trims clean out of the box.
- **The teaching layer does what it claims** — every checker accepts the
  reference function it grades against; a planted sign error is localised to
  the one output it affects and to the cases that exercise it; a wrong return
  shape and an exception in student code are both reported rather than
  crashing; replacements are always undone, even when the block raises; and
  the mode classifier separates state participation and reports real longitudinal roots when the loading is unstable.

## Sanity check

Business jet, Mach 0.3 at 3050 m: trim is 4.43 deg angle of attack, −2.78 deg
stabilator, 18.9% throttle, at a cost of 1.0e-11. The LTI model at that
condition gives a short period of 3.77 rad/s at ζ = 0.31, a Dutch roll of
1.51 rad/s, a phugoid of 0.140 rad/s at ζ = 0.056, and a 0.78 s roll
subsidence — and the nonlinear elevator-step response shows exactly those two
longitudinal periods, 1.7 s of short-period ringing decaying into a 45 s
phugoid.

The corrected generic trainer has a negative static margin at its inherited
loading and does not have the earlier reported stable short-period pair.
Recompute mode tables from the corrected build; the old numerical examples
are not validation targets. The MB-339 is the default stable teaching example.

---

No explicit or implicit warranties are made regarding the accuracy or
correctness of the computer code. The twelfth-order mathematical models are
motivated by actual aircraft but should not be construed as accurate
representations of any particular aircraft.

### Boeing 747 and F-104 local reference models

The selectable `B747_PA` and `F104_PA` models embed published approach-condition
load derivatives in the existing nonlinear rigid-body plant. They retain
acceleration derivatives through an implicit descriptor solve. They are local
models; their aerodynamic derivatives are frozen, and `run` rejects a different
nominal speed or altitude. Use the five `TABLE_TYPES` for envelope exercises;
`AC_TYPES` lists all seven aircraft.

```python
from flightv2 import run
from flightv2.reference_aircraft import reference_config, doublet_response

result = run(reference_config('B747_PA'), verbose=False)
t, nonlinear, linear = doublet_response(result.md, channel=0, amplitude_deg=.25)
```

The 747 uses Quaderno 16, Tables 16.3/16.11, condition 2 (85.07 m/s, sea level),
in fixed trim-stability axes. The bank-angle gravity term missing from printed
Eq. 16.247 is retained; the resulting lateral roots match the listed roots.
The F-104A uses [NASA CR-2144](https://ntrs.nasa.gov/citations/19730003312),
Tables III-2, III-3, III-9, PA column 1 (287 ft/s, Mach .257, sea level), in
body axes. This differs from the Mach .24 Napolitano plots in the Quaderno.
Published starred moment derivatives are not inertia-corrected again. Its
open-loop lateral modes are unstable; no yaw damper is added.

Pitch inputs are increments about source trim (F-104 stabilator -7.1 degrees).
Elevator and stabilator are alternative unit-gain paths to the same effector;
use one at a time. Constant force bias enforces exact equilibrium despite
rounded source coefficients. A calibrated throttle gain (twice reference drag
per unit throttle) serves the trim solver; it is not identified engine data.
Response checks use surface inputs, holding throttle at .5.

The doublet helper resolves switching times exactly and integrates mathematical
sea-level trajectories without a terrain event, keeping load derivatives fixed.
Standard `run` retains its terrain stop, which may end sea-level flight at once.
The companion course notebook is
`../Stability/course_notes/05_reference_aircraft.ipynb`; it prints the derivatives,
final models, and verification results and plots nonlinear/linear responses.
Run `python tests/test_reference_aircraft.py` for source-root comparisons,
Jacobian/trim checks, and second-order convergence of all three surface channels.

### JSBSim cross-check (B747 and F-104)

`notebooks/06_jsbsim_comparison.ipynb` explains a reproducible comparison with
JSBSim's bundled `B747` and `f104` aircraft. With the optional `jsbsim` package
installed, run from this directory:

```sh
MPLBACKEND=Agg python benchmarks/jsbsim_comparison.py
python tests/test_jsbsim_comparison.py
```

Results, matrices, CSV time histories and plots are written to
`benchmarks/results/jsbsim/`. The saved run uses JSBSim 1.3.1, clean aircraft
at 3048 m, at 120 m/s (B747) and 150 m/s (F-104), with default bundled loading.
The F-104 radar range is initialized to a finite value because its bundled
FlightGear subsystem otherwise fails outside FlightGear. Fuel consumption is
frozen; engine and control dynamics retain the bundled model definitions.
No JSBSim installation files are edited.

This is a **shared local load derivative / different rigid-body plant** test.
JSBSim's linear model is transformed from airspeed/angles in feet to body
velocities in SI. Its velocity/rate load derivatives and inertias are inserted
into a temporary local `ModelData`; flightv2 supplies gravity, rigid-body
transport, attitude kinematics, numerical Jacobians and integration. We compare
four-state longitudinal and lateral eigenvalues, and nonlinear responses to
initial +0.1 degree pitch or bank disturbances over 20 seconds. JSBSim response
perturbations are obtained by subtracting a separate undisturbed trajectory.
These tests use fixed controls, not elevator/aileron/rudder doublets.

The shared derivative columns are not independent aerodynamic validation.
The test does not validate global polars, control gains/signs, engine response,
or the MB339 model. The port's extracted local loads freeze altitude dependence;
JSBSim retains atmosphere, Earth curvature and rotation, and variable gravity.
The JSON also compares JSBSim's full linear response and a version with its
altitude column removed, to help distinguish these effects. This local freeze
belongs to the benchmark's derivative model; the ordinary table-based flightv2
models still update atmospheric density with altitude.

The existing `B747_PA` / `F104_PA` published models are listed separately in
the JSON and notebook. Their approach conditions, masses, axes, configurations
and aerodynamic sources differ from these clean-flight cases. Their mode
values are context, not pass/fail targets for JSBSim. Original references:
[JSBSim project](https://github.com/JSBSim-Team/jsbsim) and
[linearization API](https://jsbsim-team.github.io/jsbsim/python/FGLinearization.html).

### Running our complete MB339 model in JSBSim

`benchmarks/mb339_jsbsim.py` exports the Python MB339 Mach tables and model
formulas to `benchmarks/jsbsim_aircraft/MB339_python/MB339_python.xml`.
JSBSim evaluates the tables, coefficients and forces natively; no Python load
or state-derivative callback drives its simulation. To regenerate the export
and comparison results:

```sh
MPLBACKEND=Agg python benchmarks/mb339_jsbsim.py
python tests/test_mb339_jsbsim.py
```

The exporter preserves mass, inertia, moments about the CG, Mach-dependent
lift/control/rate derivatives, the quadratic polar, and the same thrust law.
The fixed horizontal tail remains fixed: elevator and equivalent pitch trim
are two additive paths to the conventional elevator. Surface inputs use radians;
actuators are ideal and instantaneous, matching the Python model. The thrust
law is an XML external body force at the CG, not a new Viper turbine model.
Body X/Y/Z forces reproduce the port's alpha-only lift/drag rotation at sideslip.
The explicit `negated_crossproduct_inertia="false"` mass-balance convention
makes the physical body inertia off-diagonal `-Ixz`. An applied-moment check
verifies the convention, independently of the displayed property sign. See
[JSBSim's inertia reader](https://jsbsim-team.github.io/jsbsim/FGMassBalance_8cpp_source.html)
and [external force documentation](https://jsbsim-team.github.io/jsbsim/classJSBSim_1_1FGExternalForce.html).

The comparison includes 30 deterministic states spanning Mach .2–.8, altitude
500–10000 m, sideslip, angular rates and all seven input channels; independent
trim solutions at (3050 m, 130 m/s) and (6000 m, 180 m/s); separate central
finite-difference A and B matrices; and elevator/aileron/rudder doublets of
+0.25 degrees on [1,2) s and -0.25 degrees on [2,3) s over 20 seconds. Each
response subtracts that simulator's own undisturbed trajectory from a run at
the same initial state and nominal controls. Response runs use the Python
trim in both simulators; JSBSim's small trim residual is retained and baseline
subtraction exposes perturbations about that drifting trajectory. Matrices
are also evaluated at the same Python trim, not two slightly different points.

Results are saved under `benchmarks/results/mb339_jsbsim/`; notebook
`07_mb339_in_jsbsim.ipynb` displays them. The generated XML can be loaded with
`fdm.set_aircraft_path('/absolute/path/to/benchmarks/jsbsim_aircraft')` followed
by `fdm.load_model('MB339_python')`; physical controls are named
`mb339/elevator-rad`, `mb339/aileron-rad`, `mb339/rudder-rad`, `mb339/throttle`,
`mb339/spoiler-rad`, `mb339/flap-rad`, and `mb339/pitch-trim-rad`.
There are no landing-gear contacts, actuator lags, fuel burn or engine spool
dynamics in this comparison export. Keep Mach within the Python table domain
[0,.85] and angle of attack within the pre-stall approximation: JSBSim's table
boundary behavior differs from Python's out-of-range NaNs.

This checks independently evaluated simulators using the same **estimated**
aircraft data. It does not establish those estimates as measured MB339 data.
Earth rotation, curvature, gravity and small atmosphere differences are retained
in JSBSim. Saved matrices use the documented Python SI/body-state order, with
position rows interpreted in the local North/East/Down plane. A timestep check
at 1/240 and 1/480 s quantifies control-edge integration sensitivity separately.

### MAE 331 project inputs: JSBSim F-16 and T-38 data

Two standalone inputs now load through the same interface as student aircraft:

```python
from flightv2 import Config, load_aircraft, run

model = load_aircraft('aircraft/t38_jsbsim.json')  # or f16_jsbsim.json
result = run(Config(ALTITUDE=3050, Vunit='TASm', VELOCITY=130,
                    LINEAR=1, SIMUL=0, jacobian_method='central'),
             model=model)
```

Use `aircraft/f16_jsbsim.json` at 160 m/s and 3050 m for the F-16 example.
The CLI also accepts either JSON with `--aircraft-file`. Loading and flying
these files requires no JSBSim installation. The imported aircraft retain
multidimensional aerodynamic tables; they are a separate `Imported` model
family rather than a fit into constant derivative fields in `AircraftDraft`.
The JSON contains editable tables, formulas, geometry, loading, limits,
configuration and source information. Scalar table sign checks do not apply;
`validate_model` checks mass/geometry and reports the separate benchmark scope.

F-16: `benchmarks/f16_jsbsim.py` extracts the locally bundled source, including
default loaded mass, physical inertia tensor, CG and aerodynamic reference
point. The Python code evaluates the source expressions and bilinear tables
independently; JSBSim is not called during Python simulation. A derived native
`F16_direct` benchmark retains the source aerodynamics but bypasses stock FBW,
feel/actuator/flap schedules and turbine dynamics. Both use clean surfaces,
LEF=0, fixed loading, and the same simple jet law (17800 lbf reference thrust,
no afterburner). Our positive aileron maps to positive source aileron; all
control gains/signs are checked using independent finite-difference B matrices.
Neither input is a claim to reproduce stock closed-loop JSBSim performance.

The F-16 comparison runs at (3050 m, 160 m/s) and (6000 m, 200 m/s), comparing
25 load snapshots, independently solved trims, separate finite-difference A/B
matrices at the same Python trim point, and ±0.1 degree stabilator/aileron/rudder
doublets over 12 seconds. Each simulator subtracts its own unperturbed baseline
from a run starting at the same initial point and nominal controls. JSBSim runs
at 240 Hz. Results, CSVs, matrices and plots are in
`benchmarks/results/f16_jsbsim/`. Regenerate with:

```sh
MPLBACKEND=Agg python benchmarks/f16_jsbsim.py
python tests/test_f16_input.py
```

T-38: `benchmarks/build_t38_input.py` formats the complete source aerodynamic
expressions rather than the approximate summary in its header. For example,
the executable clean lift table has CL(0)=0, and the clean zero-alpha parasite
drag is .016; the header lists different values. The source explicitly calls
this an educational model based on public information and estimates. The
original source notice is retained in both JSON and `aircraft/sources/T38.xml`.

The T-38 source uses normalized controls without a physical-angle calibration.
The user-approved **assumed** travel is ±20 degrees for pitch and each aileron,
and ±30 degrees for rudder. These are teaching assumptions, not verified T-38
surface limits. Inputs to our simulator remain radians: positive pitch is
mapped to `(u[0]+u[6])/radians(20)`, left/right aileron to `±u[1]/radians(20)`,
and rudder to `u[2]/radians(30)`. The Mach-dependent feel, asymmetric stock
control limits and yaw augmentation are bypassed. Flap input is converted to
degrees for the original tables; asymmetric spoiler input has no effect.
Reference thrust is two 2050 lbf military ratings with the same simple jet lapse
law, without afterburner or spool dynamics.

The T-38 includes Cmadot=-9. Its acceleration-dependent moment is retained by
solving `(I - a bᵀ) xdot = rhs` inside the nonlinear equations, with
`alphadot=(u*wdot-w*udot)/(u²+w²)` in zero wind. Linearization still finite-
differences those equations; this is not an analytic state-space model.
Induced drag uses the **current** CL squared. That is the continuous-time
interpretation of the source's CL-squared property, rather than copying a
possible discrete evaluation lag from JSBSim. This T-38 input has been checked
for source-table values, Newton–Euler balance including Cmadot, trim,
linearization and short steady-flight simulation. It has not yet received the
full native JSBSim transient comparison performed for the F-16.

```sh
python benchmarks/build_t38_input.py
python tests/test_t38_input.py
```

Both JSON files declare a conservative subsonic teaching envelope; flight
outside that envelope raises an error. These are chosen course-use limits,
not new flight-envelope certification. Individual imported tables retain the
source's constant extension at their breakpoint edges. The source F-16 is
GPL-licensed; its author/license notice and full source are retained alongside
the derived input. Source links:
[F-16](https://github.com/JSBSim-Team/jsbsim/blob/master/aircraft/f16/f16.xml),
[T-38](https://github.com/JSBSim-Team/jsbsim/blob/master/aircraft/T38/T38.xml).

### Course aircraft pairings

`aircraft/project_pairings.json` records the requested assignments and suggested
check conditions. Input files use the same standalone `load_aircraft` interface:

| Pair | Project input | Paired input |
|---|---|---|
| Fighter | `aircraft/f16_jsbsim.json` | `aircraft/f4n_jsbsim.json` |
| Turboprop | `aircraft/dhc6_jsbsim.json` | `aircraft/c130_jsbsim.json` |
| Transport jet | `aircraft/md11_jsbsim.json` | `aircraft/b747_jsbsim.json` |
| Propeller aircraft | `aircraft/p51_jsbsim.json` | `aircraft/pc7_jsbsim.json` |

**Class demonstration:** T-38 / MB339, using `aircraft/t38_jsbsim.json` and
the built-in `MB339` model. The manifest records this separately from the
final-project assignments, with a shared demonstration point of 3050 m and
130 m/s.

These pairings organize the course cases. They are not expectations of matching
stability derivatives or responses between different aircraft. Each imported
model is checked against its own source aerodynamic formulas and loading.
The new B747 JSON is the full source-table import; `B747_PA` remains the separate
published approach-derivative example described above.

```python
from flightv2 import load_aircraft, level_flight_config, run

model = load_aircraft('aircraft/dhc6_jsbsim.json')
cfg = level_flight_config(model, altitude_m=1500, speed_m_s=65,
                         LINEAR=1, SIMUL=1, tf=8)
result = run(cfg, model=model)
```

`level_flight_config` balances six accelerations by solving for alpha, pitch
surface, throttle, aileron, rudder and bank at zero sideslip/rates. It accounts
for the DHC-6 source's lateral CG offset. The returned configuration uses
`TRIM=0` to preserve that equilibrium. `LINEAR=1` now also works at a supplied
operating point with `TRIM=0`; the A/B matrices still come from numerical finite
differences. The original longitudinal trim remains available for symmetric
conditions. Imported models now retain the full body inertia tensor, including
the DHC-6's nonzero Ixy/Iyz entries. Other model families keep their existing
inertia formulation.

The DHC-6 pitch-control data contain a three-dimensional alpha/elevator/flap
table. The importer preserves it using trilinear interpolation, with the same
edge extension as the source. Alpha-rate pitching terms are retained through
the implicit acceleration solve. The course examples require zero wind for
that solve. Moments are transferred from the aerodynamic reference point to
the loaded CG exactly once.

`benchmarks/build_project_aircraft.py` builds the missing project inputs from the
local JSBSim installation, including aircraft-local engine files when present.
It copies the original aircraft XML and fileheader notices into
`aircraft/sources/`, records source hashes/versions and engine ratings, and
checks each model at two conditions:

| Model | First condition: altitude / TAS | Second condition: altitude / TAS |
|---|---|---|
| P51 | 1500 m / 100 m/s | 3000 m / 120 m/s |
| PC7 | 1500 m / 75 m/s | 3000 m / 85 m/s |
| F4N | 3050 m / 160 m/s | 6000 m / 200 m/s |
| DHC6 | 1500 m / 65 m/s | 3000 m / 75 m/s |
| C130 | 1500 m / 100 m/s | 3000 m / 120 m/s |
| MD11 | 3050 m / 170 m/s | 6000 m / 210 m/s |
| B747 | 3050 m / 170 m/s | 6000 m / 210 m/s |

Checks cover independently evaluated native JSBSim aerodynamic snapshots,
six-acceleration trim, finite-difference A/B matrices, three-second equilibrium
flight and eight-second pitch/aileron/rudder doublet responses in Python.
Native load fixtures impose alpha-dot and instantaneous CL-squared explicitly
to compare the same formulas; this avoids conflating source update ordering
with interpolation or units. It is not a full stock-JSBSim engine/FCS transient
comparison. The completed F16 direct-surface comparison remains in notebook 8.
Results, matrices, CSV histories and plots for the imported project models are in
`benchmarks/results/project_pairings/`; notebook 10 displays the pairing table,
results and examples.

The new imports use direct ideal controls, frozen loading and equivalent axial
thrust at the CG from resolved source `milthrust` ratings with the existing
lapse law. This is explicitly a **reduced propulsion approximation** for the
DHC-6/C-130; it does not import their propeller, governor, power or asymmetric
engine dynamics. The DHC-6 propulsion-dependent pitching term is retained in
the data but evaluated at thrust-coefficient=0, so propwash coupling is omitted.
F4N boundary-layer control is off and its flaps are fixed clean because the
source normalized flap angle lacks an angular calibration. Inactive channels
have zero gain rather than obstructing numerical B-matrix perturbations.
No yaw augmentation, afterburner or stock control scheduling is added.

Some source configurations have growing open-loop modes. They are reported,
not tuned away. These educational source databases should not be presented as
validated flight-test data; preserve the original source qualifications when
using them in projects.

```sh
MPLBACKEND=Agg python benchmarks/build_project_aircraft.py
python tests/test_project_pairings.py
```

### Model-derived polars for performance exercises

The imported aircraft already include lift and drag expressions. Run
`python benchmarks/build_drag_polars.py` to generate clean polars for all project
and demonstration pairs, saved as CSV samples, fit summaries and plots under
`benchmarks/results/drag_polars/`. Notebook 11 presents the data and exercises.
These are **model-derived polars**, not independent wind-tunnel or flight-test
measurements. Source educational estimates and the MB339 drag calibration retain
the limitations described above.

Each curve fixes Mach, altitude, loading/CG, flap/gear configuration and zero
sideslip/rates/alpha-rate. Pitch, aileron and rudder are chosen to balance all
moments about the CG while alpha is swept. This is moment trim, not a steady
level-flight solution at every polar sample: lift is not constrained to weight.
No propwash/BLC or engine-dependent pitch effects are added. The DHC6/C130 and P51/PC7 pairs
use Mach .18/.25 at 1500 m; the other pairs use Mach .4/.6 at 3050 m. The polar
coordinates are the model's clean wind-axis CL/CD at zero sideslip.

CSV files preserve all supported moment-trimmed samples. Fits use only available
samples within CL=.1 to 1.0 and report the actual interval for each curve.
Both CD=a+k CL² and CD=a+b CL+c CL² fits are included, with residuals. A fitted
intercept may be an extrapolation; it is not automatically a measured zero-lift
drag coefficient. Best sampled L/D is labeled as such, with a flag if it occurs
at the fit interval boundary. No stall limit or global maximum is inferred.

Students can compare aerodynamic efficiency and use polars for drag/thrust/power
required and glide exercises. A speed sweep must use the polar at the matching
Mach and configuration, or explicitly declare a frozen-polar approximation.
Credible maximum speed/climb requires a suitable thrust/power-available model;
range/endurance also needs TSFC/BSFC and fuel/loading data. The current equivalent
thrust approximation is particularly limited for the turboprop pair. Independent
experimental/manufacturer performance data would add a separate validation step.

### P-51D / PC-7 extension

The final propeller-aircraft project pair is **P51/PC7** (the local PC-7 trainer,
not the PC-6 Porter). `aircraft/p51_jsbsim.json` imports bundled `p51d`, and
`aircraft/pc7_jsbsim.json` imports bundled `pc7`. Both have native source-load
checks, six-acceleration trim, finite-difference A/B matrices, steady flight and
control doublets, using the same project-input interface. Notebook 10 includes
their flight checks; notebook 11 includes clean moment-trimmed polars at Mach
.18/.25, 1500 m, raw CSV data and both quadratic fits.

These inputs use an explicit shaft-power proxy rather than a jet-thrust law:
`T = eta * P_ref * throttle / V`, with the inherited density/altitude lapse.
Source reference power is 1700 hp (`maxhp`) for the P-51 and 549.8 hp (`maxpower`)
for the PC-7. The assumed constant propeller efficiency is .8. Actual piston
boost/mixture, turbine schedules, propeller maps/governors, torque/P-factor and
powered slipstream are not simulated. `StaticThrust` is only the compatibility
reference value at 100 m/s, not true static thrust; the validator labels it as
such. The proxy is bounded by the declared nonzero-speed teaching envelope.
The unpowered polar export sets throttle and induced velocity to zero.

The import preserves sum/power/absolute-value expressions and the P-51's
alpha-in-degrees tables. Powered prop-induced velocity is held at zero; the
P-51's source buffet/compressibility oscillation terms are disabled. The PC-7's
Reynolds-dependent tables use Sutherland viscosity in Python; native load checks
match Reynolds number explicitly, isolating interpolation and force conversion.
Source table edge extension remains active where declared source axes end.
The PC-7's alpha-rate lift also enters CL², making its acceleration coupling
quadratic. The solver selects the root continuous with the linear solution;
independent Newton–Euler force and moment checks verify the result.

The sampled P-51/PC-7 polars are not necessarily well represented by a symmetric
quadratic over the entire fitted interval. Use the raw curves or document an
acceptable fit interval/residual. They are model-derived predictions, not new
measured aerodynamic or performance validation data.

```sh
python benchmarks/build_project_aircraft.py --only P51 PC7
python benchmarks/build_drag_polars.py
python tests/test_p51_pc7.py
```

Performance plots/fits use the initial rising-lift branch, stopping at the first
sampled decrease in CL. This prevents the P-51's post-peak lift-curve fold from
entering the same fit as pre-peak data. Raw CSVs retain the full sampled curve;
the summary records the last pre-peak index and excluded count. This branch
selection identifies a sampled feature of the model, not a measured stall limit.
