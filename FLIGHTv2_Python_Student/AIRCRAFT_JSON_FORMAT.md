# Course aircraft JSON: a reader's and implementer's guide

The project inputs use `format = "flightv2.jsbsim_aero"`, `version = 1`.
A different format, `flightv2.aircraft`, is the scalar guided-entry worksheet;
it is not the project expression-tree format described here. The pairing
manifest is `flightv2.project_pairings`; the saved notebook selection is
`flightv2.project_selection`. Choose an aircraft JSON, not either manifest,
when inspecting an aircraft's aerodynamic data.

## Fields and units

| Field | Interpretation |
|---|---|
| `name` | Actual imported model identity; retain it in reports. |
| `parameters` | `mSim` [kg], `S` [m²], `b`, `cBar` [m], `Ixx/Iyy/Izz/Ixz` [kg m²], reference `StaticThrust` [N]. |
| `inertia_tensor_kg_m2` | Full physical body-axis tensor. Off-diagonal xz is `-Ixz`; use the full tensor if Ixy/Iyz are nonzero. |
| `aerorp_from_cg_body_m` | Body-frame vector from loaded CG to aerodynamic reference point [m]. |
| `configuration` | Loading, structural CG, direct-control assumptions, flap normalization, omitted systems and source qualifications. |
| `configuration.cg_structural_m` | Loaded CG in source structural frame: x aft, y right, z up [m]. It is not the body-frame offset above. |
| `limits` | Declared teaching bounds: Mach, geometric altitude [m], alpha [rad], absolute beta [rad]. These are not certification limits. |
| `functions` | Named aerodynamic expression trees, each with an axis (or `null` for a helper), description and expression. |
| `fixed_properties` | Explicit disabled/frozen source properties, including some propwash/BLC/buffet terms. |
| `current_lift_induced_drag` | Use instantaneous total lift coefficient squared in the continuous-time model. |
| `alpha_dot_coupling` | Alpha-rate terms require an implicit acceleration solve. |
| `quadratic_alpha_dot_coupling` | PC7 alpha-rate lift enters CL², producing a quadratic acceleration coupling. |
| `propulsion_model` | When present, describes the P51/PC7 shaft-power proxy and assumed efficiency. `StaticThrust` is then the compatibility value at its reference speed, not true static thrust. |
| `source` | Original fileheader, source path/URL, hashes, version and engine metadata. Absolute source paths are provenance, not files that must exist on another computer. |

## Expression language

No Python code is stored in the trees. Do not execute JSON text as source code.

| `op` | Evaluation |
|---|---|
| `value` | The literal numeric `value`. |
| `property` | Look up `name` in the current flight/configuration property dictionary. |
| `product` / `sum` | Multiply/add evaluated `args`. |
| `abs` | Absolute value of the single argument. |
| `pow` | First argument raised to the second. |
| `table` (1D) | `inputs[0]`, increasing `row`, matching `values`. Linear interpolation. |
| `table` (2D) | Row input `inputs[0]`, column input `inputs[1]`; matrix `values[i][j]` corresponds to `row[i]`, `column[j]`. Bilinear interpolation. |
| `table3` | Slice variable `input`; increasing `breakpoints`; each matching `slices[k]` is a 2D table. Interpolate between adjacent slice results. |

Source tables use constant edge extension outside individual breakpoint arrays;
the aircraft's declared teaching limits still apply. Reject unsupported tree
operations rather than silently dropping terms. Display units for table axes
from the property names; a numeric array alone does not identify its axes.

## Mixed units inside expressions: do not skip this step

The importer keeps the original JSBSim property convention while evaluating
source formulas. Top-level SI parameters do **not** change those property units:

| Property | Unit / definition |
|---|---|
| `aero/qbar-psf` | Dynamic pressure [lbf/ft²]. |
| `metrics/Sw-sqft` | Reference area [ft²]. |
| `metrics/bw-ft`, `metrics/cbarw-ft` | Span/chord [ft]. |
| `aero/alpha-rad`, `aero/beta-rad`, surface `*-rad` | Radians. |
| `aero/alpha-deg`, `fcs/flap-pos-deg` | Degrees. |
| angular-rate `*-rad_sec` | rad/s. |
| `aero/bi2vel`, `aero/ci2vel` | b/(2V), c/(2V) [s]. |
| `velocities/u-aero-fps` | Body axial air-relative velocity [ft/s]. |
| `atmosphere/rho-slugs_ft3` | Density [slug/ft³]. |
| `velocities/mach`, `aero/Re` | Dimensionless Mach and Reynolds number. |
| `aero/h_b-mac-ft` | Dimensionless height/span ratio despite the historical name. |

Evaluate helper functions first. If the model uses current CL², compute total
lift from its lift expressions before using CL² in drag. Sum dimensional
function values by axis. A name such as `aero/coefficient/CLalpha` can contain
`qbar * S * ...` and return a **force**, not a lift coefficient.
Convert summed forces using **1 lbf = 4.4482216152605 N**, and summed moments
using **1 lbf ft = 1.3558179483314 N m**. Do not apply qbar/S a second time.

The source DRAG/SIDE/LIFT axes are wind axes. With D, Y, L positive in those
source conventions and body axes x forward, y right, z down:

```text
Fx = -D*cos(alpha)*cos(beta) - Y*cos(alpha)*sin(beta) + L*sin(alpha)
Fy = -D*sin(beta)           + Y*cos(beta)
Fz = -D*sin(alpha)*cos(beta) - Y*sin(alpha)*sin(beta) - L*cos(alpha)
M_CG = M_reference + cross(aerorp_from_cg_body_m, F_body)
```

Apply the moment-reference transfer once. For the source raw moment axes,
ROLL/PITCH/YAW map to body L/M/N.

## Controls and propulsion

Our interface uses `[pitch increment, aileron, rudder, throttle, asymmetric
spoiler, flap, pitch trim]`. Surface entries are radians; throttle is a fraction.
Pitch increment and trim add to the same modeled pitch surface. Positive pitch
input is trailing-edge down; positive aileron is left trailing-edge down;
positive rudder is trailing-edge left. Inspect each input's `configuration`
for normalization, sign mappings and inactive channels. In particular, T38
normalized travel uses the approved assumed 20/20/30-degree calibration.

The standard imports use a reduced equivalent-thrust/lapse law. P51/PC7 use
`eta * reference_power * throttle / V` with the recorded reference efficiency
and lapse assumptions. Neither description imports stock JSBSim engine/FCS
or propeller/governor dynamics. These approximations limit performance claims.

Alpha-rate loads depend on accelerations, not just on pitch rate. At zero wind,
`alphadot = (u*wdot - w*udot)/(u*u+w*w)`. The provided evaluator solves the
implicit system; PC7 includes a scalar quadratic coupling through CL². Setting
alphadot equal to q or permanently to zero changes the dynamic model.
The given implicit implementation requires zero wind. Reynolds-dependent tables
use viscosity as documented by the Python evaluator.

## Reading versus reproducing the simulator

A browser viewer or `jsondecode` is sufficient to **inspect** the data. To use
another simulator, implement the expression evaluation, property units, frames,
CG transfer, controls, implicit terms and selected propulsion approximation in
that tool, or justify a reduced fit. The original Stengel MATLAB scalar-table
scripts do not automatically accept these multidimensional expression trees.

Verify, in order: identity/loading and units; a representative force/moment
calculation; a trim at an assigned condition; a small perturbation/Jacobian.
Then perform performance or envelope sweeps. Retain the complete supplied JSON
and source notice alongside any converted data, and explain differences from
the supplied model in the report.
