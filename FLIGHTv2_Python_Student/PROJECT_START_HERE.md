# MAE 331: load the right aircraft before doing the project

## 1. Use one complete extracted folder

Extract the complete student download. Open the `FLIGHTv2_Python_Student`
folder containing **pyproject.toml**, **flightv2/**, **aircraft/**,
**benchmarks/** and **notebooks/**. Do not open a notebook inside the ZIP or
copy only the notebook to another folder. The complete current download
includes notebook 12 and its support files; no separate add-on is required.
Keep any earlier extracted copies out of this working folder.

In a terminal in that folder, activate your chosen Python 3.12+ environment:

```sh
python -m pip install -e ".[notebooks]"
python -m notebook
```

Select that same environment as the notebook kernel. If you reinstalled from a
different folder, restart the kernel. A notebook can display correctly while
its kernel imports an older copy of the simulator.

## 2. Choose your pair once in notebook 00

Open **notebooks/00_project_start_here.ipynb**. Run the preflight/setup cells.
Replace `PAIR = None` with your assigned integer, then run the selection cell:

| PAIR | Assignment |
| --- | --- |
| 1 | F-16 / F4N |
| 2 | DHC-6 / C-130 |
| 3 | MD-11 / B747 |
| 4 | P-51D / PC-7 |

This creates **project_selection.json** in the extracted folder. It stores
pair membership and fingerprints of the selected data, not a duplicate model.
No default pair is silently chosen. T-38/MB339 is the class demonstration,
not an additional assigned project pair.

Check the printed pair, model names, data-folder path, JSON paths, mass, wing
area and assigned **altitude in meters / TAS in m/s**. Record that information
with your team checkpoint. If any of it is wrong, stop and fix the selection.
To change pairs, rerun the selection cell in notebook 00, then restart and Run
All in the analysis notebook. If aircraft files or the pairing manifest change,
review the changes and reconfirm in notebook 00.

## 3. Use notebooks 10, 11 and 12

| Notebook | Role |
| --- | --- |
| 00 | Save and verify the assigned pair |
| 10 | Your pair's trim, finite-difference A/B matrices, modes and disturbance response |
| 11 | Your pair's stored polar data, fit quality and limitations |
| 12 | Your pair's performance, flight/maneuver envelope and sensitivity calculations |
| 01–09 | Teaching/validation examples, each with its own explicit example aircraft |

Run the setup cell every time you restart a kernel. Notebooks 10–12 read the
**same saved selection** and print the loaded-aircraft confirmation. Their
packaged reference plots are labeled separately from newly computed results.
Stored benchmark agreement is an implementation check, not flight-test validation.

Do not change only `ACtype` to a JSON filename. `ACtype` selects built-in models;
external project data must be loaded as a model and passed to `run`.
The safest reusable pattern, from inside the extracted folder, is:

```python
from flightv2 import load_project
project = load_project()
project.describe()
name = project.names[0]  # or project.names[1]
result = project.run(name, condition=1, LINEAR=1, SIMUL=0)
```

For an experiment with explicit control over the configuration:

```python
from flightv2 import run
model = project.models[name]
cfg = project.config(name, condition=1, LINEAR=1, SIMUL=1, tf=8)
result = run(cfg, model=model)  # model= is essential
```

`condition=1` or `2` reads that aircraft's assigned altitude and TAS. Different
members of the propeller pairs have different speeds. `level_flight_config`
solves the full equilibrium, so the returned `TRIM=0` deliberately preserves
that solution. `LINEAR=1` still finite-differences the nonlinear equations.
`project.config` protects the assigned operating point: use `delx`/`delu` for
disturbances, or call `level_flight_config` explicitly for a different altitude
or speed. Do not overwrite trim-state fields after solving the equilibrium.
A `Result` made with `SIMUL=0` has no time-history array; use `Fmodel/Gmodel`
for that calculation, not `result.x`.

## 4. Read the data even if you use another simulator

**Browser, no installation:** double-click **aircraft_data_viewer.html**, choose
your assigned JSONs from **aircraft/**, then select the opened aircraft. Inspect
parameters, CG/loading, limitations, formulas, independent variables and all
1D/2D/3D table slices. Nothing is uploaded. The report button saves a readable
HTML copy. The file chooser can open one or both assigned aircraft.

**Plain Python, standard library only:**

```sh
python tools/inspect_aircraft.py aircraft/f16_jsbsim.json
python tools/inspect_aircraft.py aircraft/f16_jsbsim.json --html f16_report.html
```

Replace the filename with the one printed for your assignment. This tool does
not import FLIGHTv2, NumPy, SciPy or JSBSim. The HTML report includes every table.

**MATLAB:** open **tools/read_aircraft_json.m**, change `filename`, and run it
from the extracted folder. The essential read operation is:

```matlab
data = jsondecode(fileread(fullfile('aircraft','f16_jsbsim.json')));
disp(data.parameters)
disp(data.configuration)
```

A JSON reader is not a converter into Stengel's original `.m` model scripts.
Read **AIRCRAFT_JSON_FORMAT.md** before implementing the model in another tool.
In particular, top-level parameters are SI, but aerodynamic expression trees
retain source property units and can return dimensional loads. Do not assume
every item named `coefficient` is dimensionless. Document conversions and compare
a representative load calculation and trim before doing sweeps.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| `ModuleNotFoundError: flightv2` | Install from the extracted folder in the environment used by the notebook kernel. |
| `cannot import load_project` | An older package is active. Reinstall from this folder, select that environment and restart the kernel. |
| Kernel/data folder mismatch | Use one working copy; the error prints both paths. Reinstall from the intended copy. |
| No saved project selection | Run notebook 00 and set your assigned PAIR. |
| Data changed after selection | Review the intended files, confirm again in notebook 00, restart/Run All in the analysis notebook. |
| Missing JSON, figures or support module | Extract the complete current ZIP, not only the notebooks or the old performance add-on. |
| Results still show a different aircraft | Restart kernel, Run All, and check the loaded-aircraft identity block before interpreting outputs. |
| Out-of-envelope/trim error during an experiment | Check units, assigned conditions and declared model limits. Do not substitute a different aircraft to suppress the error. |
