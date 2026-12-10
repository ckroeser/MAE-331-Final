# FLIGHTv2 in Python · Student edition

Python port of Robert F. Stengel's MATLAB FLIGHTv2 aircraft simulator. This
download includes the application, teaching notebooks, exercises, aircraft
inputs, and stored benchmarks. Use Python 3.12 or newer.

## Install and run

Extract the entire ZIP. In a terminal in the extracted folder, activate your
preferred Python environment and run

```sh
python -m pip install -e ".[notebooks]"
python -m flightv2 --linear --no-plots
python -m notebook
```

For command-line or library use alone, `python -m pip install .` installs the
simulator. The editable install in the first command lets your Jupyter kernel
find the extracted aircraft and benchmark data from the installed source.
In Jupyter, open a notebook under `notebooks/`, select the Python environment
where you installed the port, and run the first code cell with **Shift+Enter**.
If the preflight prints `Ready.`, continue with the notebook.

## Final-project students: start here

Open [PROJECT_START_HERE.md](PROJECT_START_HERE.md), then notebook 00.
Select your assigned pair once; notebooks 10, 11 and 12 read the same saved
selection and print the loaded-aircraft identity. Notebooks 01–09 retain their
own teaching examples. This complete download includes the performance notebook;
a separate performance add-on is not required.

For another software package, open [aircraft_data_viewer.html](aircraft_data_viewer.html)
in a browser and read [AIRCRAFT_JSON_FORMAT.md](AIRCRAFT_JSON_FORMAT.md).

## Notebooks

0. [Project start here](notebooks/00_project_start_here.ipynb)
1. [Getting started](notebooks/01_getting_started.ipynb)
2. [Longitudinal modes](notebooks/02_longitudinal_modes.ipynb)
3. [Lateral-directional modes](notebooks/03_lateral_directional_modes.ipynb)
4. [Flight envelope](notebooks/04_flight_envelope.ipynb)
5. [Build your own aircraft](notebooks/05_build_your_aircraft.ipynb)
6. [JSBSim comparison](notebooks/06_jsbsim_comparison.ipynb)
7. [MB-339 in JSBSim](notebooks/07_mb339_in_jsbsim.ipynb)
8. [F-16 project input](notebooks/08_f16_project_input.ipynb)
9. [T-38 project input](notebooks/09_t38_project_input.ipynb)
10. [Project stability and pairings](notebooks/10_project_pairings.ipynb)
11. [Drag polars and performance](notebooks/11_drag_polars_and_performance.ipynb)
12. [Project performance calculations](notebooks/12_project_performance.ipynb)

Exercises and their instructions are in [exercises/](exercises/README.md).
The [aircraft input template](templates/new_aircraft.py) and the guided
worksheet in notebook 05 support your own aircraft data.

The five student exercises contain starter code and use the simulator's built-in checker.

## Benchmarks

The stored benchmark cases run in the notebooks with the Python dependencies
above. To regenerate independent JSBSim comparisons, install the optional
dependency with `python -m pip install -e ".[notebooks,benchmarks]"` and follow
the [reference manual](REFERENCE.md).

## Attribution

The MATLAB original is copyright Robert F. Stengel, as described in the
[reference manual](REFERENCE.md). Existing notices are retained in the Python
sources and in the bundled JSBSim model source XML and JSON provenance.
