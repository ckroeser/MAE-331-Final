"""FLIGHTv2 -- a Python port of Robert F. Stengel's FLIGHTv2.m.

Nonlinear six-degree-of-freedom aircraft simulation, with trim and linear-model
options, from the supplement to *Flight Dynamics*, Second Edition (Princeton
University Press).  The MATLAB original is Copyright 2023 by Robert F. Stengel,
All rights reserved; this port follows its structure, naming and numerics.

Typical use::

    from flightv2 import Config, run, make_plots

    cfg = Config(ACtype="BusinJetM", ALTITUDE=3050, VELOCITY=0.3, LINEAR=1)
    res = run(cfg)
    make_plots(res)

No explicit or implicit warranties are made regarding the accuracy or
correctness of the computer code.  The twelfth-order mathematical models are
motivated by actual aircraft but should not be construed as accurate
representations of any particular aircraft.
"""

from .aero import AeroOut, aero_model, alpha_model, mach_model
from .aircraft_input import AircraftDraft, aircraft_wizard, load_aircraft
from .project import load_project, select_project, project_root
from .jsbsim_data import level_flight_config
from .analysis import (
    ModeEstimate,
    damped_mode_by_fit,
    damped_mode_from_peaks,
    first_order_time_constant,
)
from .atmosphere import AtmosState, atmos
from .equations_of_motion import SimState, eom, eomq, event, lin_model, trim_cost
from .flight import Config, Result, run
from .matlab import cubic_fit, esort, interp1, num2str, numjac
from .modelbuild_jt import (
    JetTrainerGeometry,
    MachFunctions,
    build_jet_trainer,
    jet_train_a,
    jet_train_m,
    jet_trainer_geometry,
    mach_sim_fcn_jt,
)
from .handbook import DragPolar
from .mb339 import (
    MB339Geometry,
    build_mb339,
    drag_polar,
    fit_drag_polar,
    mb339_geometry,
    mb339_model,
)
from .models import AC_TYPES, TABLE_TYPES, ModelData, busin_jet_a, busin_jet_m, load_model
from .natfreq import Mode, NamedMode, classify_modes, nat_freq
from .plots import make_plots
from .rotation import dcm, rmq, wind_field
from .teaching import check, fly, reference_state, summary, using
from .validate import Finding, ValidationReport, validate_model

__version__ = "1.0.0"

__all__ = [
    "AircraftDraft",
    "aircraft_wizard",
    "load_aircraft",
    "load_project",
    "select_project",
    "project_root",
    "level_flight_config",
    "AC_TYPES",
    "TABLE_TYPES",
    "aero_model",
    "AeroOut",
    "alpha_model",
    "atmos",
    "AtmosState",
    "build_jet_trainer",
    "build_mb339",
    "busin_jet_a",
    "busin_jet_m",
    "check",
    "classify_modes",
    "Config",
    "cubic_fit",
    "damped_mode_by_fit",
    "damped_mode_from_peaks",
    "dcm",
    "drag_polar",
    "DragPolar",
    "eom",
    "eomq",
    "esort",
    "event",
    "Finding",
    "first_order_time_constant",
    "fit_drag_polar",
    "fly",
    "interp1",
    "jet_train_a",
    "jet_train_m",
    "jet_trainer_geometry",
    "JetTrainerGeometry",
    "lin_model",
    "load_model",
    "mach_model",
    "mach_sim_fcn_jt",
    "MachFunctions",
    "make_plots",
    "mb339_geometry",
    "mb339_model",
    "MB339Geometry",
    "Mode",
    "ModeEstimate",
    "ModelData",
    "NamedMode",
    "nat_freq",
    "num2str",
    "numjac",
    "reference_state",
    "Result",
    "rmq",
    "run",
    "SimState",
    "summary",
    "trim_cost",
    "using",
    "validate_model",
    "ValidationReport",
    "wind_field",
]
