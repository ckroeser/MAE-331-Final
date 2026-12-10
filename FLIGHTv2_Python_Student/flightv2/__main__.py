"""Command-line front end: ``python -m flightv2``.

Exposes the user-input flags of FLIGHTv2.m as options, so a run can be
configured without editing source, the way you would in MATLAB.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .flight import D2R, Config, run
from .models import AC_TYPES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m flightv2",
        description="6-DOF trim, linear model, and flight path simulation "
        "(port of Stengel's FLIGHTv2.m).",
    )
    p.add_argument(
        "--actype",
        default="MB339",
        choices=sorted(AC_TYPES),
        help="aircraft type (default: %(default)s)",
    )
    p.add_argument("--new-aircraft", type=Path, metavar="JSON", help="guided aircraft entry; save/resume a JSON draft and exit")
    p.add_argument("--aircraft-file", type=Path, metavar="JSON", help="fly an aircraft built from your own JSON data")
    p.add_argument("--alt", type=float, default=3050.0, help="altitude (default: 3050)")
    p.add_argument(
        "--alt-unit", default="m", choices=["m", "f"], help="altitude unit"
    )
    p.add_argument("--vel", type=float, default=0.3, help="velocity (default: 0.3)")
    p.add_argument(
        "--vel-unit",
        default="Mach",
        choices=["TASm", "TASf", "IASm", "KIAS", "Mach"],
        help="velocity unit (default: %(default)s)",
    )
    p.add_argument("--ti", type=float, default=0.0, help="initial time, s")
    p.add_argument("--tf", type=float, default=30.0, help="final time, s")
    p.add_argument("--no-trim", action="store_true", help="skip the trim calculation")
    p.add_argument("--linear", action="store_true", help="compute the LTI model")
    p.add_argument("--no-simul", action="store_true", help="skip the simulation")
    p.add_argument(
        "--rm",
        default="Euler",
        choices=["Euler", "Quate"],
        help="rotation matrix source (default: %(default)s)",
    )
    p.add_argument(
        "--dde",
        type=float,
        default=-1.0,
        help="initial elevator perturbation, deg (default: %(default)s)",
    )
    p.add_argument(
        "--dda", type=float, default=0.0, help="initial aileron perturbation, deg"
    )
    p.add_argument(
        "--ddr", type=float, default=0.0, help="initial rudder perturbation, deg"
    )
    p.add_argument(
        "--fix", action="store_true", help="resample the output at a fixed interval"
    )
    p.add_argument("--delt", type=float, default=0.1, help="sampling interval, s")
    p.add_argument(
        "--jacobian",
        default="forward",
        choices=["forward", "central"],
        help="finite-difference scheme for the LTI model (default: %(default)s)",
    )
    p.add_argument(
        "--build-jt",
        action="store_true",
        help="run the ModelBuildJT handbook build and print its transcript, "
        "then exit without flying",
    )
    p.add_argument("--quiet", action="store_true", help="suppress the transcript")
    p.add_argument("--no-plots", action="store_true", help="do not draw the figures")
    p.add_argument(
        "--save-figs", type=Path, default=None, help="directory to write PNG figures to"
    )
    p.add_argument(
        "--save-mat",
        action="store_true",
        help="write FmodelFile.mat, GmodelFile.mat, FixedIntervalOutput.mat",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.new_aircraft is not None:
        from .aircraft_input import aircraft_wizard
        aircraft_wizard(args.new_aircraft)
        return 0
    model = None
    if args.aircraft_file is not None:
        from .aircraft_input import load_aircraft
        model = load_aircraft(args.aircraft_file)

    if args.build_jt:
        from .modelbuild_jt import build_jet_trainer, plot_tables

        build_jet_trainer(verbose=not args.quiet)
        if not args.no_plots or args.save_figs is not None:
            plot_tables(show=not args.no_plots, save_dir=args.save_figs)
        return 0

    delu = np.zeros(7)
    delu[0] = args.dde * D2R
    delu[1] = args.dda * D2R
    delu[2] = args.ddr * D2R

    cfg = Config(
        ACtype=args.actype,
        ALTunit=args.alt_unit,
        ALTITUDE=args.alt,
        Vunit=args.vel_unit,
        VELOCITY=args.vel,
        ti=args.ti,
        tf=args.tf,
        TRIM=0 if args.no_trim else 1,
        LINEAR=1 if args.linear else 0,
        SIMUL=0 if args.no_simul else 1,
        RM=args.rm,
        FIX=1 if args.fix else 0,
        delt=args.delt,
        delu=delu,
        jacobian_method=args.jacobian,
        save_files=args.save_mat,
    )

    res = run(cfg, verbose=not args.quiet, model=model)

    if not args.no_plots or args.save_figs is not None:
        from .plots import make_plots

        make_plots(res, show=not args.no_plots, save_dir=args.save_figs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
