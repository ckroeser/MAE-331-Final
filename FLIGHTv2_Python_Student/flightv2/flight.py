"""FLIGHTv2.m -- 6-DOF trim, linear model, and flight-path simulation.

Port of FLIGHTv2.m, VERSION 2 (Copyright 2023 by Robert F. Stengel).

The MATLAB original is a script: you edit the user-input chapters at the top and
re-run it.  Here those inputs are the fields of :class:`Config`, and running the
program is :func:`run`, which returns a :class:`Result` instead of leaving
variables in a workspace.  The chapter numbering of the original is kept in the
comments and in the printed transcript so the two can be read side by side.

The three primary features are unchanged:

* **Trim** for steady, level flight by minimising a quadratic cost in axial,
  normal and pitch acceleration over stabilator, throttle and pitch angle,
  using the downhill simplex algorithm.
* **Linearisation** to the twelfth-order LTI model ``dx/dt = F x + G u`` from a
  numerical Jacobian at the equilibrium condition.
* **Simulation** of the nonlinear equations of motion, with the rotation matrix
  formed either from Euler angles or from the quaternion.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

from .atmosphere import atmos
from .equations_of_motion import SimState, eom, eomq, event, lin_model, trim_cost
from .matlab import num2str, numjac, pchip1
from .models import ModelData, load_model
from .natfreq import Mode, nat_freq
from .rotation import dcm, wind_field, euler_to_quaternion

__all__ = ["Config", "Result", "run", "D2R", "R2D"]

# ======================================================================
# 1.  CONVERSION FACTORS
#     ==================
D2R = np.pi / 180.0  # Degrees to radians
R2D = 180.0 / np.pi  # Radians to degrees
FT2M = 0.3048  # Feet to meters
M2FT = 1.0 / FT2M  # Meters to feet
NM2FT = 6076.1  # Nautical miles to feet
KT2MS = 0.5144  # Knots to meters/second
MS2KT = 1.0 / KT2MS  # Meters/second to knots
KT2MPH = 1.0578  # Knots to miles/hour
MPH2KT = 1.0 / KT2MPH  # Miles/hour to knots
KT2KMPH = 1.852  # Knots to kilometers/hour
KMPH2KT = 1.0 / KT2KMPH  # Kilometers/hour to knots

GRAVITY = 9.80665  # m/s^2
DENS_SL = 1.225  # Density at sea level, kg/m^3


# ======================================================================
# 2.  USER INPUTS
#     ===========
@dataclass
class Config:
    """Every user input from the chapters at the top of FLIGHTv2.m.

    Defaults use a 1-deg trailing-edge-up elevator step from trimmed level
    flight in the MB-339 at 3050 m and Mach 0.3. The audited trainer loading
    is statically unstable and is retained as an explicit study case.

    **Two pitch controls.** The control vector carries an elevator (``u[0]``,
    set by :attr:`dE`) and a stabilator (``u[6]``, set by :attr:`dS`), and they
    have different jobs:

    * the **stabilator trims** -- it is one of the three unknowns the trim
      search solves for, alongside throttle and pitch angle, so :attr:`dS` is
      overwritten whenever ``TRIM = 1``;
    * the **elevator manoeuvres** -- trim leaves it alone, which is why the
      test input ``delu[0]`` goes there.

    That mirrors an aircraft with a trimmable horizontal stabiliser: the slow,
    powerful surface holds the condition and the fast, lighter one flies it.
    Aerodynamically the two are the same kind of thing here -- each has its own
    ``CLdE``/``CmdE`` and ``CLdS``/``CmdS`` tables, and in every shipped model
    the stabilator tables are a fixed multiple of the elevator's, so the two
    are interchangeable up to that gain. See :mod:`flightv2.models` for the
    multiple each aircraft uses.
    """

    # --- Aircraft type ---------------------------------------------------
    #: 'BusinJetA', 'BusinJetM', 'JetTrainA' or 'JetTrainM'; the trailing
    #: letter selects the alpha-dependent or Mach-dependent model.
    ACtype: str = "MB339"

    # --- Nominal altitude and airspeed -----------------------------------
    ALTunit: str = "m"  # 'm' (meters) or 'f' (feet)
    #: 'TASm', 'TASf', 'IASm', 'KIAS' or 'Mach'
    Vunit: str = "Mach"
    ALTITUDE: float = 3050.0  # m OR ft
    VELOCITY: float = 0.3  # m/s, ft/s, kt, OR Mach

    # --- 2A. Analysis flags (1 = ON, 0 = OFF) ----------------------------
    TRIM: int = 1  # Compute trimmed initial condition
    LINEAR: int = 0  # Compute the LTI model (F and G)
    SIMUL: int = 1  # Simulate the nonlinear flight path
    ti: float = 0.0  # Initial time for simulation, s
    tf: float = 30.0  # Final time for simulation, s
    FIX: int = 0  # Resample the output at a fixed interval
    delt: float = 0.1  # Sampling interval, s
    CONHIS: int = 1  # Use the stored control history

    # --- Rotation matrix -------------------------------------------------
    RM: str = "Euler"  # 'Euler' or 'Quate'

    # --- 2E. Additional initial conditions -------------------------------
    alpha: float = 0.0  # Angle of attack, deg (overridden if TRIM = 1)
    beta: float = 0.0  # Sideslip angle, deg (overridden if TRIM = 1)
    dA: float = 0.0  # Aileron angle, deg
    dAS: float = 0.0  # Asymmetric spoiler angle, deg
    #: Elevator angle, deg. The manoeuvre control: trim does NOT touch it, so
    #: whatever you set here is flown. (FLIGHTv2.m marks this "overridden if
    #: TRIM = 1", which is the wrong way round -- trim solves for the
    #: stabilator. Corrected here; the behaviour is unchanged.)
    dE: float = 0.0
    dR: float = 0.0  # Rudder angle, deg
    dF: float = 0.0  # Flap angle, deg
    #: Stabilator setting, deg. The trim device: replaced by the trim solution
    #: when TRIM = 1, so setting it only has an effect with TRIM = 0.
    dS: float = 0.0
    dT: float = 0.0  # Throttle setting, fraction (overridden if TRIM = 1)
    hdot: float = 0.0  # Altitude rate, m/s (overridden if TRIM = 1)
    p: float = 0.0  # Body-axis roll rate, deg/s
    q: float = 0.0  # Body-axis pitch rate, deg/s
    r: float = 0.0  # Body-axis yaw rate, deg/s
    phi: float = 0.0  # Body roll angle WRT Earth, deg
    psi: float = 0.0  # Body yaw angle WRT Earth, deg
    theta: float | None = None  # Body pitch angle, deg; None means = alpha
    xe: float = 0.0  # Initial longitudinal position, m
    ye: float = 0.0  # Initial lateral position, m

    # --- 2F. Test inputs at the initial condition ------------------------
    #: Control perturbation [dE, dA, dR, dT, dAS, dF, dS], rad or fraction.
    delu: np.ndarray = field(
        default_factory=lambda: np.array([-1 * D2R, 0, 0, 0, 0, 0, 0], dtype=float)
    )
    #: State perturbation [du dv dw, dx dy dz, dp dq dr, dPhi dTheta dPsi].
    delx: np.ndarray = field(default_factory=lambda: np.zeros(12))

    # --- 2G. Control perturbation history --------------------------------
    #: One row per time in :attr:`tuHis`, one column per control effector.
    deluHis: np.ndarray = field(default_factory=lambda: np.zeros((4, 7)))
    #: Times for the rows of :attr:`deluHis`, s. ``None`` means ``[0, 1, 2, tf]``.
    tuHis: np.ndarray | None = None

    # --- Numerical options (no MATLAB counterpart) ------------------------
    #: Integrator relative and absolute tolerance (odeset in the original).
    rtol: float = 1e-10
    atol: float = 1e-10
    max_step: float = np.inf  # Optional integration step bound, seconds
    #: Output points per integrator step, matching ode45's default Refine = 4.
    refine: int = 4
    #: 'forward' matches MATLAB numjac; 'central' is more accurate.
    jacobian_method: str = "forward"
    #: Write FmodelFile.mat, GmodelFile.mat and FixedIntervalOutput.mat.
    save_files: bool = False
    save_dir: Path = field(default_factory=Path.cwd)

    def resolved_tuHis(self) -> np.ndarray:
        """The control-history time vector, defaulting to ``[0, 1, 2, tf]``."""
        if self.tuHis is None:
            start = min(0.0, self.ti)
            if self.tf > start + 2.0:
                return np.array([start, start+1.0, start+2.0, self.tf])
            return np.linspace(start, self.tf, 4)
        return np.asarray(self.tuHis, dtype=float).ravel()

    def resolved_theta(self) -> float:
        """Initial pitch angle, deg; equal to alpha unless set explicitly."""
        return self.alpha if self.theta is None else self.theta


@dataclass
class Result:
    """Everything FLIGHTv2.m leaves in the workspace, gathered in one object."""

    config: Config
    md: ModelData

    # Flight condition
    hm: float  # Altitude, m
    hft: float  # Altitude, ft
    airDens: float
    airPres: float
    temp: float
    soundSpeed: float
    V: float  # True airspeed, m/s
    TASms: float
    TASfps: float
    IASms: float
    IASkt: float
    Mach: float
    qBar: float
    gamma: float  # Initial vertical flight path angle, deg

    # 4. Trim
    OptParam: np.ndarray | None = None  # [dS rad, dT fraction, theta rad]
    J: float | None = None  # Trim cost at the solution
    ExitFlag: int | None = None
    TrimHist: np.ndarray | None = None  # 4 x iterations
    TrimStabDeg: float | None = None
    TrimThrusPer: float | None = None
    TrimPitchDeg: float | None = None
    TrimAlphaDeg: float | None = None

    # 5. LTI model
    Fmodel: np.ndarray | None = None  # 12 x 12
    Gmodel: np.ndarray | None = None  # 12 x 7
    Lmodel: np.ndarray | None = None  # 12 x 3, body-axis air-relative gust columns
    modes: list[Mode] | None = None
    Eval: np.ndarray | None = None  # Eigenvalues of Fmodel
    Evec: np.ndarray | None = None  # Eigenvectors of Fmodel

    # 6. Simulation
    u: np.ndarray | None = None  # Control vector flown, including delu
    xo: np.ndarray | None = None  # Initial state, including delx
    t: np.ndarray | None = None  # Time history, s
    x: np.ndarray | None = None  # State history, kHis x 12 (Euler angles)
    xQ: np.ndarray | None = None  # Quaternion state history, kHis x 13
    qMag: np.ndarray | None = None  # Quaternion magnitude, a numerical check
    kHis: int | None = None
    tOut: np.ndarray | None = None  # Fixed-interval time, if FIX = 1
    yOut: np.ndarray | None = None  # Fixed-interval state, if FIX = 1
    elapsed: float | None = None  # Integration wall time, s

    # 7. Derived histories, one entry per output point
    VAirRel: np.ndarray | None = None  # Air-relative speed, m/s
    MachHis: np.ndarray | None = None
    qbarHis: np.ndarray | None = None  # N/m^2
    AlphaDegHis: np.ndarray | None = None
    BetaDegHis: np.ndarray | None = None
    GammaDegHis: np.ndarray | None = None  # Vertical flight path angle
    XiDegHis: np.ndarray | None = None  # Heading angle
    nz: np.ndarray | None = None  # Normal load factor increment, g


def _flight_condition(cfg: Config):
    """Chapter 2C: altitude, atmosphere, and the airspeed/Mach conversions."""
    if cfg.ALTunit == "m":
        hm = cfg.ALTITUDE  # Altitude above sea level, m
        hft = hm * M2FT
    elif cfg.ALTunit == "f":
        # FLIGHTv2.m computes hm from hft one line before assigning hft, so this
        # branch reads an undefined variable there. Ordered correctly here.
        hft = cfg.ALTITUDE
        hm = hft * FT2M
    else:
        raise ValueError(f"ALTunit must be 'm' or 'f', got {cfg.ALTunit!r}")

    # Atmospheric conditions at the initial altitude (US Standard Atmosphere, 1976)
    airDens, airPres, temp, soundSpeed = atmos(hm)
    DensRatio = airDens / DENS_SL

    # Note: MATLAB computes TASfps with ft2m rather than m2ft in the 'IASm' and
    # 'KIAS' branches. TASfps is display-only, and is computed correctly here.
    if cfg.Vunit == "TASm":  # True airspeed (m/s)
        TASms = cfg.VELOCITY
        IASms = TASms * np.sqrt(DensRatio)
    elif cfg.Vunit == "TASf":  # True airspeed (ft/s)
        TASms = cfg.VELOCITY * FT2M
        IASms = TASms * np.sqrt(DensRatio)
    elif cfg.Vunit == "IASm":  # Indicated airspeed (m/s)
        IASms = cfg.VELOCITY
        TASms = IASms / np.sqrt(DensRatio)
    elif cfg.Vunit == "KIAS":  # Indicated airspeed (kt)
        IASms = cfg.VELOCITY * KT2MS
        TASms = IASms / np.sqrt(DensRatio)
    elif cfg.Vunit == "Mach":  # Mach number
        TASms = cfg.VELOCITY * soundSpeed
        IASms = TASms * np.sqrt(DensRatio)
    else:
        raise ValueError(
            f"Vunit must be one of 'TASm', 'TASf', 'IASm', 'KIAS', 'Mach', "
            f"got {cfg.Vunit!r}"
        )

    TASfps = TASms * M2FT
    IASkt = IASms * MS2KT
    Mach = TASms / soundSpeed

    V = TASms  # True airspeed, m/s
    qBar = 0.5 * airDens * TASms**2  # Dynamic pressure, N/m^2

    return dict(
        hm=hm,
        hft=hft,
        airDens=airDens,
        airPres=airPres,
        temp=temp,
        soundSpeed=soundSpeed,
        TASms=TASms,
        TASfps=TASfps,
        IASms=IASms,
        IASkt=IASkt,
        Mach=Mach,
        V=V,
        qBar=qBar,
    )


def _print_inputs(cfg: Config, md: ModelData, fc: dict, gamma: float) -> None:
    """The display block that closes the user-input chapters."""
    print("  ")
    print("** ===========================================================**")
    print("** FLIGHT.m, VERSION 2, 6-DOF FLIGHT Simulation, OUTPUT **")
    print("** ==================================================== **")
    print(" ")
    print("==================================")
    print("  ")
    print("2.    USER INPUTS")
    print("      ===========")
    print(f"      ACtype      = {cfg.ACtype}")
    print("  ")
    print(f"      ALTITUDE    = {num2str(cfg.ALTITUDE)}")
    print(f"      VELOCITY    = {num2str(cfg.VELOCITY)}")
    print("  ")
    print(f"      MODEL = {md.MODEL}")
    print("  ")
    print(f"      Initial Flight Path Angle = {num2str(gamma)} deg")
    print("  ")
    print("2A.   ANALYSIS FLAGS (1 = ON, 0 = OFF)")
    print("      --------------")
    print(
        f"      TRIM =  {cfg.TRIM}   LINEAR = {cfg.LINEAR}  SIMUL = {cfg.SIMUL},"
    )
    print(f"      FIX = {cfg.FIX}     CONHIS = {cfg.CONHIS}")
    print("  ")
    print("2B.   MODEL and FLIGHT CONDITION SELECTION FLAGS")
    print("      ==========================================")
    print(f"      Simulation STATIC MARGIN = {num2str(md.SMsim)} % mac")
    print(f"      ALTunit = {cfg.ALTunit}, Vunit = {cfg.Vunit}, RM = {cfg.RM}")
    print("  ")
    print("2C.   NOMINAL ALTITUDE and ATMOSPHERIC CONDITIONS")
    print("      ===========================================")
    print(f"      Altitude = {num2str(fc['hft'])} ft   = {num2str(fc['hm'])} m")
    print(
        f"      Air Density     = {num2str(fc['airDens'])} kg/m^3,   "
        f"Air Pressure = {num2str(fc['airPres'])} N/m^2"
    )
    print(
        f"      Air Temperature = {num2str(fc['temp'])} K,         "
        f"Sound Speed  = {num2str(fc['soundSpeed'])} m/s"
    )
    print("  ")
    print("      NOMINAL VELOCITY and MACH NUMBER")
    print("      ================================")
    print(
        f"      Indicated Airspeed = {num2str(fc['IASkt'])} kt, "
        f"= {num2str(fc['IASms'])} m/s"
    )
    print(
        f"      True Airspeed = {num2str(fc['TASfps'])} ft/s, "
        f"= {num2str(fc['TASms'])} m/s"
    )
    print(f"      Mach Number = {num2str(fc['Mach'])}")
    print(f"      Dynamic Pressure = {num2str(fc['qBar'])} N/m^2")
    print("  ")
    print("2D.   INITIAL and FINAL TIMES for Simulation")
    print("      ======================================")
    print(
        f"      Initial Time = {num2str(cfg.ti)} s, "
        f"Final Time   = {num2str(cfg.tf)} s"
    )
    print("  ")
    print("2E.   ADDITIONAL INITIAL CONDITIONS")
    print("      =============================")
    print(
        f"      alpha = {num2str(cfg.alpha)} deg, beta = {num2str(cfg.beta)} deg "
        "(Overridden if TRIM = 1)"
    )
    print(f"      dA    = {num2str(cfg.dA)} deg, dAS = {num2str(cfg.dAS)} deg")
    print(
        f"      dE    = {num2str(cfg.dE)} deg, dR = {num2str(cfg.dR)} deg, "
        f"dF    = {num2str(cfg.dF)} deg "
    )
    print(
        f"      dS    = {num2str(cfg.dS)} deg, dT = {num2str(cfg.dT)} x 100% "
        "(Overridden if TRIM = 1)"
    )
    print(f"      hdot  = {num2str(cfg.hdot)} m/s")
    print(
        f"      p     = {num2str(cfg.p)} deg/s, q = {num2str(cfg.q)} deg/s, "
        f"r = {num2str(cfg.r)} deg/s"
    )
    print(
        f"      theta = {num2str(cfg.resolved_theta())} deg (Overridden if TRIM = 1)"
    )
    print(f"      phi   = {num2str(cfg.phi)} deg, psi = {num2str(cfg.psi)} deg")
    print(
        f"      xe    = {num2str(cfg.xe)} m, ye = {num2str(cfg.ye)} m, "
        f"ze = {num2str(-fc['hm'])} m"
    )
    print(" ")
    print("2F.   TEST INPUTS at INITIAL CONDITION")
    print("      ===============================================")
    print("      Initial CONTROL Vector Perturbation")
    print("      -----------------------------------")
    delu = np.asarray(cfg.delu, dtype=float)
    print(
        f"      Elevator   = {num2str(delu[0])} rad, Aileron = {num2str(delu[1])} rad,"
        f" Rudder = {num2str(delu[2])} rad"
    )
    print(
        f"      Throttle   = {num2str(delu[3])} x 100%, "
        f"Asym Spoiler = {num2str(delu[4])} rad, Flap = {num2str(delu[5])} rad"
    )
    print(f"      Stabilator = {num2str(delu[6])} rad")
    print("  ")
    print("      Initial STATE Vector Perturbation")
    print("      ---------------------------------")
    delx = np.asarray(cfg.delx, dtype=float)
    print(
        f"      u   = {num2str(delx[0])} m/s, v = {num2str(delx[1])} m/s, "
        f"w = {num2str(delx[2])} m/s"
    )
    print(
        f"      x   = {num2str(delx[3])} m, y = {num2str(delx[4])} m, "
        f"z = {num2str(delx[5])} m"
    )
    print(
        f"      p   = {num2str(delx[6])} rad/s, q = {num2str(delx[7])} rad/s, "
        f"r = {num2str(delx[8])} rad/s"
    )
    print(
        f"      Phi = {num2str(delx[9])} rad, Theta = {num2str(delx[10])} rad, "
        f"Psi = {num2str(delx[11])} rad"
    )
    print("  ")
    print("2G.   CONTROL PERTURBATION HISTORY, Test Inputs")
    print("      ========================================")
    print("      Columns:  Elements of the control vector")
    print("      Rows:     Value at time, t0, t1, ...")
    print("deluHis =")
    print(np.asarray(cfg.deluHis, dtype=float))
    print("Time, sec: t0, t1, t2, ...")
    print("tuHis =")
    print(cfg.resolved_tuHis())


def _print_vectors(label: str, u: np.ndarray, x: np.ndarray, indent: str = "      ") -> None:
    """Print a control/state vector pair the way the original does."""
    print(f"{indent}CONTROL VECTOR" if label == "trim" else f"{indent}Control Vector")
    print(f"{indent}--------------")
    print(
        f"{indent}Elevator   = {num2str(u[0])} rad, Aileron = {num2str(u[1])} rad, "
        f"Rudder = {num2str(u[2])} rad"
    )
    print(
        f"{indent}Throttle   = {num2str(u[3])} x 100%, "
        f"Asym Spoiler = {num2str(u[4])} rad, Flap = {num2str(u[5])} rad"
    )
    print(f"{indent}Stabilator = {num2str(u[6])} rad")
    print("  ")
    print(f"{indent}STATE VECTOR" if label == "trim" else f"{indent}State Vector")
    print(f"{indent}------------")
    print(
        f"{indent}u   = {num2str(x[0])} m/s, v = {num2str(x[1])} m/s, "
        f"w = {num2str(x[2])} m/s"
    )
    print(f"{indent}x   = {num2str(x[3])} m, y = {num2str(x[4])} m, z = {num2str(x[5])} m")
    print(
        f"{indent}p   = {num2str(x[6])} rad/s, q = {num2str(x[7])} rad/s, "
        f"r = {num2str(x[8])} rad/s"
    )
    print(
        f"{indent}phi = {num2str(x[9])} rad, theta = {num2str(x[10])} rad, "
        f"psi = {num2str(x[11])} rad"
    )


def _derived_histories(t: np.ndarray, x: np.ndarray, cfg: Config, st: SimState) -> dict:
    """Chapter 7: air-relative speed, Mach, qbar, aero angles, path angles, nz.

    Reproduces the post-processing loops at the end of FLIGHTv2.m, including its
    quadrant corrections for the heading angle.
    """
    kHis = len(t)

    windBody = np.empty((3, kHis))
    airDensHis = np.empty(kHis)
    soundSpeedHis = np.empty(kHis)
    for i in range(kHis):
        windBody[:, i] = wind_field(-x[i, 5], x[i, 9], x[i, 10], x[i, 11])
        airDens, _airPres, _temp, soundSpeed = atmos(-x[i, 5])
        airDensHis[i] = airDens
        soundSpeedHis[i] = soundSpeed

    vBody = x[:, 0:3].T
    vBodyAir = vBody + windBody

    VAirRel = np.empty(kHis)
    AlphaAR = np.empty(kHis)
    BetaAR = np.empty(kHis)
    GammaHis = np.empty(kHis)
    XiHis = np.empty(kHis)
    vEarth = np.empty((3, kHis))

    for i in range(kHis):
        vE = dcm(x[i, 9], x[i, 10], x[i, 11]).T @ vBody[:, i]
        vEarth[:, i] = vE
        VER = float(np.sqrt(vE @ vE))
        VAR = float(np.sqrt(vBodyAir[:, i] @ vBodyAir[:, i]))
        VARB = float(np.hypot(vBodyAir[0, i], vBodyAir[2, i]))

        if vBodyAir[0, i] >= 0:
            Alphar = np.arcsin(vBodyAir[2, i] / VARB)
        else:
            Alphar = np.pi - np.arcsin(vBodyAir[2, i] / VARB)
        AlphaAR[i] = Alphar
        BetaAR[i] = np.arcsin(vBodyAir[1, i] / VAR)

        Xir = np.arcsin(vE[1] / np.hypot(vE[0], vE[1]))
        if vE[0] <= 0 and vE[1] <= 0:
            Xir = -np.pi - Xir
        if vE[0] <= 0 and vE[1] >= 0:
            Xir = np.pi - Xir
        XiHis[i] = Xir
        GammaHis[i] = np.arcsin(-vE[2] / VER)
        VAirRel[i] = VAR

    # Force-based normal load: valid in bank/sideslip and at terminal endpoints.
    # Retain nz's historical sign convention, nz = -(normal_load - 1).
    from . import aero as aero_api
    nz = np.empty(kHis)
    for i in range(kHis):
        alpha = AlphaAR[i]
        coeff = aero_api.aero_model(x[i],st.total_control(t[i]),alpha,BetaAR[i],VAirRel[i],st.md)
        normal = (coeff.CD*np.sin(alpha)+coeff.CL*np.cos(alpha))*0.5*airDensHis[i]*VAirRel[i]**2*st.md.S/(st.md.mSim*GRAVITY)
        if st.md.reference is not None:
            xd = eom(t[i],x[i],st)
            gbz = GRAVITY*np.cos(x[i,9])*np.cos(x[i,10])
            normal = -(xd[2]-gbz-x[i,7]*x[i,0]+x[i,6]*x[i,1])/GRAVITY
        nz[i] = 1.0-normal

    return dict(
        VAirRel=VAirRel,
        MachHis=VAirRel / soundSpeedHis,
        qbarHis=0.5 * airDensHis * VAirRel * VAirRel,
        AlphaDegHis=R2D * AlphaAR,
        BetaDegHis=R2D * BetaAR,
        GammaDegHis=R2D * GammaHis,
        XiDegHis=R2D * XiHis,
        nz=nz,
    )


def _integrate(fun, cfg: Config, xo: np.ndarray, st: SimState):
    """Run ``solve_ivp`` the way ``ode45`` is configured in the original.

    ``Config.refine`` reproduces ode45's default output refinement, so the state
    history is reported four times per integrator step rather than once.
    """
    if st.CONHIS >= 1:
        knots = st.tuHis[(st.tuHis > cfg.ti) & (st.tuHis < cfg.tf)]
    else:
        knots = np.array([])
    boundaries = np.r_[cfg.ti, knots, cfg.tf]
    times, states = [], []
    initial = xo.copy()

    def checked_rhs(t, state):
        derivative = np.asarray(fun(t, state, st), dtype=float)
        if derivative.shape != state.shape or not np.isfinite(derivative).all():
            raise ValueError(f"Non-finite or invalid state derivative at t={t:g}; check aero/wind table bounds")
        return derivative

    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        sol = solve_ivp(checked_rhs, (start, stop), initial, method="RK45",
                        rtol=cfg.rtol, atol=cfg.atol, max_step=cfg.max_step,
                        events=event, dense_output=True)
        if not sol.success:
            raise RuntimeError(f"integration failed: {sol.message}")
        if cfg.refine > 1 and len(sol.t) > 1:
            segments = [np.linspace(a,b,cfg.refine+1)[:-1]
                        for a,b in zip(sol.t[:-1],sol.t[1:])]
            t = np.concatenate(segments+[sol.t[-1:]])
            x = sol.sol(t).T
        else:
            t,x = sol.t,sol.y.T
        # Adjacent integrations share a knot, but output must be strictly increasing.
        keep = slice(1,None) if times else slice(None)
        times.append(t[keep]); states.append(x[keep])
        initial = sol.y[:,-1]
        if sol.status == 1:
            break
    return np.concatenate(times), np.concatenate(states,axis=0)


def run(cfg: Config | None = None, verbose: bool = True, *, model: ModelData | None = None) -> Result:
    """Execute the FLIGHTv2 program for ``cfg`` and return the results.

    ``model=`` supplies a user-built ModelData directly, without a registry
    entry. The returned configuration carries that model's name.

    Follows the chapter order of FLIGHTv2.m: flight condition, state and control
    initialisation, trim, linearisation, simulation, then the derived histories
    the plots are drawn from.  Set ``verbose=False`` to suppress the transcript.
    """
    cfg = cfg or Config()
    md = model if model is not None else load_model(cfg.ACtype)
    if model is not None and cfg.ACtype != model.ACtype:
        from dataclasses import replace
        cfg = replace(cfg, ACtype=model.ACtype)
    if cfg.SIMUL and not (np.isfinite([cfg.ti,cfg.tf]).all() and cfg.tf > cfg.ti):
        raise ValueError("Simulation requires finite ti < tf")
    if cfg.FIX and (not np.isfinite(cfg.delt) or cfg.delt <= 0):
        raise ValueError("delt must be finite and positive")
    if cfg.TRIM and any(abs(v)>1e-12 for v in (cfg.phi,cfg.p,cfg.q,cfg.r,cfg.dA,cfg.dR,cfg.dAS)):
        raise ValueError("Level trim requires zero bank, rates and lateral controls; apply disturbances with delx/delu")

    # ------------------------------------------------------------------
    # 2C. Nominal altitude, airspeed, Mach number
    fc = _flight_condition(cfg)
    hm, V = fc["hm"], fc["V"]
    if md.reference is not None:
        ref = md.reference
        if abs(hm-ref.altitude) > 1e-6 or abs(V-ref.speed) > 1e-6:
            raise ValueError(f"{md.ACtype} is a local derivative model at "
                             f"h={ref.altitude:g} m, TAS={ref.speed:g} m/s. "
                             "Use reference_config() from flightv2.reference_aircraft.")
    ze = -hm  # Initial vertical position, m (h: + up, z: + down)

    if not np.isfinite(V) or V <= 0:
        raise ValueError("True airspeed must be finite and positive")
    if abs(cfg.hdot) >= V:
        raise ValueError("abs(hdot) must be smaller than true airspeed")
    # Level trim overrides hdot; an untrimmed initialization honors it.
    gamma = 0.0 if cfg.TRIM else R2D*np.arcsin(cfg.hdot/V)

    if verbose:
        _print_inputs(cfg, md, fc, gamma)

    # ------------------------------------------------------------------
    # 3.  MODEL SELECTION, STATE VECTOR and CONTROL INITIALIZATION
    if verbose:
        print("  ")
        print("3.    MODEL SELECTION, STATE VECTOR and CONTROL INITIALIZATION")
        print("      ========================================================")

    phir = cfg.phi * D2R
    thetar = ((cfg.alpha+gamma) if cfg.theta is None else cfg.theta) * D2R
    psir = cfg.psi * D2R
    windb = wind_field(-ze, phir, thetar, psir)
    alphar = cfg.alpha * D2R
    betar = 0.0 if cfg.TRIM else cfg.beta * D2R

    x = np.array(
        [
            V * np.cos(alphar) * np.cos(betar) - windb[0],
            V * np.sin(betar) - windb[1],
            V * np.sin(alphar) * np.cos(betar) - windb[2],
            cfg.xe,
            cfg.ye,
            ze,
            cfg.p * D2R,
            cfg.q * D2R,
            cfg.r * D2R,
            phir,
            thetar,
            psir,
        ],
        dtype=float,
    )
    u = np.array(
        [
            cfg.dE * D2R,
            cfg.dA * D2R,
            cfg.dR * D2R,
            cfg.dT,
            cfg.dAS * D2R,
            cfg.dF * D2R,
            cfg.dS * D2R,
        ],
        dtype=float,
    )

    st = SimState(
        md=md,
        u=u,
        x=x,
        V=V,
        tuHis=cfg.resolved_tuHis(),
        deluHis=np.asarray(cfg.deluHis, dtype=float),
        CONHIS=cfg.CONHIS,
        RUNNING=0,
    )

    if cfg.CONHIS and cfg.SIMUL:
        knots, history = st.tuHis, st.deluHis
        if (knots.ndim != 1 or len(knots)<2 or not np.isfinite(knots).all()
            or not np.all(np.diff(knots)>0) or history.shape != (len(knots),7)
            or not np.isfinite(history).all() or knots[0]>cfg.ti or knots[-1]<cfg.tf):
            raise ValueError("Control history requires increasing finite times covering [ti,tf] and an (n,7) finite array")
    if cfg.TRIM:
        wind_e = dcm(phir,thetar,psir).T@windb
        if abs(wind_e[2]) > 1e-10:
            raise ValueError("Level trim with vertical wind is not supported; use TRIM=0")

    result = Result(config=cfg, md=md, gamma=gamma, **{
        k: fc[k] for k in
        ("hm", "hft", "airDens", "airPres", "temp", "soundSpeed", "V",
         "TASms", "TASfps", "IASms", "IASkt", "Mach", "qBar")
    })

    # ------------------------------------------------------------------
    # 4.  TRIM CALCULATION (for steady level flight at initial V and h)
    if verbose:
        print("  ")
        print("4.    TRIM CALCULATION, Level Flight at Initial (V, h)")
        print("      ================================================")

    if cfg.TRIM >= 1:
        if verbose:
            print(f"      {md.trim_label.capitalize()}, Throttle, and Pitch Angle")
            print("      -------------------------------------")

        # Arbitrary starting values for the trim iteration
        InitParam = np.array([-0.1, 0.4, 0.01])
        if verbose:
            print("InitParam =")
            print(InitParam)

        st.TrimHist = []
        # Downhill simplex, matching fminsearch's tolerances and iteration caps
        opt = minimize(
            trim_cost,
            InitParam,
            args=(st,),
            method="Nelder-Mead",
            options=dict(xatol=1e-6, fatol=1e-10, maxiter=600, maxfev=600),
        )
        OptParam = opt.x
        J = float(opt.fun)
        ExitFlag = 1 if opt.success else 0

        TrimHist = np.asarray(st.TrimHist, dtype=float).T  # 4 x iterations
        TrimStabDeg = R2D * OptParam[0]
        TrimThrusPer = 100 * OptParam[1]
        TrimPitchDeg = R2D * OptParam[2]
        TrimAlphaDeg = TrimPitchDeg - gamma

        if verbose:
            print(f"     Trim Cost = {num2str(J)}, Exit Flag = {ExitFlag}")
            print("      ==========TRIM VARIABLES==========")
            print(f"      {md.trim_label.capitalize()} = {num2str(TrimStabDeg)} deg")
            print(f"      Throttle        = {num2str(TrimThrusPer)} %")
            print(f"      Pitch Angle     = {num2str(TrimPitchDeg)} deg")
            print(f"      Angle of Attack = {num2str(TrimAlphaDeg)} deg")
            print("      ==================================")
            print(" ")
            print("      TRIMMED INITIAL CONTROL and STATE VECTORS")
            print("      =========================================")

        # Trim values inserted in the nominal control and state vectors
        # The optimizer's last evaluation need not be its returned optimum.
        trim_cost(OptParam, st)
        u, x = st.u.copy(), st.x.copy()
        st.u, st.x = u, x

        if verbose:
            _print_vectors("trim", u, x)

        result.OptParam = OptParam
        result.J = J
        result.ExitFlag = ExitFlag
        result.TrimHist = TrimHist
        result.TrimStabDeg = TrimStabDeg
        result.TrimThrusPer = TrimThrusPer
        result.TrimPitchDeg = TrimPitchDeg
        result.TrimAlphaDeg = TrimAlphaDeg

    # --------------------------------------------------------------
    # 5.  LTI stability-and-control derivatives at the trimmed condition
    #     Accept either the built-in trim or a supplied equilibrium (TRIM=0).
    if verbose and cfg.LINEAR >= 1:
        print("  ")
        print("5.    LTI Stability-and-Control Derivative Calculation")
        print("      ================================================")

    if cfg.LINEAR >= 1:
        if not cfg.TRIM:
            TrimAlphaDeg = R2D * np.arctan2(x[2], x[0])
        if verbose:
            print("      Save LINEAR, Time-Invariant (LTI) MODEL")
            print("      ---------------------------------------")

        thresh = np.full(19, 0.1)
        xj = np.concatenate([x, u])
        uTemp = st.u.copy()  # lin_model overwrites st.u; restore afterwards
        xdotj = lin_model(cfg.ti, xj, st)
        dFdX = numjac(
            lambda tt, yy: lin_model(tt, yy, st),
            cfg.ti,
            xj,
            xdotj,
            thresh,
            method=cfg.jacobian_method,
        )
        st.u = uTemp

        Fmodel = dFdX[0:12, 0:12]
        Gmodel = dFdX[0:12, 12:19]
        # Aerodynamic gust sensitivity at fixed inertial state. Remove the
        # transport/position terms present in derivatives w.r.t. body velocity.
        Lmodel = Fmodel[:, :3].copy()
        p,q,r = x[6:9]
        Lmodel[:3] -= np.array([[0,r,-q],[-r,0,p],[q,-p,0]])
        Lmodel[3:6] = 0.0
        if md.reference is not None:
            # Frozen local dimensional loads do not define gust sensitivity.
            Lmodel[:] = 0.0

        Eval, Evec = np.linalg.eig(Fmodel)

        if verbose:
            print("Fmodel =")
            print(Fmodel)
            print("Gmodel =")
            print(Gmodel)
            print("Lmodel =")
            print(Lmodel)
            print("      Eigenvalues,")
            print("      Natural Frequencies, Damping Ratios, and Real Roots")
            print("      ---------------------------------------------------")
        modes = nat_freq(Fmodel, verbose=verbose)
        if verbose:
            print("  ")
            print("Eval =")
            print(Eval)
            print("Evec =")
            print(Evec)

        result.Fmodel = Fmodel
        result.Gmodel = Gmodel
        result.Lmodel = Lmodel
        result.modes = modes
        result.Eval = Eval
        result.Evec = Evec

        if cfg.save_files:
            from scipy.io import savemat

            savemat(
                str(Path(cfg.save_dir) / "FmodelFile.mat"),
                dict(
                    Fmodel=Fmodel,
                    TASms=fc["TASms"],
                    hm=hm,
                    TrimAlphaDeg=TrimAlphaDeg,
                    MODEL=md.MODEL,
                ),
            )
            savemat(
                str(Path(cfg.save_dir) / "GmodelFile.mat"),
                dict(Gmodel=Gmodel, Lmodel=Lmodel),
            )

    # ------------------------------------------------------------------
    # 6.  Flight path simulation, with Euler or quaternion option
    if cfg.SIMUL >= 1:
        st.RUNNING = 1
        xo = st.x + np.asarray(cfg.delx, dtype=float)
        u = st.u + np.asarray(cfg.delu, dtype=float)
        st.u = u

        if verbose:
            print("6.    Flight Path Simulation")
            print("      ======================")
            print("      Trimmed Initial Control and State Vectors PLUS Test Inputs")
            print("      ----------------------------------------------------------")
            _print_vectors("sim", u, xo)
            print("  ")

        t0 = time.perf_counter()
        if cfg.RM == "Euler":
            # 6A. Trajectory calculation using Euler angles
            if verbose:
                print("6A.   Use Euler Angles to form Rotation Matrix")
                print("      ----------------------------------------")
            t, x_hist = _integrate(eom, cfg, xo, st)
            xQ = None
            qMag = None
        elif cfg.RM == "Quate":
            # 6B. Trajectory calculation using the quaternion
            if verbose:
                print("6B.   Use Quaternion to form Rotation Matrix")
                print("      --------------------------------------")
            # Initialize the quaternion from the initial Euler angles
            xoQ = np.concatenate([xo[:9], euler_to_quaternion(*xo[9:12])])

            t, xQ = _integrate(eomq, cfg, xoQ, st)

            q1s, q2s, q3s, q4s = xQ[:, 9], xQ[:, 10], xQ[:, 11], xQ[:, 12]
            # Equivalent Euler angles
            phiR = np.arctan2(2 * (q1s * q4s + q2s * q3s), 1 - 2 * (q1s**2 + q2s**2))
            thetaR = np.arcsin(np.clip(2 * (q2s * q4s - q1s * q3s), -1.0, 1.0))
            psiR = np.arctan2(2 * (q3s * q4s + q1s * q2s), 1 - 2 * (q2s**2 + q3s**2))
            qMag = np.sqrt(q1s**2 + q2s**2 + q3s**2 + q4s**2)
            x_hist = np.column_stack([xQ[:, 0:9], phiR, thetaR, psiR])
        else:
            raise ValueError(f"RM must be 'Euler' or 'Quate', got {cfg.RM!r}")
        elapsed = time.perf_counter() - t0

        kHis = len(t)
        if verbose:
            print(f"Elapsed time is {elapsed:.6f} seconds.")
            print(f"      # of Time Steps = {kHis}")
            print("  ")

        result.u = u
        result.xo = xo
        result.t = t
        result.x = x_hist
        result.xQ = xQ
        result.qMag = qMag
        result.kHis = kHis
        result.elapsed = elapsed

        # Fixed sampling rate output
        if cfg.FIX == 1:
            count = int(np.floor((t[-1]-t[0])/cfg.delt + 1e-10))
            tOut = t[0] + cfg.delt*np.arange(count+1)
            tOut = tOut[tOut <= t[-1]+1e-12]
            yOut = pchip1(t, x_hist, tOut)
            result.tOut = tOut
            result.yOut = yOut
            if cfg.save_files:
                from scipy.io import savemat

                savemat(
                    str(Path(cfg.save_dir) / "FixedIntervalOutput.mat"),
                    dict(tOut=tOut, yOut=yOut),
                )
            if verbose:
                print("Fixed Sampling Rate")
                print(" ")

        # --------------------------------------------------------------
        # 7.  Derived histories the plots are drawn from
        if verbose:
            print("7.    Control and State History Plots")
            print("      ===============================")
            print("  ")
        for key, value in _derived_histories(t, x_hist, cfg, st).items():
            setattr(result, key, value)

    if verbose:
        # 8.  NOMENCLATURE
        print("Euler: [u,v,w,x,y,z,p,q,r,phi,theta,psi]")
        print("Quaternion: [u,v,w,x,y,z,p,q,r,q1,q2,q3,q4]")
        print("[dE,dA,dR,dT,dAS,dF,dS]")
        print("  ")
        print(f"END of FLIGHT.m Computation,  {cfg.ACtype}")
        print("===========================")

    return result
