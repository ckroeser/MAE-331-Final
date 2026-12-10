"""ModelBuildJT.m / MachSimFcnJT.m -- handbook model build for the jet trainer.

Ports of ModelBuildJT.m and MachSimFcnJT.m (Copyright 2023 by Robert F.
Stengel), the adjunct program described in *Flight Dynamics* Section B.4.

This is not part of the simulation: it is a one-shot build-up that estimates the
mass, inertia, aerodynamics and thrust of a generic supersonic jet trainer from
scaled three-view drawings and handbook methods, and writes the two table sets
that ``FLIGHTv2.m`` then loads. In MATLAB it saves ``AlphaModelData.mat`` and
``MachModelData.mat``; here :func:`build` returns the two
:class:`~flightv2.models.ModelData` objects directly, and ``load_model`` calls
it on demand.

Chapter structure of the original is preserved:

1. Conversion factors and constants
2. User inputs and derived parameters -- dimensions, powerplant, component
   masses and centres of mass/pressure, then aircraft mass and inertia
3. Incompressible aerodynamics -- alpha-dependent tables (``JetTrainA``)
4. Compressible aerodynamics -- Mach-dependent tables (``JetTrainM``)

Aerodynamic and inertial properties are estimated from three-view drawings
scaled by the wingspan ratio of the trainer to a reference aircraft; masses and
moments of inertia come from conventional analysis of simple geometric shapes
and the parallel-axis theorem. Static and dynamic coefficients follow the
handbook methods of Sections 2.4 and 3.4 of the book.

Audit corrections are recorded in :data:`CORRECTIONS`; remaining source
conventions are listed in :data:`FIDELITY_NOTES`. The corrected source loading
is unstable: trim convergence must not be interpreted as stable flight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .matlab import cubic_fit, interp1, num2str, num2str_vector
from .models import ModelData

__all__ = [
    "JetTrainerGeometry",
    "MachFunctions",
    "AlphaBuild",
    "jet_trainer_geometry",
    "mach_sim_fcn_jt",
    "build",
    "build_jet_trainer",
    "jet_train_a",
    "jet_train_m",
    "plot_tables",
    "ALPHA_TABLE",
    "MACH_TABLE",
    "FIDELITY_NOTES",
]

# ======================================================================
# 1.  CONVERSION FACTORS and CONSTANTS
#     ================================
D2R = np.pi / 180.0  # Radians to degrees
R2D = 180.0 / np.pi  # Degrees to radians
FT2M = 0.3048  # Feet to meters
M2FT = 1.0 / FT2M  # Meters to feet
NM2FT = 6076.1  # Nautical miles to feet
GO = 9.807  # Gravity constant, m/s^2 (ModelBuildJT's own value)
FUEL_DENS = 840.0  # JP-4, kg/m^3

#: Remaining source conventions retained for comparison.
FIDELITY_NOTES = (
    "MachSimFcnJT retains rounded geometry overrides by default; pass honor_mach_arguments=True to use the entered geometry.",
    "The MATLAB Mach-function scalar first return is retained in MachFunctions.Mach, alongside the actual Mtable.",
)

#: Corrections made after the November 2026 audit; these change model results.
CORRECTIONS = (
    "Engine mass moment restored in the c.g. calculation; original CMarb=-1 m is retained and gives an unstable aft loading.",
    "Fin moments and rate coupling derived from r cross F using c.g.-relative x and vertical z arms.",
    "Alpha drag tables include baseline induced drag once; runtime adds only the control/rate-induced increment.",
    "Pitch moments are dimensionless about the chosen c.g.; slopes per radian; no second static-margin term.",
    "CLq and Cmq follow local incidence increments per nondimensional pitch rate.",
    "Vertical-tail pitch inertia uses the vertical-tail dimensions and arm.",
    "Moment cubic join uses the incoming slope sign; flap moment does not repeat its effectiveness factor.",
    "Mach roll-yaw coupling sums all contributing components, and rudder side force is retained.",
)


# ======================================================================
# 2.  USER INPUTS and DERIVED PARAMETERS
#     ==================================
@dataclass(frozen=True)
class JetTrainerGeometry:
    """Chapter 2: dimensions, powerplant, masses, centres, inertia.

    Field names follow the MATLAB variables. Lengths are metres, areas square
    metres, masses kilograms, angles radians, and the x/y/z station convention
    is measured from the nose along the centreline, negative aft, with y
    positive right and z positive down.
    """

    # 2.A.i Given dimensions
    Length: float
    WingSpan: float
    Height: float
    EmptyMass: float
    MaxTOMass: float
    FuelMassMax: float

    # 2.A.iii Wing, from the reference drawing
    WSF: float  # Wingspan scale factor, m/mm
    WingRoot: float
    WingTip: float
    WingArea: float
    WingAR: float
    WingTR: float
    WingMAC: float
    WingLESweep: float
    WingQuarSweep: float
    WingHalfSweep: float
    WingDihedral: float

    # 2.A.iv Leading-edge extension
    LEXspan: float
    LEXroot: float
    LEXarea: float
    LEXAR: float
    LEXTR: float
    LEXmac: float
    LEXQuarSweep: float

    # 2.A.v/vi Tails
    HTspan: float
    HTarea: float
    HTAR: float
    HTR: float
    HTmac: float
    HTQuarSweep: float
    VTspan: float
    VTarea: float
    VTAR: float
    VTR: float
    VTmac: float
    VTQuarSweep: float

    # 2.A.vii Fuselage
    FusXSecArea: float
    FusMaxWidth: float
    FusMaxHeight: float
    Sfus: float  # Plan or side area
    Sbase: float  # Cross-sectional area

    # 2.B Powerplant
    EngineMass: float
    StaticThrust: float  # N

    # 2.C Component masses
    mStruc: float
    mFus: float
    mWing: float
    mHT: float
    mVT: float
    mCrew: float
    mPay: float
    mFuel: float
    mSim: float  # Total simulation mass, kg

    # 2.C.ii Centres of mass and pressure
    xCMac: float
    zCMac: float
    xCMsim: float
    zCMwing: float
    zCMvt: float
    yCMeng: float
    zCMeng: float
    xCPfus: float
    xCPwing: float
    xCPlex: float
    xCPht: float
    xCPvt: float
    xCPFusN: float

    # 2.D Derived lengths, areas and inertia
    S: float  # Reference area, m^2
    cBar: float  # Mean aerodynamic chord, m
    b: float  # Wing span, m
    lWing: float
    lFus: float
    lFusN: float
    lHT: float
    lVT: float
    lEng: float
    Splan: float
    Swet: float
    Ixx: float
    Iyy: float
    Izz: float
    Ixz: float

    # 2.D.iii Maximum control deflections, deg (tabulated, not enforced)
    dEmaxUp: float = -24.0
    dEmaxDown: float = 10.5
    dAmaxUp: float = -24.0
    dAmaxDown: float = 45.0
    dRmax: float = 30.0


def jet_trainer_geometry(
    CMarb: float = -1.0, mFuelExp: float = 0.0, verbose: bool = False
) -> JetTrainerGeometry:
    """Chapter 2 of ModelBuildJT.m -- everything up to the inertia matrix.

    Parameters
    ----------
    CMarb:
        Arbitrary centre-of-mass variation, m, added to the computed net c.m.
        to give the simulation c.m. The original uses -1 m.
    mFuelExp:
        Expended fuel, kg. The original uses 0, i.e. full tanks.
    """
    # 2.A.i JET TRAINER dimensions (given)
    Length = 14.15  # m
    WingSpan = 10.0  # m
    Height = 4.0  # m
    EmptyMass = 3250.0  # kg
    MaxTOMass = 5500.0  # Maximum takeoff mass, kg
    FuelMassMax = 2200.0  # kg, after the T-38

    # 2.A.ii Scale factor from the reference aircraft three-view.
    # Depends on the scaling of the reference drawing: the drawing's 83 mm
    # wingspan corresponds to the trainer's 10 m.
    WSF = WingSpan / 83.0  # m/mm

    # 2.A.iii WING, dimensions derived from the reference drawing
    WingRoot = WSF * 35.1
    WingTip = WSF * 11.0
    # Overwrites the 27.77 m^2 quoted above with the drawing-derived value
    WingArea = WingSpan * (WingRoot + WingTip) / 2
    WingAR = WingSpan**2 / WingArea
    WingTR = WingTip / WingRoot
    WTR = WingTR
    WingMAC = WingRoot * (2 / 3) * (1 + WTR + WTR**2) / (1 + WTR)
    WingLESweep = 26 * D2R
    WingQuarSweep = 22 * D2R
    WingHalfSweep = 18 * D2R
    WingDihedral = 0.0

    # 2.A.iv LEADING-EDGE EXTENSION (LEX)
    LEXspan = WSF * 26.0
    LEXroot = WSF * 39.0
    LEXtip = 0.0
    LEXarea = LEXspan * (LEXroot + LEXtip)  # note: no factor of 1/2
    LEXAR = LEXspan**2 / LEXarea
    LEXTR = LEXtip / LEXroot
    LTR = LEXTR
    LEXmac = LEXroot * (2 / 3) * (1 + LTR + LTR**2) / (1 + LTR)
    LEXQuarSweep = 59 * D2R

    # 2.A.v HORIZONTAL TAIL
    HTspan = WSF * 42.0
    HTroot = WSF * 34.0
    HTtip = WSF * 8.0
    HTarea = HTspan * (HTroot + HTtip) / 2
    HTAR = HTspan**2 / HTarea
    HTR = HTtip / HTroot
    HTmac = HTroot * (2 / 3) * (1 + HTR + HTR**2) / (1 + HTR)
    HTQuarSweep = 42 * D2R

    # 2.A.vi VERTICAL TAIL (one surface equivalent to the reference's two fins)
    VTspan = WSF * 20.0
    VTroot = WSF * 21.0
    VTtip = WSF * 7.0
    VTarea = 2 * VTspan * (VTroot + VTtip) / 2
    VTAR = VTspan**2 / VTarea
    VTR = VTtip / VTroot
    VTmac = VTroot * (2 / 3) * (1 + VTR + VTR**2) / (1 + VTR)
    VTQuarSweep = 40 * D2R

    # 2.A.vii FUSELAGE
    FusXSecArea = (WSF**2) * (10 * 17)
    FusForPlanArea = (WSF**2) * (24 * 6)
    FusAftPlanArea = (WSF**2) * (24 * 6)
    FusMaxWidth = WSF * 19.0
    FusMaxHeight = WSF * 12.0

    # 2.B AIRCRAFT POWERPLANT (General Electric F404 class)
    EngineMass = 1036.0  # kg
    MaxMilThrust = 48.9  # kN
    StaticThrust = 1000 * MaxMilThrust  # N; military power, no afterburner

    # 2.C.i COMPONENT MASSES
    mStruc = EmptyMass - EngineMass
    mFus = 0.4 * mStruc
    mWing = 0.3 * mStruc
    mHT = 0.15 * mStruc
    mVT = 0.15 * mStruc
    mCrew = 225.0  # Included in dry mass
    mPay = 0.0  # Included in dry mass

    # mPay appears twice in the original sum; it is zero, so the value stands.
    mDry = mFus + mWing + mPay + mHT + mVT + mCrew + mPay
    mDryTot = mDry + EngineMass
    FuelMassNet = FuelMassMax - mFuelExp
    mWetMax = mDryTot + FuelMassNet

    mFuelLeft = FuelMassNet / 3
    mFuelRight = FuelMassNet / 3
    mFuelFus = FuelMassNet / 3

    # 2.C.ii CENTRES OF MASS
    xCMfus, zCMfus = -Length / 2, 0.0
    xCMeng, yCMeng, zCMeng = -WSF * 92.0, 0.0, 0.0
    xCMwing, zCMwing = -WSF * 80.0, -WSF * 2.0
    yCMwingLeft = -WingSpan / 4
    yCMwingRight = -yCMwingLeft
    xCMht, zCMht = -WSF * 108.0, 0.0
    xCMvt, zCMvt = -WSF * 97.0, -WSF * 11.0
    xCMfuelWing, zCMfuelWing = xCMwing, zCMwing
    xCMfuelFus, zCMfuelFus = xCMwing, -WSF * 3.0
    xCMcrew, zCMcrew = -WSF * 33.0, -WSF * 4.0

    # AIRCRAFT: net centre of mass
    xCMac = (
        xCMfus * mFus
        + xCMeng * EngineMass
        + xCMwing * mWing
        + xCMht * mHT
        + xCMvt * mVT
        + xCMfuelWing * (mFuelLeft + mFuelRight)
        + xCMfuelFus * mFuelFus
        + xCMcrew * mCrew
    ) / mWetMax
    zCMac = (
        zCMfus * mFus
        + zCMeng * EngineMass
        + zCMwing * mWing
        + zCMht * mHT
        + zCMvt * mVT
        + zCMfuelWing * (mFuelLeft + mFuelRight)
        + zCMfuelFus * mFuelFus
        + zCMcrew * mCrew
    ) / mWetMax

    # 2.C.iii WING GEOMETRY, simulation symbols
    S = WingArea  # Reference area, m^2
    cBar = WingMAC  # Mean aerodynamic chord, m

    # 2.C.iv Centres of pressure from the nose, negative aft. These fixed
    # values supersede the drawing-derived estimates computed above.
    xCPfus = -7.075
    xCPwing = -9.24
    xCPlex = -5.24
    xCPht = -12.65
    xCPvt = -12.15

    # 2.D AIRCRAFT: mass and moments/products of inertia
    xCMsim = xCMac + CMarb  # Simulation centre of mass, m
    mSim = mWetMax  # Simulation total mass, kg
    mFuel = FuelMassNet
    lWing = xCMsim - xCPwing
    b = WingSpan

    # 2.D.i COMPONENT DIMENSIONS
    xCPFusN = -0.5 * Length  # Newtonian-regime fuselage centre of pressure, m
    lFus = xCMsim - xCPfus
    lFusN = xCMsim - xCPFusN
    Sfus = FusForPlanArea + FusAftPlanArea
    Sbase = FusXSecArea
    lHT = xCMsim - xCMht
    lVT = xCMsim - xCMvt
    lEng = xCMsim - xCMeng
    Splan = S + Sfus + HTarea  # Plan area of the airplane
    Swet = 2 * (Splan + Sfus + VTarea)  # Wetted area of the airplane

    # 2.D.ii MOMENTS AND PRODUCTS OF INERTIA (simple shapes + parallel axis).
    # Use each tail surface's own dimensions and c.g.-relative arm.
    Ixx = (1 / 12) * (
        (mWing + mFuel) * b**2 + mHT * HTspan**2 + mVT * VTspan**2
    ) + (
        0.25 * (mFus + mPay) * FusMaxWidth**2
        + EngineMass * yCMeng**2
        + mVT * zCMvt**2
    )
    Iyy = (1 / 12) * (
        (mFus + mPay) * Length**2 + (mWing + mFuel) * cBar**2 + mVT * VTmac**2
    ) + (EngineMass * lEng**2 + mHT * lHT**2 + mVT * lVT**2)
    Izz = (1 / 12) * (
        (mFus + mPay) * Length**2 + (mWing + mFuel) * b**2 + mHT * HTspan**2
    ) + (EngineMass * lEng**2 + mHT * lHT**2 + mVT * lVT**2)
    Ixz = mVT * lVT * zCMvt + EngineMass * lEng * zCMeng

    geom = JetTrainerGeometry(
        Length=Length,
        WingSpan=WingSpan,
        Height=Height,
        EmptyMass=EmptyMass,
        MaxTOMass=MaxTOMass,
        FuelMassMax=FuelMassMax,
        WSF=WSF,
        WingRoot=WingRoot,
        WingTip=WingTip,
        WingArea=WingArea,
        WingAR=WingAR,
        WingTR=WingTR,
        WingMAC=WingMAC,
        WingLESweep=WingLESweep,
        WingQuarSweep=WingQuarSweep,
        WingHalfSweep=WingHalfSweep,
        WingDihedral=WingDihedral,
        LEXspan=LEXspan,
        LEXroot=LEXroot,
        LEXarea=LEXarea,
        LEXAR=LEXAR,
        LEXTR=LEXTR,
        LEXmac=LEXmac,
        LEXQuarSweep=LEXQuarSweep,
        HTspan=HTspan,
        HTarea=HTarea,
        HTAR=HTAR,
        HTR=HTR,
        HTmac=HTmac,
        HTQuarSweep=HTQuarSweep,
        VTspan=VTspan,
        VTarea=VTarea,
        VTAR=VTAR,
        VTR=VTR,
        VTmac=VTmac,
        VTQuarSweep=VTQuarSweep,
        FusXSecArea=FusXSecArea,
        FusMaxWidth=FusMaxWidth,
        FusMaxHeight=FusMaxHeight,
        Sfus=Sfus,
        Sbase=Sbase,
        EngineMass=EngineMass,
        StaticThrust=StaticThrust,
        mStruc=mStruc,
        mFus=mFus,
        mWing=mWing,
        mHT=mHT,
        mVT=mVT,
        mCrew=mCrew,
        mPay=mPay,
        mFuel=mFuel,
        mSim=mSim,
        xCMac=xCMac,
        zCMac=zCMac,
        xCMsim=xCMsim,
        zCMwing=zCMwing,
        zCMvt=zCMvt,
        yCMeng=yCMeng,
        zCMeng=zCMeng,
        xCPfus=xCPfus,
        xCPwing=xCPwing,
        xCPlex=xCPlex,
        xCPht=xCPht,
        xCPvt=xCPvt,
        xCPFusN=xCPFusN,
        S=S,
        cBar=cBar,
        b=b,
        lWing=lWing,
        lFus=lFus,
        lFusN=lFusN,
        lHT=lHT,
        lVT=lVT,
        lEng=lEng,
        Splan=Splan,
        Swet=Swet,
        Ixx=Ixx,
        Iyy=Iyy,
        Izz=Izz,
        Ixz=Ixz,
    )

    if verbose:
        _print_geometry(geom, CMarb)
    return geom


def _print_geometry(g: JetTrainerGeometry, CMarb: float) -> None:
    """The Chapter 2 transcript."""
    print("=======================================================================")
    print("ModelBuildJT.m, OUTPUT")
    print("Geometric, Inertial, Aerodynamic, and Thrust Properties for Jet Trainer")
    print("=======================================================================")
    print(" ")
    print("1.  CONVERSION FACTORS and CONSTANTS")
    print("    ================================")
    print("  ")
    print("2.  USER INPUTS and DERIVED PARAMETERS")
    print("    ==================================")
    print("2.A. DIMENSIONS of AIRCRAFT")
    print("     ======================")
    print(
        f"     Length    = {num2str(g.Length)} m, Wingspan = {num2str(g.WingSpan)}"
        f" m, AspectRatio = {num2str(g.WingAR)}"
    )
    print(
        f"     WingArea  = {num2str(g.WingArea)} m^2, Height = {num2str(g.Height)} m"
    )
    print(
        f"     EmptyMass = {num2str(g.EmptyMass)} kg, MaxTOMass = "
        f"{num2str(g.MaxTOMass)} kg"
    )
    print("  ")
    print("     SCALE FACTOR for Conversion of Dimensions from Reference 3-View")
    print("     ---------------------------------------------------------------")
    print(f"     WingspanScaleFactor = {num2str(g.WSF)} m/mm")
    print("     -----")
    print(
        f"     WingRootChord      = {num2str(g.WingRoot)} m, WingTipChord = "
        f"{num2str(g.WingTip)} m, WingArea = {num2str(g.WingArea)} m^2"
    )
    print(
        f"     WingMAC  = {num2str(g.WingMAC)} m, WingAspectRatio = "
        f"{num2str(g.WingAR)}, WingTaperRatio = {num2str(g.WingTR)}"
    )
    print("  ")
    print(
        f"     LEXarea           = {num2str(g.LEXarea)} m^2, LEXmac = "
        f"{num2str(g.LEXmac)} m, LEXAspectRatio = {num2str(g.LEXAR)}"
    )
    print("  ")
    print(
        f"     HTarea           = {num2str(g.HTarea)} m^2, HTmac = "
        f"{num2str(g.HTmac)} m"
    )
    print(
        f"     HTAspectRatio    = {num2str(g.HTAR)}, HTTaperRatio = {num2str(g.HTR)}"
    )
    print(
        f"     VTarea           = {num2str(g.VTarea)} m^2, VTMAC = "
        f"{num2str(g.VTmac)} m"
    )
    print(
        f"     VTAspectRatio    = {num2str(g.VTAR)}, VTTaperRatio = {num2str(g.VTR)}"
    )
    print("  ")
    print("2.B. AIRCRAFT POWERPLANT")
    print("     ===================")
    print(
        f"     EngineMass     = {num2str(g.EngineMass)} kg, "
        f"MaxAvailThrust = {num2str(g.StaticThrust)} N"
    )
    print("  ")
    print("2.C. COMPONENTS: Masses, Ratios, Centers of Mass and Aerodynamic Pressure")
    print("     ====================================================================")
    print(" ")
    print("    i. MASSES")
    print(f"       mStruc    = {num2str(g.mStruc)} kg, including Crew")
    print(f"       mFus      = {num2str(g.mFus)} kg, mWing = {num2str(g.mWing)} kg")
    print(f"       mHT       = {num2str(g.mHT)} kg, mVT = {num2str(g.mVT)} kg")
    print(f"       mCrew     = {num2str(g.mCrew)} kg, mPay = {num2str(g.mPay)} kg")
    print("  ")
    print("       AIRCRAFT: NET Center of Mass")
    print(f"       xCMac = {num2str(g.xCMac)} m, zCM = {num2str(g.zCMac)} m")
    print("  ")
    print("  iii. WING GEOMETRY")
    print(
        f"       S             = {num2str(g.S)} m^2, WingTR = "
        f"{num2str(g.WingTR)}, cBar = {num2str(g.cBar)} m"
    )
    print(" ")
    print("2.D.  AIRCRAFT: Mass and Moments/Products of Inertia")
    print("      ==============================================")
    print("      ARBITRARY Center-of-Mass variation, CMarb, m")
    print(f"      CMarb     = {num2str(CMarb)}")
    print(f"      xCMsim    = {num2str(g.xCMsim)} m")
    print("  ")
    print(f"      lWing     = {num2str(g.lWing)} m, b = {num2str(g.b)} m")
    print("  ")
    print("      Component Centers of Pressure, m")
    print("      ================================")
    print(f"      xCPfus   = {num2str(g.xCPfus)}")
    print(f"      xCPwing  = {num2str(g.xCPwing)}")
    print(f"      xCPlex   = {num2str(g.xCPlex)}")
    print(f"      xCPht    = {num2str(g.xCPht)}")
    print(f"      xCPvt    = {num2str(g.xCPvt)}")
    print("   ")
    print(f"      lFus        = {num2str(g.lFus)} m, lFusN = {num2str(g.lFusN)} m")
    print(
        f"      FusMaxWidth = {num2str(g.FusMaxWidth)} m, Sfus = "
        f"{num2str(g.Sfus)} m^2, Sbase = {num2str(g.Sbase)} m^2"
    )
    print(f"      lHT    = {num2str(g.lHT)} m")
    print(f"      lVT = {num2str(g.lVT)} m, zCMvt = {num2str(g.zCMvt)} m")
    print(f"      lEng = {num2str(g.lEng)} m")
    print(f"      Splan  = {num2str(g.Splan)} m^2, Swet = {num2str(g.Swet)} m^2")
    print(
        f"      WingAR = {num2str(g.WingAR)}, HTAR = {num2str(g.HTAR)}, "
        f"VTAR = {num2str(g.VTAR)}"
    )
    print("  ")
    print(f"      Ixx = {num2str(g.Ixx)} kg-m^2, Iyy = {num2str(g.Iyy)} kg-m^2")
    print(f"      Izz = {num2str(g.Izz)} kg-m^2, Ixz = {num2str(g.Ixz)} kg-m^2")
    print("  ")
    print("  iii. MAXIMUM CONTROL DEFLECTIONS, deg, not enabled")
    print(
        f"       dEmaxUp = {num2str(g.dEmaxUp)}, dEmaxDown = {num2str(g.dEmaxDown)}"
        f" dAmaxUp = {num2str(g.dAmaxUp)} dAmaxDown = {num2str(g.dAmaxDown)}, "
        f"dRmax = {num2str(g.dRmax)}"
    )
    print("  ")
    print("    =======================================================")


# ======================================================================
#     MACH FUNCTIONS (MachSimFcnJT.m)
#     ==============================
class MachFunctions(NamedTuple):
    """Normalised compressibility factors versus Mach number.

    Prandtl-Glauert-Goethert similarity below the inflection Mach number, the
    Ackeret form above it, the modified Helmbold equation for sweep, and a cubic
    fit through the transonic gap matching values and slopes at both ends. Each
    factor is normalised to its incompressible value.
    """

    Mtable: np.ndarray  # Mach number
    FpTab: np.ndarray  # Fuselage (bare Prandtl factor)
    FwTab: np.ndarray  # Wing
    FhTab: np.ndarray  # Horizontal tail
    FvTab: np.ndarray  # Vertical tail
    #: The dense fit the table is sampled from, for plotting
    Mfit: np.ndarray = None
    FpFit: np.ndarray = None
    FwFit: np.ndarray = None
    FhFit: np.ndarray = None
    FvFit: np.ndarray = None


def _helmbold_sub(AR: float, sweep: float, mach: np.ndarray) -> np.ndarray:
    """Modified Helmbold factor, subsonic branch."""
    return 1.0 / (
        1.0 + np.sqrt(1.0 + ((AR / (2 * np.cos(sweep))) ** 2) * (1 - mach**2 * np.cos(sweep)))
    )


def _helmbold_sup(AR: float, sweep: float, mach: np.ndarray) -> np.ndarray:
    """Modified Helmbold factor, supersonic branch.

    The three surfaces are written with different bracket placements in
    MachSimFcnJT.m, but all three reduce to ``1/sqrt(...)`` -- the leading
    ``1 +`` is cancelled by the trailing ``- 1`` in every case.
    """
    return 1.0 / np.sqrt(
        1.0 + ((AR / (2 * np.cos(sweep))) ** 2) * (mach**2 * np.cos(sweep))
    )


#: Mach table shared by MachSimFcnJT.m and ModelBuildJT.m's Chapter 4.
MACH_TABLE = np.array(
    [
        0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.84, 0.86,
        0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 1, 1.02, 1.04, 1.06, 1.08, 1.1, 1.12,
        1.14, 1.16, 1.18, 1.2, 1.22, 1.24, 1.26, 1.3, 1.34, 1.38, 1.42, 1.46, 1.5,
    ],
    dtype=float,
)


def mach_sim_fcn_jt(
    WingAR: float = None,
    HTAR: float = None,
    VTAR: float = None,
    WingQuarSweep: float = None,
    HTQuarSweep: float = None,
    VTQuarSweep: float = None,
    honor_arguments: bool = False,
) -> MachFunctions:
    """MachSimFcnJT.m -- tabulated Mach weighting functions.

    MachSimFcnJT.m assigns hard-coded values over all six of its arguments on
    entry (``WingAR = 3.6``, ``HTAR = 2``, ``VTAR = 0.7``, quarter-chord sweeps
    0.38, 0.73 and 0.7 rad). Those are the trainer's own geometry rounded to
    two figures, so the resulting tables are within 0.6% of what the arguments
    would give -- but the planform is effectively frozen. The overrides are the
    default here so the tables match the MATLAB build; pass
    ``honor_arguments=True`` to use the arguments that were passed in.
    """
    if not honor_arguments:
        # Hard-coded overrides, exactly as in the source
        WingAR, HTAR, VTAR = 3.6, 2.0, 0.7
        WingQuarSweep, HTQuarSweep, VTQuarSweep = 0.38, 0.73, 0.7
    elif None in (WingAR, HTAR, VTAR, WingQuarSweep, HTQuarSweep, VTQuarSweep):
        raise ValueError("honor_arguments=True requires all six geometry arguments")

    # --- Subsonic Prandtl functions --------------------------------------
    Msub = np.array(
        [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.84, 0.86, 0.88],
        dtype=float,
    )
    FpSub = 1.0 / np.sqrt(1 - Msub**2)  # Prandtl factor
    PFw = _helmbold_sub(WingAR, WingQuarSweep, Msub)
    PFh = _helmbold_sub(HTAR, HTQuarSweep, Msub)
    PFv = _helmbold_sub(VTAR, VTQuarSweep, Msub)

    # Normalisation to the incompressible value of each function
    FwSub = PFw / PFw[0]
    FhSub = PFh / PFh[0]
    FvSub = PFv / PFv[0]

    # Subsonic slopes at the end point
    dFpSub = (FpSub[-1] - FpSub[-2]) / (Msub[-1] - Msub[-2])
    dFwSub = (FwSub[-1] - FwSub[-2]) / (Msub[-1] - Msub[-2])
    dFhSub = (FhSub[-1] - FhSub[-2]) / (Msub[-1] - Msub[-2])
    dFvSub = (FvSub[-1] - FvSub[-2]) / (Msub[-1] - Msub[-2])

    # --- Supersonic Prandtl functions ------------------------------------
    Msup = np.arange(1.2, 1.5 + 1e-9, 0.02)
    FpSup = 1.0 / np.sqrt(Msup**2 - 1)
    # Normalised by the *subsonic* incompressible values, as in the source
    FwSup = _helmbold_sup(WingAR, WingQuarSweep, Msup) / PFw[0]
    FhSup = _helmbold_sup(HTAR, HTQuarSweep, Msup) / PFh[0]
    FvSup = _helmbold_sup(VTAR, VTQuarSweep, Msup) / PFv[0]

    dFpSup = (FpSup[1] - FpSup[0]) / (Msup[1] - Msup[0])
    dFwSup = (FwSup[1] - FwSup[0]) / (Msup[1] - Msup[0])
    dFhSup = (FhSup[1] - FhSup[0]) / (Msup[1] - Msup[0])
    dFvSup = (FvSup[1] - FvSup[0]) / (Msup[1] - Msup[0])

    # --- Transonic cubic fit between the end points ----------------------
    x = np.array([Msub[-1], Msup[0]])
    Mpoints = 50
    delM = (Msup[0] - Msub[-1]) / Mpoints
    Mtran = Msub[-1] + delM * np.arange(Mpoints + 1)

    def _tran(y_end_values, sub_value):
        a = cubic_fit(x, y_end_values)
        out = a[0] + a[1] * Mtran + a[2] * Mtran**2 + a[3] * Mtran**3
        out[0] = sub_value  # first point is taken from the subsonic branch
        return out

    FpTran = _tran([FpSub[-1], FpSup[0], dFpSub, dFpSup], FpSub[-1])
    FwTran = _tran([FwSub[-1], FwSup[0], dFwSub, dFwSup], FwSub[-1])
    FhTran = _tran([FhSub[-1], FhSup[0], dFhSub, dFhSup], FhSub[-1])
    FvTran = _tran([FvSub[-1], FvSup[0], dFvSub, dFvSup], FvSub[-1])

    # --- Assemble the fit and sample it on the model's Mach table --------
    # Mtran(2:Mpoints) in MATLAB drops both the first point (already in Msub)
    # and the last (already in Msup).
    sl = slice(1, Mpoints)
    Mfit = np.concatenate([Msub, Mtran[sl], Msup])
    FpFit = np.concatenate([FpSub, FpTran[sl], FpSup])
    FwFit = np.concatenate([FwSub, FwTran[sl], FwSup])
    FhFit = np.concatenate([FhSub, FhTran[sl], FhSup])
    FvFit = np.concatenate([FvSub, FvTran[sl], FvSup])

    return MachFunctions(
        Mtable=MACH_TABLE.copy(),
        FpTab=interp1(Mfit, FpFit, MACH_TABLE),
        FwTab=interp1(Mfit, FwFit, MACH_TABLE),
        FhTab=interp1(Mfit, FhFit, MACH_TABLE),
        FvTab=interp1(Mfit, FvFit, MACH_TABLE),
        Mfit=Mfit,
        FpFit=FpFit,
        FwFit=FwFit,
        FhFit=FhFit,
        FvFit=FvFit,
    )


# ======================================================================
# 3.  INCOMPRESSIBLE AERODYNAMICS
#     ===========================
#: Angle-of-attack table, deg (35 points)
ALPHA_TABLE = np.array(
    [
        -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26,
        28, 30, 32.5, 35, 37.5, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90,
    ],
    dtype=float,
)

# Index landmarks in ALPHA_TABLE, named to keep the build readable.
# MATLAB is 1-based; these are the 0-based equivalents.
_I_ALPHA0 = 5  # alpha = 0 deg      (MATLAB index 6)
_I_SIN_END = 22  # end of the sinusoidal lift range, exclusive (MATLAB 1:22)
_I_TRANS = 27  # alpha = 55 deg, the high-alpha match point (MATLAB 28)
_I_NEWT = 28  # alpha = 60 deg, first pure-Newtonian point (MATLAB 29)
_I_CD_MATCH = 15  # alpha = 20 deg, CD cubic low-side match (MATLAB 16)
_I_CM_MATCH = 20  # alpha = 30 deg, Cm cubic low-side match (MATLAB 21)
_I_SIG_REF = 25  # alpha = 45 deg, sigmoid centre (MATLAB 26)


@dataclass
class AlphaBuild:
    """Chapter 3 output: the alpha tables plus the pieces Chapter 4 reuses.

    The Mach build takes its reference values from the alpha = 0 entries of
    these tables and from the individual component derivatives, so both are
    carried forward.
    """

    tables: dict = field(default_factory=dict)
    # Component lift-curve slopes, per rad
    CLAlphaWing: float = 0.0
    CLAlphaLEX: float = 0.0
    CLAlphaHT: float = 0.0
    CLAlphaFus: float = 0.0
    CLAlphaTot: float = 0.0
    OEF: float = 0.0
    epsilon: float = 0.0
    deda: float = 0.0
    CDo: float = 0.0
    Re: float = 0.0
    CDf: float = 0.0
    CDbase: float = 0.0
    xCPsim: float = 0.0
    SMsim: float = 0.0
    cpNewt: float = 0.0
    # Lateral-directional component derivatives
    CYBetaVT: float = 0.0
    CYBetaFus: float = 0.0
    CYBetaWing: float = 0.0
    CnBetaFus: float = 0.0
    CnBetaVT: float = 0.0
    ClBetaWing: np.ndarray = None
    ClBetaWF: np.ndarray = None
    ClBetaVT: np.ndarray = None
    ClpHatWing: np.ndarray = None
    ClpHatHT: np.ndarray = None
    ClpHatVT: np.ndarray = None
    ClrHatWing: np.ndarray = None
    ClrHatHT: np.ndarray = None
    ClrHatVT: np.ndarray = None
    CnBetaWing: np.ndarray = None


def _central_slope(table: np.ndarray, x: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Slope of ``table`` w.r.t. ``x`` by central differences, one-sided at the ends.

    ``scale`` converts the result's angle unit; the original applies ``R2D`` to
    the lift and drag slopes to get per-radian values, and applies nothing to
    the pitching-moment slope.
    """
    out = np.empty_like(table)
    out[0] = (table[1] - table[0]) / (x[1] - x[0]) * scale
    out[-1] = (table[-1] - table[-2]) / (x[-1] - x[-2]) * scale
    out[1:-1] = (table[2:] - table[:-2]) / (x[2:] - x[:-2]) * scale
    return out


def _incompressible_aero(g: JetTrainerGeometry, verbose: bool = False) -> AlphaBuild:
    """Chapter 3 -- the angle-of-attack-dependent tables."""
    A = ALPHA_TABLE
    n = A.size
    AlphaRad = D2R * A
    SinAlpha = np.sin(AlphaRad)
    CosAlpha = np.cos(AlphaRad)

    # --- 3.B.i LIFT COEFFICIENT ------------------------------------------
    # a) Lift-curve slope at alpha = 0, by lifting-surface theory
    CLAlphaWing = (
        np.pi * g.WingAR / (1 + np.sqrt(1 + (0.5 * g.WingAR / np.cos(g.WingQuarSweep)) ** 2))
    )
    CLAlphaLEX = (
        np.pi * g.LEXAR / (1 + np.sqrt(1 + (0.5 * g.LEXAR / np.cos(g.LEXQuarSweep)) ** 2))
    ) * g.LEXarea / g.S
    CLAlphaWing = CLAlphaWing + CLAlphaLEX  # wing slope now includes the LEX
    OEF = 1.78 * (1 - 0.045 * g.WingAR**0.68) - 0.64  # Oswald efficiency factor
    epsilon = 1 / (np.pi * OEF * g.WingAR)  # Induced-drag factor
    deda = CLAlphaWing / (np.pi * OEF * g.WingAR)  # Downwash sensitivity to alpha
    CLAlphaHT = (
        (1 - deda)
        * (np.pi * g.HTAR / (1 + np.sqrt(1 + (0.5 * g.HTAR / np.cos(g.HTQuarSweep)) ** 2)))
        * g.HTarea
        / g.S
    )
    CLAlphaFus = 2 * g.Sbase / g.S
    CLAlphaTot = CLAlphaWing + CLAlphaHT + CLAlphaFus

    # b) Lift coefficient in three angle-of-attack ranges
    CLtab = np.zeros(n)
    CLmax = 1.9
    AlphaMax = 35.0  # deg; lift slope is zero here

    # 1) Zero to maximum lift: a sinusoid
    CLtab[:_I_SIN_END] = CLmax * np.sin((np.pi / 2) * (A[:_I_SIN_END] / AlphaMax))

    # 3) Newtonian approximation out to 90 deg
    CN_signed = 2 * (g.Splan / g.S) * SinAlpha * SinAlpha * np.sign(AlphaRad)
    CDNewt = 2 * (g.Splan / g.S) * np.abs(SinAlpha**3)
    CLNewt = CN_signed * CosAlpha
    cpNewt = (g.S * g.lWing + g.Sfus * g.lFusN + g.HTarea * g.lHT) / (
        g.S + g.Sfus + g.HTarea
    )

    # 2) Transition from low to high alpha: cubic through both end points
    AlphaTrans = A[_I_TRANS]
    CLtrans = CLNewt[_I_TRANS]
    dCLtrans = (CLNewt[_I_TRANS] - CLNewt[_I_NEWT]) / (A[_I_TRANS] - A[_I_NEWT])
    a = cubic_fit([AlphaMax, AlphaTrans], [CLmax, CLtrans, 0.0, dCLtrans])
    idx = np.arange(_I_SIN_END, _I_TRANS + 1)  # MATLAB 23:28
    CLtab[idx] = a[0] + a[1] * A[idx] + a[2] * A[idx] ** 2 + a[3] * A[idx] ** 3
    CLtab[_I_NEWT:] = CLNewt[_I_NEWT:]

    CLAlphaTab = _central_slope(CLtab, A, R2D)  # per rad

    # --- 3.B.ii DRAG COEFFICIENT -----------------------------------------
    Re = 1.225 * 100 * g.Length / 1.725e-5  # Reynolds number at 100 m/s
    Cf = 0.46 * (np.log10(Re)) ** (-2.58)  # Flat-plate friction coefficient
    CDf = Cf * g.Swet / g.S
    CDbase = 0.12 * g.Sbase / g.S  # Base pressure drag
    CDo = CDf + CDbase

    CDtab = np.zeros(n)
    lo = _I_CD_MATCH + 1  # MATLAB 1:16
    CDtab[:lo] = CDo + epsilon * CLtab[:lo] * CLtab[:lo]

    a = cubic_fit(
        [A[_I_CD_MATCH], AlphaTrans],
        [
            CDtab[_I_CD_MATCH],
            CDNewt[_I_TRANS],
            (CDtab[_I_CD_MATCH - 1] - CDtab[_I_CD_MATCH])
            / (A[_I_CD_MATCH - 1] - A[_I_CD_MATCH]),
            (CDNewt[_I_TRANS] - CDNewt[_I_NEWT]) / (A[_I_TRANS] - A[_I_NEWT]),
        ],
    )
    idx = np.arange(_I_CD_MATCH, _I_TRANS + 1)  # MATLAB 16:28
    CDtab[idx] = a[0] + a[1] * A[idx] + a[2] * A[idx] ** 2 + a[3] * A[idx] ** 3
    CDtab[_I_NEWT:] = 2 * (g.Splan / g.S) * np.abs(SinAlpha[_I_NEWT:] ** 3)

    CDAlphaTab = _central_slope(CDtab, A, R2D)  # per rad
    CDqHatTab = np.zeros(n)

    # --- 3.B.iii PITCHING MOMENT COEFFICIENT -----------------------------
    CmTab = np.zeros(n)

    # Centre of pressure at alpha = 0, area- and slope-weighted
    xCPsim = (
        CLAlphaWing * g.xCPwing * g.WingArea
        + CLAlphaLEX * g.xCPlex * g.LEXarea
        + CLAlphaFus * g.xCPfus * g.Sfus
        + CLAlphaHT * g.xCPht * g.HTarea
    ) / (
        CLAlphaWing * g.WingArea
        + CLAlphaLEX * g.LEXarea
        + CLAlphaFus * g.Sfus
        + CLAlphaHT * g.HTarea
    )
    SMsim = (g.xCMsim - xCPsim) / g.cBar  # Simulation static margin

    # Attached-flow moment about the simulation c.g., dimensionless.
    hi = _I_CM_MATCH + 1  # MATLAB 1:21
    CmTab[:hi] = (
        -(CLtab[:hi] * np.cos(AlphaRad[:hi]) + CDtab[:hi] * np.sin(AlphaRad[:hi]))
        * SMsim
    )
    # CN is recomputed here without the sign factor applied earlier
    CN = 2 * (g.Splan / g.S) * SinAlpha * SinAlpha
    CmTab[_I_NEWT:] = -CN[_I_NEWT:] * cpNewt / g.cBar

    a = cubic_fit(
        [A[_I_CM_MATCH], A[_I_NEWT]],
        [
            CmTab[_I_CM_MATCH],
            CmTab[_I_NEWT],
            (CmTab[_I_CM_MATCH] - CmTab[_I_CM_MATCH - 1])
            / (A[_I_CM_MATCH] - A[_I_CM_MATCH - 1]),
            (CmTab[_I_NEWT] - CmTab[_I_NEWT + 1]) / (A[_I_NEWT] - A[_I_NEWT + 1]),
        ],
    )
    idx = np.arange(_I_CM_MATCH, _I_TRANS + 1)  # MATLAB 21:28
    CmTab[idx] = a[0] + a[1] * A[idx] + a[2] * A[idx] ** 2 + a[3] * A[idx] ** 3

    # Convert the tabulated per-degree slope to per radian.
    CmAlphaTab = _central_slope(CmTab, A, R2D)

    # qhat=q*c/(2V). A local incidence increment is 2*(arm/c)*qhat;
    # multiplying the surface lift slope gives dimensionless CL_qhat.
    tail_arm = (g.xCMsim-g.xCPht)/g.cBar
    wing_arm = (g.xCMsim-g.xCPwing)/g.cBar
    CLqHatTab = np.full(n, 2*(CLAlphaHT*tail_arm+CLAlphaWing*wing_arm))
    CmqHatTab = np.full(n, -2*(CLAlphaHT*tail_arm**2+CLAlphaWing*wing_arm**2))

    # --- 3.B.iv LONGITUDINAL CONTROL EFFECTS -----------------------------
    tauDE = 1.0  # Geometric elevator chord / horizontal tail chord
    tauDEC0 = 1.0  # Elevator carryover effect
    tauDF = 0.2  # Geometric flap chord / wing chord
    tauDFC0 = 1.3  # Flap carryover effect

    # Control effectiveness fades to zero at high alpha through a sigmoid
    # centred on 45 deg.
    Sigmoid = np.empty(n)
    Sigmoid[:_I_ALPHA0] = tauDE
    Sigmoid[_I_ALPHA0:] = tauDE / (
        1 + np.exp(-15.0 * (AlphaRad[_I_SIG_REF] - AlphaRad[_I_ALPHA0:]))
    )

    CLdEtab = (tauDE * CLAlphaHT * Sigmoid) * CosAlpha
    CLdFtab = CLAlphaTab * tauDF * tauDFC0
    CLdStab = CLdEtab.copy()

    CDdEtab = np.zeros(n)
    CDdFtab = np.zeros(n)
    CDdStab = np.zeros(n)

    CmdEo = -tauDE * (g.lHT / g.cBar) * CLAlphaHT
    CmdEtab = (CmdEo * Sigmoid) * CosAlpha
    lF = g.xCMsim - 1.5 * g.xCPwing
    # CLdFtab already includes flap effectiveness; apply the moment arm once.
    CmdFtab = -CLdFtab * (lF / g.cBar)
    CmdStab = CmdEtab.copy()

    # --- 3.C.i SIDE FORCE COEFFICIENT ------------------------------------
    EndPlate = 1.1  # End-plate effect of the stabilator on the fin
    CYBetaVT = (
        -EndPlate
        * (np.pi * g.VTAR / (1 + np.sqrt(1 + (0.5 * g.VTAR / np.cos(g.VTQuarSweep)) ** 2)))
        * g.VTarea
        / g.S
    )
    CYBetaFus = -2 * g.Sbase / g.S
    CD0Wing = 0.002
    CYBetaWing = -CD0Wing - (g.WingDihedral**2) * np.pi * g.WingAR / (
        1 + np.sqrt(1 + g.WingAR**2)
    )
    CYBetaTab = CosAlpha * CYBetaVT + CYBetaFus + CYBetaWing

    CYpHatTab = np.zeros(n)
    # Coordinates are physical body coordinates relative to the simulation c.g.
    x_fin = g.xCPvt-g.xCMsim
    z_fin = g.zCMvt-g.zCMac  # fin-height estimate from the scaled drawing
    CYrHatTab = np.full(n, 2*CYBetaVT*x_fin/g.b)

    # --- 3.C.ii ROLLING MOMENT COEFFICIENT -------------------------------
    ClBetaWing = -CosAlpha * ((1 + 2 * g.WingTR) / (6 * (1 + g.WingTR))) * (
        g.WingDihedral * CLAlphaWing
    )
    ClBetaWF = CosAlpha * 1.2 * np.sqrt(g.WingAR) * (
        2 * g.zCMwing * g.FusMaxHeight / g.b**2
    )
    ClBetaVT = -CosAlpha * z_fin * CYBetaVT / g.b
    ClBetaTab = ClBetaWing + ClBetaWF + ClBetaVT

    _tr = (1 + 3 * g.WingTR) / (1 + g.WingTR) / 12
    ClpHatWing = -CosAlpha * CLAlphaWing * _tr
    ClpHatHT = -CosAlpha * (CLAlphaHT * (g.HTarea / g.S)) * _tr
    ClpHatVT = 2*CosAlpha*CYBetaVT*(z_fin/g.b)**2
    ClpHatTab = ClpHatWing + ClpHatHT + ClpHatVT

    ClrHatWing = CosAlpha * CLAlphaWing * _tr
    ClrHatHT = CosAlpha * (CLAlphaHT * (g.HTarea / g.S)) * _tr
    ClrHatVT = -2*CosAlpha*CYBetaVT*x_fin*z_fin/g.b**2
    ClrHatTab = ClrHatWing + ClrHatHT + ClrHatVT

    # --- 3.C.iii YAWING MOMENT COEFFICIENT -------------------------------
    CnBetaWing = 0.075 * CLtab * g.WingDihedral  # zero for zero dihedral
    CnBetaFus = CLAlphaFus * g.lFusN / g.b
    CnBetaVT = CYBetaVT*x_fin/g.b
    CnBetaTab = CosAlpha * (CnBetaWing + CnBetaFus + CnBetaVT)

    CYpHatTab = -2*CosAlpha*CYBetaVT*z_fin/g.b
    CnpHatTab = CosAlpha * (-CLtab) * _tr + x_fin/g.b*CYpHatTab

    CnrHatWing = -0.103 * CLtab * CLtab - 0.4 * CD0Wing  # from Seckel
    CnrHatVT = 2 * CnBetaVT * (x_fin/g.b)
    CnrHatTab = CosAlpha * (CnrHatWing + CnrHatVT)

    # --- 3.C.iv LATERAL-DIRECTIONAL CONTROL EFFECTS ----------------------
    tauDR = 0.25  # Geometric rudder chord / vertical tail chord
    tauCOR = 0.55  # Rudder carryover effect
    tauDA = 0.25  # Geometric aileron chord / wing chord
    tauCOA = 0.55  # Aileron carryover effect

    CYdAtab = np.zeros(n)
    CYdRtab = np.zeros(n)
    CYdAStab = np.zeros(n)

    kDA = 12 / 42  # Aileron span / wing span
    CldAtab = (
        CosAlpha
        * tauCOA
        * (CLAlphaWing / (1 + g.WingTR))
        * ((1 - kDA**2) / 3 - (1 - kDA**3) * (1 - g.WingTR) / 3)
    )
    CYdRtab = -CosAlpha*tauDR*tauCOR*CYBetaVT
    CldRtab = -z_fin/g.b*CYdRtab
    CldAStab = np.zeros(n)

    CndAtab = np.zeros(n)
    CndRtab = -CosAlpha * tauDR * tauCOR * CnBetaVT
    CndAStab = np.zeros(n)

    tables = dict(
        CLTable=CLtab,
        CLAlphaTable=CLAlphaTab,
        CLqHatTable=CLqHatTab,
        CLdETable=CLdEtab,
        CLdFTable=CLdFtab,
        CLdSTable=CLdStab,
        CDTable=CDtab,
        CDAlphaTable=CDAlphaTab,
        CDqHatTable=CDqHatTab,
        CDdETable=CDdEtab,
        CDdFTable=CDdFtab,
        CDdSTable=CDdStab,
        CmTable=CmTab,
        CmAlphaTable=CmAlphaTab,
        CmqHatTable=CmqHatTab,
        CmdETable=CmdEtab,
        CmdFTable=CmdFtab,
        CmdSTable=CmdStab,
        CYBetaTable=CYBetaTab,
        CYpHatTable=CYpHatTab,
        CYrHatTable=CYrHatTab,
        CYdATable=CYdAtab,
        CYdRTable=CYdRtab,
        CYdASTable=CYdAStab,
        ClBetaTable=ClBetaTab,
        ClpHatTable=ClpHatTab,
        ClrHatTable=ClrHatTab,
        CldATable=CldAtab,
        CldRTable=CldRtab,
        CldASTable=CldAStab,
        CnBetaTable=CnBetaTab,
        CnpHatTable=CnpHatTab,
        CnrHatTable=CnrHatTab,
        CndATable=CndAtab,
        CndRTable=CndRtab,
        CndASTable=CndAStab,
    )

    build = AlphaBuild(
        tables=tables,
        CLAlphaWing=CLAlphaWing,
        CLAlphaLEX=CLAlphaLEX,
        CLAlphaHT=CLAlphaHT,
        CLAlphaFus=CLAlphaFus,
        CLAlphaTot=CLAlphaTot,
        OEF=OEF,
        epsilon=epsilon,
        deda=deda,
        CDo=CDo,
        Re=Re,
        CDf=CDf,
        CDbase=CDbase,
        xCPsim=xCPsim,
        SMsim=SMsim,
        cpNewt=cpNewt,
        CYBetaVT=CYBetaVT,
        CYBetaFus=CYBetaFus,
        CYBetaWing=CYBetaWing,
        CnBetaFus=CnBetaFus,
        CnBetaVT=CnBetaVT,
        ClBetaWing=ClBetaWing,
        ClBetaWF=ClBetaWF,
        ClBetaVT=ClBetaVT,
        ClpHatWing=ClpHatWing,
        ClpHatHT=ClpHatHT,
        ClpHatVT=ClpHatVT,
        ClrHatWing=ClrHatWing,
        ClrHatHT=ClrHatHT,
        ClrHatVT=ClrHatVT,
        CnBetaWing=CnBetaWing,
    )

    if verbose:
        _print_alpha(build, tauDE, tauDEC0, tauDF, tauDFC0, tauDR, tauCOR, tauDA, tauCOA)
    return build


def _print_alpha(b: AlphaBuild, tauDE, tauDEC0, tauDF, tauDFC0, tauDR, tauCOR, tauDA, tauCOA):
    """The Chapter 3 transcript."""
    t = b.tables
    print("3.  INCOMPRESSIBLE AERODYNAMICS")
    print("    ===========================")
    print("3.A. ANGLE OF ATTACK Table")
    print("     =====================")
    print(num2str_vector(ALPHA_TABLE))
    print(f"Number of AoA Points in Tables = {ALPHA_TABLE.size}")
    print("  ")
    print("3.B. LONGITUDINAL AERODYNAMICS, Alpha")
    print("     ================================")
    print("  i. LIFT SLOPE, Alpha = 0")
    print(
        f"     CLAlphaWing       = {num2str(b.CLAlphaWing)}, "
        f"CLAlphaLEX = {num2str(b.CLAlphaLEX)}"
    )
    print(
        f"     Oswald Eff Factor = {num2str(b.OEF)}, "
        f"Induced Drag Factor = {num2str(b.epsilon)}"
    )
    print("  ")
    print(f"     deda           = {num2str(b.deda)}")
    print(
        f"     CLAlphaHT      = {num2str(b.CLAlphaHT)}, "
        f"CLAlphaFus = {num2str(b.CLAlphaFus)}"
    )
    print("  ")
    print(f"     CLAlphaTot     = {num2str(b.CLAlphaTot)}")
    print("  ")
    print("  i. LIFT, Alpha")
    print(f"     CLtab      = {num2str_vector(t['CLTable'])}")
    print(f"     CLAlphaTab = {num2str_vector(t['CLAlphaTable'])}")
    print(f"     CLqHatTab  = {num2str_vector(t['CLqHatTable'])}")
    print("  ")
    print(" ii. DRAG, Alpha")
    print(f"     Re     = {num2str(b.Re)}, CDf = {num2str(b.CDf)}")
    print(f"     CDbase = {num2str(b.CDbase)}, CDo = {num2str(b.CDo)}")
    print(f"     CDtab     = {num2str_vector(t['CDTable'])}")
    print(f"     CDqHatTab = {num2str_vector(t['CDqHatTable'])}")
    print("  ")
    print("iii. AIRCRAFT CENTER OF PRESSURE, Alpha = 0")
    print(f"     Center of Pressure = {num2str(b.xCPsim)} m")
    print(" ")
    print("iii. PITCHING MOMENT, Alpha")
    print(f"     CmTab      = {num2str_vector(t['CmTable'])}")
    print(f"     CmAlphaTab = {num2str_vector(t['CmAlphaTable'])}")
    print(f"     CmqHatTab  = {num2str_vector(t['CmqHatTable'])}")
    print("  ")
    print(f"     Simulation STATIC MARGIN = {num2str(b.SMsim)} %mac")
    print("  ")
    print(" iv. LONGITUDINAL CONTROL EFFECTS, Alpha")
    print(f"     tauDE = {num2str(tauDE)}, tauDEC0 = {num2str(tauDEC0)}")
    print(f"     tauDF = {num2str(tauDF)}, tauDFC0 = {num2str(tauDFC0)}")
    print("  ")
    print(f"     CLdEtab = {num2str_vector(t['CLdETable'])}")
    print(f"     CLdFtab = {num2str_vector(t['CLdFTable'])}")
    print(f"     CmdEtab = {num2str_vector(t['CmdETable'])}")
    print(f"     CmdFtab = {num2str_vector(t['CmdFTable'])}")
    print("  ")
    print("3.C. LATERAL-DIRECTIONAL AERODYNAMICS, Alpha")
    print("     =======================================")
    print("  i. SIDE FORCE, Alpha")
    print(f"     CYBetaWing = {num2str(b.CYBetaWing)}")
    print(f"     CYBetaVT   = {num2str(b.CYBetaVT)}")
    print(f"     CYBetaFus  = {num2str(b.CYBetaFus)}")
    print(f"     CYBetaTab  = {num2str_vector(t['CYBetaTable'])}")
    print(f"     CYrHatTab  = {num2str_vector(t['CYrHatTable'])}")
    print("  ")
    print(" ii. ROLLING MOMENT, Alpha")
    print(f"     ClBetaTab  = {num2str_vector(t['ClBetaTable'])}")
    print(f"     ClpHatTab  = {num2str_vector(t['ClpHatTable'])}")
    print(f"     ClrHatTab  = {num2str_vector(t['ClrHatTable'])}")
    print("  ")
    print(" iii.YAWING MOMENT, Alpha")
    print(f"     CnBetaFus  = {num2str(b.CnBetaFus)}")
    print(f"     CnBetaVT   = {num2str(b.CnBetaVT)}")
    print(f"     CnBetaTab  = {num2str_vector(t['CnBetaTable'])}")
    print(f"     CnpHatTab  = {num2str_vector(t['CnpHatTable'])}")
    print(f"     CnrHatTab  = {num2str_vector(t['CnrHatTable'])}")
    print("  ")
    print(" iv. LATERAL-DIRECTIONAL CONTROL EFFECTS, Alpha")
    print(f"     tauDR    = {num2str(tauDR)}, tauCOR = {num2str(tauCOR)}")
    print(f"     tauDA    = {num2str(tauDA)}, tauCOA = {num2str(tauCOA)}")
    print(f"     CldAtab  = {num2str_vector(t['CldATable'])}")
    print(f"     CldRtab  = {num2str_vector(t['CldRTable'])}")
    print(f"     CndRtab  = {num2str_vector(t['CndRTable'])}")
    print("  ")
    print("3.D. SAVE to AlphaModelData.mat")
    print("  ")


# ======================================================================
# 4.  COMPRESSIBLE AERODYNAMICS
#     =========================
def _compressible_aero(
    g: JetTrainerGeometry,
    ab: AlphaBuild,
    mf: MachFunctions,
    verbose: bool = False,
) -> dict:
    """Chapter 4 -- the Mach-dependent tables.

    Every coefficient is the alpha = 0 reference value from Chapter 3 scaled by
    the compressibility factor of the surface that dominates it.
    """
    t = ab.tables
    n = mf.Mtable.size
    i0 = _I_ALPHA0  # alpha = 0 reference index
    Fp, Fw, Fh, Fv = mf.FpTab, mf.FwTab, mf.FhTab, mf.FvTab

    # --- 4.B.i LIFT COEFFICIENT ------------------------------------------
    CLMtab = np.zeros(n)
    CLAlphaMtab = ab.CLAlphaFus * Fp + ab.CLAlphaWing * Fw + ab.CLAlphaHT * Fh
    CLqHatMtab = t["CLqHatTable"][i0] * Fw

    # --- 4.B.ii DRAG COEFFICIENT -----------------------------------------
    CDMtab = ab.CDo * Fw
    CDAlphaMtab = np.zeros(n)
    CDqHatMtab = np.zeros(n)

    # --- 4.B.iii PITCHING MOMENT COEFFICIENT -----------------------------
    CmMtab = np.zeros(n)
    # Convert the +/-2 degree table slope before multiplying by alpha in radians.
    CmAlphaM = (t["CmTable"][i0 + 1] - t["CmTable"][i0 - 1]) / (
        ALPHA_TABLE[i0 + 1] - ALPHA_TABLE[i0 - 1]
    )
    CmAlphaM *= R2D  # dimensionless derivative per radian
    CmAlphaMtab = CmAlphaM * Fh
    CmqHatMtab = t["CmqHatTable"][i0] * Fh

    # --- 4.B.iv LONGITUDINAL CONTROL EFFECTS -----------------------------
    CLdEMtab = t["CLdETable"][i0] * Fh
    CLdFMtab = t["CLdFTable"][i0] * Fw
    CLdSMtab = CLdEMtab.copy()

    CDdEMtab = np.zeros(n)
    CDdFMtab = np.zeros(n)
    CDdSMtab = np.zeros(n)

    CmdEMtab = t["CmdETable"][i0] * Fh
    CmdFMtab = t["CmdFTable"][i0] * Fw
    CmdSMtab = CmdEMtab.copy()

    # --- 4.C.i SIDE FORCE COEFFICIENT ------------------------------------
    CYBetaMtab = ab.CYBetaFus * Fp + ab.CYBetaWing * Fw + ab.CYBetaVT * Fv
    CYpHatMtab = t["CYpHatTable"][i0]*Fv
    CYrHatMtab = t["CYrHatTable"][i0]*Fv

    # --- 4.C.ii ROLLING MOMENT COEFFICIENT -------------------------------
    ClBetaMtab = ab.ClBetaWF[i0] * Fp + ab.ClBetaWing[i0] * Fw + ab.ClBetaVT[i0] * Fv
    ClpHatMtab = (
        ab.ClpHatWing[i0] * Fw + ab.ClpHatHT[i0] * Fh + ab.ClpHatVT[i0] * Fv
    )
    # Sum components with the compressibility factor of their own surface.
    ClrHatMtab = ab.ClrHatWing[i0]*Fw+ab.ClrHatHT[i0]*Fh+ab.ClrHatVT[i0]*Fv

    # --- 4.C.iii YAWING MOMENT COEFFICIENT -------------------------------
    CnBetaMtab = ab.CnBetaFus * Fp + ab.CnBetaWing[i0] * Fw + ab.CnBetaVT * Fv
    CnpHatMtab = t["CnpHatTable"][i0] * Fw
    CnrHatMtab = t["CnrHatTable"][i0] * Fv

    # --- 4.C.iv LATERAL-DIRECTIONAL CONTROL EFFECTS ----------------------
    CYdAMtab = np.zeros(n)
    CYdRMtab = t["CYdRTable"][i0]*Fv
    CYdASMtab = np.zeros(n)

    CldAMtab = t["CldATable"][i0] * Fh
    CldRMtab = t["CldRTable"][i0] * Fv
    CldASMtab = np.zeros(n)

    CndAMtab = np.zeros(n)
    CndRMtab = t["CndRTable"][i0] * Fv
    CndASMtab = np.zeros(n)

    mach_tables = dict(
        CLTable=CLMtab,
        CLAlphaTable=CLAlphaMtab,
        CLqHatTable=CLqHatMtab,
        CLdETable=CLdEMtab,
        CLdFTable=CLdFMtab,
        CLdSTable=CLdSMtab,
        CDTable=CDMtab,
        CDAlphaTable=CDAlphaMtab,
        CDqHatTable=CDqHatMtab,
        CDdETable=CDdEMtab,
        CDdFTable=CDdFMtab,
        CDdSTable=CDdSMtab,
        CmTable=CmMtab,
        CmAlphaTable=CmAlphaMtab,
        CmqHatTable=CmqHatMtab,
        CmdETable=CmdEMtab,
        CmdFTable=CmdFMtab,
        CmdSTable=CmdSMtab,
        CYBetaTable=CYBetaMtab,
        CYpHatTable=CYpHatMtab,
        CYrHatTable=CYrHatMtab,
        CYdATable=CYdAMtab,
        CYdRTable=CYdRMtab,
        CYdASTable=CYdASMtab,
        ClBetaTable=ClBetaMtab,
        ClpHatTable=ClpHatMtab,
        ClrHatTable=ClrHatMtab,
        CldATable=CldAMtab,
        CldRTable=CldRMtab,
        CldASTable=CldASMtab,
        CnBetaTable=CnBetaMtab,
        CnpHatTable=CnpHatMtab,
        CnrHatTable=CnrHatMtab,
        CndATable=CndAMtab,
        CndRTable=CndRMtab,
        CndASTable=CndASMtab,
    )

    if verbose:
        print("    =============================================================")
        print("4.  COMPRESSIBLE AERODYNAMICS")
        print("    =========================")
        print("4.A. MACH NUMBER Table")
        print("     =================")
        print(num2str_vector(mf.Mtable))
        print(f"Number of Mach Points in Tables = {n}")
        print("  ")
        print("     Tabulated Mach Functions")
        print(f"     FpTab = {num2str_vector(Fp)}")
        print(f"     FwTab = {num2str_vector(Fw)}")
        print(f"     FhTab = {num2str_vector(Fh)}")
        print(f"     FvTab = {num2str_vector(Fv)}")
        print("  ")
        print("4.B. LONGITUDINAL AERODYNAMICS, Mach")
        print("     ===============================")
        print(f"     CLAlphatab  = {num2str_vector(CLAlphaMtab)}")
        print(f"     CLqHattab   = {num2str_vector(CLqHatMtab)}")
        print(f"     CDtab       = {num2str_vector(CDMtab)}")
        print(f"     CmAlphaM    = {num2str(CmAlphaM)} per rad")
        print(f"     CmAlphaMtab = {num2str_vector(CmAlphaMtab)}")
        print(f"     CmqHatMtab  = {num2str_vector(CmqHatMtab)}")
        print(f"     CLdEtab     = {num2str_vector(CLdEMtab)}")
        print(f"     CmdEtab     = {num2str_vector(CmdEMtab)}")
        print("  ")
        print("4.C. LATERAL-DIRECTIONAL AERODYNAMICS, Mach")
        print("     ======================================")
        print(f"     CYBetaTab = {num2str_vector(CYBetaMtab)}")
        print(f"     ClBetaTab = {num2str_vector(ClBetaMtab)}")
        print(f"     ClpHatTab = {num2str_vector(ClpHatMtab)}")
        print(f"     CnBetaTab = {num2str_vector(CnBetaMtab)}")
        print(f"     CnrHatTab = {num2str_vector(CnrHatMtab)}")
        print(f"     CldA Tab  = {num2str_vector(CldAMtab)}")
        print(f"     CndR Tab  = {num2str_vector(CndRMtab)}")
        print("  ")
        print("4.D. SAVE MACH-DEPENDENT DATA to MachModelData.m")
        print("     ===========================================")
        print("     * The END, ModelBuildJT.m, PROGRAM *")

    return mach_tables


def build(
    verbose: bool = False,
    CMarb: float = -1.0,
    mFuelExp: float = 0.0,
    honor_mach_arguments: bool = False,
) -> tuple[ModelData, ModelData]:
    """Run the whole build; return ``(JetTrainA, JetTrainM)`` model data.

    Replaces the pair of ``save`` calls at the end of Chapter 3 and Chapter 4.
    ``verbose=True`` prints the program's transcript.
    """
    g = jet_trainer_geometry(CMarb=CMarb, mFuelExp=mFuelExp, verbose=verbose)
    ab = _incompressible_aero(g, verbose=verbose)
    mf = mach_sim_fcn_jt(
        g.WingAR,
        g.HTAR,
        g.VTAR,
        g.WingQuarSweep,
        g.HTQuarSweep,
        g.VTQuarSweep,
        honor_arguments=honor_mach_arguments,
    )
    mach_tables = _compressible_aero(g, ab, mf, verbose=verbose)

    common = dict(
        mSim=g.mSim,
        Ixx=g.Ixx,
        Iyy=g.Iyy,
        Izz=g.Izz,
        Ixz=g.Ixz,
        cBar=g.cBar,
        b=g.b,
        S=g.S,
        SMsim=ab.SMsim,
        moment_reference="cg",
        StaticThrust=g.StaticThrust,
        epsilon=ab.epsilon,
        geometry=dict(geom=g, alpha=ab, mach_functions=mf),
    )

    alpha_model = ModelData(
        ACtype="JetTrainA", MODEL="Alph", indep=ALPHA_TABLE.copy(), alpha_drag="total_baseline", **ab.tables, **common
    )
    mach_model = ModelData(
        ACtype="JetTrainM", MODEL="Mach", indep=mf.Mtable.copy(), **mach_tables, **common
    )
    return alpha_model, mach_model


#: Unambiguous alias for use from the package namespace, where a bare ``build``
#: would not say what is being built.
build_jet_trainer = build


@lru_cache(maxsize=1)
def _build_cached() -> tuple[ModelData, ModelData]:
    return build(verbose=False)


def jet_train_a() -> ModelData:
    """Advanced jet trainer, angle-of-attack-dependent model."""
    return _build_cached()[0]


def jet_train_m() -> ModelData:
    """Advanced jet trainer, Mach-dependent model."""
    return _build_cached()[1]


# ======================================================================
#     PLOTS
#     =====
#: Figure groups: (suptitle, independent-variable label, [(number, table name)]).
#: The numbering follows the figure titles in ModelBuildJT.m, which draws each
#: curve in its own window; here they are grouped into panels.
_ALPHA_GROUPS = [
    (
        "Longitudinal, alpha",
        [
            (1, "CLTable", "CL"),
            (2, "CLAlphaTable", "CLAlpha, rad^-1"),
            (3, "CLqHatTable", "CLqHat"),
            (4, "CDTable", "CD"),
            (5, "CDAlphaTable", "CDAlpha, rad^-1"),
            (7, "CmTable", "Cm"),
            (8, "CmAlphaTable", "CmAlpha, rad^-1"),
            (9, "CmqHatTable", "CmqHat"),
        ],
    ),
    (
        "Longitudinal control, alpha",
        [
            (10, "CLdETable", "CLdE, rad^-1"),
            (11, "CLdFTable", "CLdF, rad^-1"),
            (12, "CLdSTable", "CLdS, rad^-1"),
            (16, "CmdETable", "CmdE, rad^-1"),
            (17, "CmdFTable", "CmdF, rad^-1"),
            (18, "CmdSTable", "CmdS, rad^-1"),
        ],
    ),
    (
        "Lateral-directional, alpha",
        [
            (19, "CYBetaTable", "CYBeta, rad^-1"),
            (21, "CYrHatTable", "CYrHat"),
            (22, "ClBetaTable", "ClBeta, rad^-1"),
            (23, "ClpHatTable", "ClpHat"),
            (24, "ClrHatTable", "ClrHat"),
            (25, "CnBetaTable", "CnBeta, rad^-1"),
            (26, "CnpHatTable", "CnpHat"),
            (27, "CnrHatTable", "CnrHat"),
        ],
    ),
    (
        "Lateral-directional control, alpha",
        [
            (31, "CldATable", "CldA, rad^-1"),
            (32, "CldRTable", "CldR, rad^-1"),
            (35, "CndRTable", "CndR, rad^-1"),
        ],
    ),
]

_MACH_GROUPS = [
    (
        "Longitudinal, Mach",
        [
            (38, "CDTable", "CDo"),
            (41, "CLAlphaTable", "CLAlpha, rad^-1"),
            (42, "CLqHatTable", "CLqHat"),
            (44, "CmAlphaTable", "CmAlpha, rad^-1"),
            (45, "CLdETable", "CLdE, rad^-1"),
            (51, "CmdETable", "CmdE, rad^-1"),
        ],
    ),
    (
        "Lateral-directional, Mach",
        [
            (54, "CYBetaTable", "CYBeta, rad^-1"),
            (56, "CYrHatTable", "CYrHat"),
            (57, "ClBetaTable", "ClBeta, rad^-1"),
            (58, "ClpHatTable", "ClpHat"),
            (60, "CnBetaTable", "CnBeta, rad^-1"),
            (62, "CnrHatTable", "CnrHat"),
            (66, "CldATable", "CldA, rad^-1"),
            (70, "CndRTable", "CndR, rad^-1"),
        ],
    ),
]


def _table_figure(md: ModelData, title: str, xlabel: str, entries):
    import matplotlib.pyplot as plt

    ncols = 4 if len(entries) > 6 else 3
    nrows = int(np.ceil(len(entries) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.7 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (number, name, ylabel) in zip(axes, entries):
        ax.plot(md.indep, getattr(md, name))
        ax.grid(True)
        ax.set_title(f"{number}. {name}", fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[len(entries) :]:
        ax.set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_tables(show: bool = True, save_dir=None):
    """Draw the aerodynamic tables the build produces.

    ModelBuildJT.m opens some seventy separate windows, one curve each; these
    are the same curves grouped into panels, keeping the original figure
    numbers in the subplot titles.
    """
    from pathlib import Path

    import matplotlib.pyplot as plt

    alpha_md, mach_md = _build_cached()
    mf = alpha_md.geometry["mach_functions"]

    figures = [
        _table_figure(alpha_md, title, "Angle of Attack, deg", entries)
        for title, entries in _ALPHA_GROUPS
    ]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(mf.Mtable, mf.FpTab, "r", label="Prandtl")
    ax.plot(mf.Mtable, mf.FwTab, "b", label="Wing")
    ax.plot(mf.Mtable, mf.FhTab, "g", label="Horizontal Tail")
    ax.plot(mf.Mtable, mf.FvTab, "k", label="Vertical Tail")
    ax.grid(True)
    ax.set_title("37. Tabulated Mach Functions")
    ax.set_xlabel("Mach number")
    ax.legend()
    fig.tight_layout()
    figures.append(fig)

    figures += [
        _table_figure(mach_md, title, "Mach number", entries)
        for title, entries in _MACH_GROUPS
    ]

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(figures, start=1):
            f.savefig(save_dir / f"ModelBuildJT{k}.png", dpi=130)
    if show:
        plt.show()
    return figures


if __name__ == "__main__":  # python -m flightv2.modelbuild_jt
    build(verbose=True)
