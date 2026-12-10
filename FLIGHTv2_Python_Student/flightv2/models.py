"""BusinJetA.m / BusinJetM.m -- vehicle mass, geometry and aerodynamic tables.

Ports of BusinJetA.m and BusinJetM.m (Copyright 2023 by Robert F. Stengel).
In MATLAB each of these is a script that writes ``AlphaModelData.mat`` or
``MachModelData.mat``, which ``FLIGHTv2.m`` and the run-time aero functions then
``load``.  Here each returns a :class:`ModelData` instance directly, so there is
no build step and no file on disk to go stale.

The twelfth-order models are *motivated* by real aircraft but are not accurate
representations of any particular one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["ModelData", "busin_jet_a", "busin_jet_m", "load_model", "AC_TYPES", "TABLE_TYPES"]


@dataclass(frozen=True)
class ModelData:
    """Everything the run-time aero model needs about the vehicle.

    Mirrors the variable list saved to ``AlphaModelData.mat`` /
    ``MachModelData.mat``.  ``indep`` is the independent-variable table: angle
    of attack in degrees when ``MODEL == 'Alph'``, Mach number when
    ``MODEL == 'Mach'``.
    """

    ACtype: str
    MODEL: str  # 'Alph', 'Mach', local 'Derivative', or multidimensional 'Imported'

    # Mass and inertial properties
    mSim: float  # Reference mass, kg
    Ixx: float  # Roll moment of inertia, kg-m^2
    Iyy: float  # Pitch moment of inertia, kg-m^2
    Izz: float  # Yaw moment of inertia, kg-m^2
    Ixz: float  # Nose-high(low) product of inertia, kg-m^2

    # Geometric properties
    cBar: float  # Mean aerodynamic chord, m
    b: float  # Wing span, m
    S: float  # Reference area, m^2

    SMsim: float  # Static margin used in the simulation, fraction of mac
    StaticThrust: float  # Maximum static thrust at sea level, N
    epsilon: float  # Induced-drag factor

    indep: np.ndarray  # AlphaTable (deg) or MachTable (-)

    # Longitudinal
    CLTable: np.ndarray
    CLAlphaTable: np.ndarray
    CLqHatTable: np.ndarray
    CLdETable: np.ndarray
    CLdFTable: np.ndarray
    CLdSTable: np.ndarray
    CDTable: np.ndarray
    CDAlphaTable: np.ndarray
    CDqHatTable: np.ndarray
    CDdETable: np.ndarray
    CDdFTable: np.ndarray
    CDdSTable: np.ndarray
    CmTable: np.ndarray
    CmAlphaTable: np.ndarray
    CmqHatTable: np.ndarray
    CmdETable: np.ndarray
    CmdFTable: np.ndarray
    CmdSTable: np.ndarray

    # Lateral-directional
    CYBetaTable: np.ndarray
    CYpHatTable: np.ndarray
    CYrHatTable: np.ndarray
    CYdATable: np.ndarray
    CYdRTable: np.ndarray
    CYdASTable: np.ndarray
    ClBetaTable: np.ndarray
    ClpHatTable: np.ndarray
    ClrHatTable: np.ndarray
    CldATable: np.ndarray
    CldRTable: np.ndarray
    CldASTable: np.ndarray
    CnBetaTable: np.ndarray
    CnpHatTable: np.ndarray
    CnrHatTable: np.ndarray
    CndATable: np.ndarray
    CndRTable: np.ndarray
    CndASTable: np.ndarray

    #: Extra geometry retained for reference; not used by the run-time model.
    geometry: dict = field(default_factory=dict, compare=False)
    #: Optional local, dimensional derivative model (no envelope extrapolation).
    reference: object = field(default=None, compare=False, repr=False)
    #: 'legacy_shift' applies -CL*SMsim; 'cg' tables already include c.g. effects.
    moment_reference: str = "legacy_shift"
    #: Alpha drag table: 'parasite' or 'total_baseline' (already includes CLstat²).
    alpha_drag: str = "parasite"
    trim_label: str = "stabilator"  # name of control channel 6 in reports


    @property
    def indep_length(self) -> int:
        """MATLAB's ``AlphaLength`` / ``MachLength``."""
        return int(self.indep.size)


def _business_jet_common() -> dict:
    """Mass, inertia, geometry and thrust shared by both business-jet models."""
    return dict(
        # Typical mass and inertial properties
        mSim=4536.0,  # Reference mass, kg
        Ixx=35926.5,  # Roll moment of inertia, kg-m^2
        Iyy=33940.7,  # Pitch moment of inertia, kg-m^2
        Izz=67085.5,  # Yaw moment of inertia, kg-m^2
        Ixz=3418.17,  # Nose-high(low) product of inertia, kg-m^2
        # Geometric properties
        cBar=2.14,  # Mean aerodynamic chord, m
        b=10.4,  # Wing span, m
        S=21.5,  # Reference area, m^2
        # Maximum static thrust at sea level, N
        StaticThrust=26243.2,
    )


#: Wing/tail planform data used by the Mach build-up and by ClpHat/CnrHat.
_GEOMETRY = dict(
    taperw=0.507,  # Wing taper ratio
    ARw=5.02,  # Wing aspect ratio
    sweepw=13 * 0.01745329,  # Wing quarter-chord sweep angle, rad
    ARh=4.0,  # Horizontal tail aspect ratio
    sweeph=25 * 0.01745329,  # Horizontal tail quarter-chord sweep angle, rad
    ARv=0.64,  # Vertical tail aspect ratio
    sweepv=40 * 0.01745329,  # Vertical tail quarter-chord sweep angle, rad
    lvt=4.72,  # Vertical tail length, m
)


def busin_jet_a() -> ModelData:
    """Business jet, angle-of-attack-dependent, Mach-independent model.

    Smoothed high-angle-of-attack model (~Learjet 23/24).  Coefficients beyond
    about 35 deg are Newtonian estimates from the planform, joined to the
    low-alpha data by cubic fits that match value and slope.
    """
    common = _business_jet_common()
    taperw = _GEOMETRY["taperw"]
    ARw = _GEOMETRY["ARw"]
    lvt = _GEOMETRY["lvt"]
    b = common["b"]

    # Angle of attack, deg
    AlphaTable = np.array(
        [
            -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17,
            18, 19, 20, 21, 22, 23, 24, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70,
            75, 80, 85, 90,
        ],
        dtype=float,
    )
    AlphaR = AlphaTable * np.pi / 180.0
    CosAlphaTable = np.cos(AlphaR)
    CosSqTable = np.cos(AlphaR) * np.cos(AlphaR)
    n = AlphaTable.size

    # --- Longitudinal ----------------------------------------------------
    # Lift coefficients
    CLTable = np.array(
        [
            -0.8681, -0.6870, -0.5348, -0.3536, -0.1797, 0.1101, 0.2899, 0.4638,
            0.6449, 0.7971, 0.9783, 1.0507, 1.1014, 1.1739, 1.2174, 1.2319,
            1.1957, 1.1010, 0.9873, 0.9114, 0.8734, 0.8608, 0.8544, 0.8608,
            0.8734, 0.8861, 0.9494, 1.0506, 1.1495, 1.2407, 1.2916, 1.2946,
            1.2450, 1.1414, 0.9860, 0.7844, 0.5452, 0.2795, 0,
        ],
        dtype=float,
    )
    CLAlphaTable = np.array(  # per rad
        [
            5.1243, 5.0604, 5.1397, 5.4012, 5.8200, 5.8279, 5.3865, 5.1051,
            4.8339, 4.5926, 4.2599, 3.6355, 3.0656, 2.2637, 0.9322, -0.7641,
            -2.5316, -3.6899, -3.7080, -2.8643, -1.8214, -0.9642, -0.3171,
            0.1715, 0.4737, 0.6503, 0.7893, 0.8517, 0.7666, 0.5203, 0.1270,
            -0.3572, -0.8866, -1.4203, -1.9222, -2.3625, -2.7213, -2.9944,
            -3.2028,
        ],
        dtype=float,
    )
    CLqHatTable = np.array(
        [
            5.7722, 5.3116, 5.3132, 5.6591, 7.3898, 7.4838, 5.6367, 5.6575,
            5.3116, 5.3132, 5.3887, 3.9236, 3.9268, 3.6973, 1.8486, -0.6916,
            -4.1722, -6.6423, -6.0431, -3.6303, -1.6128, -0.6056, 0, 0.6056,
            0.8064, 0.8075, 1.0486, 1.2756, 1.2118, 0.8569, 0.7789, 0.6951,
            0.6059, 0.5121, 0.4145, 0.3136, 0.2104, 0.1056, 0.0000,
        ],
        dtype=float,
    )
    CLdETable = 0.5774 * CosAlphaTable
    CLdFTable = 0.859 * CosAlphaTable
    CLdSTable = 2.5 * CLdETable

    # Drag coefficients
    CDTable = np.array(
        [
            0.0870, 0.0689, 0.0508, 0.0363, 0.0268, 0.0254, 0.0268, 0.0363,
            0.0508, 0.0689, 0.0870, 0.1051, 0.1233, 0.1450, 0.1668, 0.1885,
            0.2175, 0.2520, 0.2840, 0.3160, 0.3480, 0.3800, 0.4120, 0.4440,
            0.4760, 0.5080, 0.6680, 0.8280, 1.0168, 1.2587, 1.5246, 1.8030,
            2.0806, 2.3433, 2.5773, 2.7697, 2.9093, 2.9879, 3.0000,
        ],
        dtype=float,
    )
    epsilon = 0.0718  # Induced-drag ("Oswald") factor
    CDAlphaTable = np.zeros(n)
    CDqHatTable = np.zeros(n)
    CDdETable = np.zeros(n)
    CDdFTable = 0.057 * CosSqTable
    CDdSTable = np.zeros(n)

    # Pitching moment coefficients
    CmTable = np.array(
        [
            0.1900, 0.1520, 0.1140, 0.0760, 0.0380, 0, -0.0380, -0.0760,
            -0.1140, -0.1520, -0.1900, -0.2200, -0.2500, -0.2700, -0.3000,
            -0.3350, -0.3700, -0.3800, -0.3700, -0.3000, -0.2600, -0.2400,
            -0.2200, -0.2100, -0.2000, -0.1900, -0.1700, -0.1900, -0.2455,
            -0.3535, -0.4396, -0.5327, -0.6061, -0.6515, -0.6898, -0.7196,
            -0.7400, -0.7502, -0.7500,
        ],
        dtype=float,
    )
    CmAlphaTable = np.array(  # per rad
        [
            -0.7276, -0.8165, -0.9511, -1.0199, -1.0528, -1.0671, -1.0714,
            -1.0671, -1.0514, -1.0184, -1.2681, -1.7389, -1.5871, -1.5155,
            -1.4839, -1.2634, -0.6732, 0.2292, 1.2433, 1.7303, 1.5126, 1.1917,
            0.8909, 0.6045, 0.3323, -0.0191, -0.1805, -0.4406, -0.7042,
            -0.8514, -0.8686, -0.8061, -0.6704, -0.5294, -0.4137, -0.3100,
            -0.2166, -0.1438, -0.1146,
        ],
        dtype=float,
    )
    # MATLAB: SMsim = -CmAlphaTable(1,6)/CLAlphaTable(1,6), i.e. at alpha = 0 deg
    SMsim = -CmAlphaTable[5] / CLAlphaTable[5]
    CmqHatTable = np.array(
        [
            -13.3206, -13.1547, -13.3609, -14.0405, -15.1292, -15.1497,
            -14.0023, -13.2710, -12.5660, -11.9387, -11.0738, -9.4505, -7.9690,
            -5.8845, -2.4231, 1.9863, 6.5809, 9.5918, 9.6390, 7.4458, 4.7346,
            2.5065, 0.8243, -0.4458, -1.2314, -1.6906, -2.0518, -2.2139,
            -1.9928, -1.3524, -0.3301, 0.9287, 2.3047, 3.6921, 4.9969, 6.1415,
            7.0742, 7.7840, 8.3257,
        ],
        dtype=float,
    )
    CmdETable = np.array(
        [
            -1.3841, -1.3858, -1.3893, -1.3814, -1.3731, -1.3749, -1.3730,
            -1.3812, -1.3887, -1.3847, -1.3818, -1.3787, -1.3678, -1.3497,
            -1.3064, -1.2398, -1.1461, -1.0371, -0.9173, -0.7855, -0.6936,
            -0.6249, -0.5745, -0.5320, -0.4908, -0.4597, -0.4378, -0.4142,
            -0.4360, -0.3964, -0.3574, -0.3175, -0.2761, -0.2331, -0.1885,
            -0.1426, -0.0956, -0.0480, 0,
        ],
        dtype=float,
    )
    CmdFTable = 0.114 * CosAlphaTable
    CmdSTable = 2.5 * CmdETable

    # --- Lateral-directional --------------------------------------------
    # Side-force coefficients
    CYBetaTable = np.array(
        [
            -0.5777, -0.5919, -0.6035, -0.6139, -0.6216, -0.6261, -0.6203,
            -0.6106, -0.5967, -0.5781, -0.5502, -0.5156, -0.4801, -0.4398,
            -0.3976, -0.3740, -0.3527, -0.3045, -0.2284, -0.1463, -0.0589,
            0.0222, 0.1005, 0.1644, 0.2228, 0.2863, 0.3636, 0.4055, 0.3731,
            0.3193, 0.2781, 0.2423, 0.2085, 0.1749, 0.1410, 0.1065, 0.0713,
            0.0358, 0,
        ],
        dtype=float,
    )
    CYpHatTable = np.zeros(n)
    CYrHatTable = np.zeros(n)
    CYdATable = -0.00699 * CosSqTable
    CYdRTable = 0.1574 * CosAlphaTable
    CYdASTable = -0.1 * CYdATable

    # Rolling moment coefficients
    ClBetaTable = np.array(
        [
            -0.1777, -0.1744, -0.1713, -0.1686, -0.1664, -0.1649, -0.1642,
            -0.1641, -0.1646, -0.1653, -0.1662, -0.1667, -0.1667, -0.1663,
            -0.1655, -0.1643, -0.1627, -0.1607, -0.1582, -0.1553, -0.1520,
            -0.1482, -0.1439, -0.1390, -0.1335, -0.1274, -0.1207, -0.1133,
            -0.1052, -0.0966, -0.0873, -0.0776, -0.0674, -0.0568, -0.0459,
            -0.0347, -0.0232, -0.0116, -0.0000,
        ],
        dtype=float,
    )
    ClpHatTable = -CLAlphaTable * (1 + 3 * taperw) / (12 * (1 + taperw))
    ClrHatTable = -CLTable * (1 + 3 * taperw) / (12 * (1 + taperw))
    CldATable = np.array(
        [
            0.1225, 0.1342, 0.1376, 0.1381, 0.1380, 0.1377, 0.1374, 0.1366,
            0.1344, 0.1277, 0.1095, 0.0906, 0.0760, 0.0697, 0.0707, 0.0735,
            0.0759, 0.0761, 0.0759, 0.0756, 0.0752, 0.0747, 0.0740, 0.0733,
            0.0722, 0.0706, 0.0679, 0.0645, 0.0604, 0.0558, 0.0507, 0.0453,
            0.0395, 0.0334, 0.0270, 0.0204, 0.0137, 0.0069, 0,
        ],
        dtype=float,
    )
    CldRTable = np.array(
        [
            0.0092, 0.0105, 0.0125, 0.0147, 0.0165, 0.0175, 0.0165, 0.0146,
            0.0123, 0.0101, 0.0083, 0.0068, 0.0054, 0.0042, 0.0031, 0.0022,
            0.0017, 0.0015, 0.0013, 0.0013, 0.0012, 0.0012, 0.0012, 0.0012,
            0.0012, 0.0011, 0.0011, 0.0010, 0.0010, 0.0009, 0.0008, 0.0007,
            0.0006, 0.0005, 0.0004, 0.0003, 0.0002, 0.0001, 0,
        ],
        dtype=float,
    )
    CldASTable = -0.1 * CldATable

    # Yawing moment coefficients
    CnBetaTable = np.array(
        [
            0.1409, 0.1432, 0.1432, 0.1433, 0.1433, 0.1434, 0.1437, 0.1442,
            0.1452, 0.1471, 0.1488, 0.1555, 0.1706, 0.1948, 0.2194, 0.2313,
            0.2319, 0.2305, 0.2243, 0.2033, 0.1661, 0.1357, 0.1178, 0.1080,
            0.1013, 0.0968, 0.0922, 0.0806, 0.0769, 0.0669, 0.0589, 0.0516,
            0.0446, 0.0375, 0.0302, 0.0228, 0.0153, 0.0077, 0,
        ],
        dtype=float,
    )
    CnpHatTable = CLTable * (1 + 3 * taperw) / (12 * (1 + taperw))
    CnrHatTable = CnBetaTable * lvt / b - CLTable * CLTable * 0.4 / (np.pi * ARw)
    CndATable = np.array(
        [
            -0.0015, 0.0006, 0.0013, 0.0013, 0.0013, 0.0014, 0.0012, 0.0011,
            0.0010, 0.0001, -0.0024, -0.0044, -0.0058, -0.0070, -0.0078,
            -0.0085, -0.0091, -0.0095, -0.0097, -0.0098, -0.0099, -0.0099,
            -0.0099, -0.0099, -0.0098, -0.0097, -0.0095, -0.0091, -0.0085,
            -0.0075, -0.0066, -0.0058, -0.0050, -0.0042, -0.0034, -0.0025,
            -0.0017, -0.0009, 0,
        ],
        dtype=float,
    )
    CndRTable = np.array(
        [
            -0.0717, -0.0717, -0.0713, -0.0707, -0.0702, -0.0698, -0.0700,
            -0.0703, -0.0706, -0.0704, -0.0699, -0.0689, -0.0676, -0.0662,
            -0.0648, -0.0635, -0.0622, -0.0613, -0.0608, -0.0604, -0.0601,
            -0.0599, -0.0597, -0.0594, -0.0589, -0.0581, -0.0568, -0.0546,
            -0.0510, -0.0451, -0.0398, -0.0348, -0.0300, -0.0251, -0.0202,
            -0.0153, -0.0102, -0.0051, 0,
        ],
        dtype=float,
    )
    CndASTable = -0.1 * CndATable

    return ModelData(
        ACtype="BusinJetA",
        MODEL="Alph",
        SMsim=float(SMsim),
        epsilon=epsilon,
        indep=AlphaTable,
        CLTable=CLTable,
        CLAlphaTable=CLAlphaTable,
        CLqHatTable=CLqHatTable,
        CLdETable=CLdETable,
        CLdFTable=CLdFTable,
        CLdSTable=CLdSTable,
        CDTable=CDTable,
        CDAlphaTable=CDAlphaTable,
        CDqHatTable=CDqHatTable,
        CDdETable=CDdETable,
        CDdFTable=CDdFTable,
        CDdSTable=CDdSTable,
        CmTable=CmTable,
        CmAlphaTable=CmAlphaTable,
        CmqHatTable=CmqHatTable,
        CmdETable=CmdETable,
        CmdFTable=CmdFTable,
        CmdSTable=CmdSTable,
        CYBetaTable=CYBetaTable,
        CYpHatTable=CYpHatTable,
        CYrHatTable=CYrHatTable,
        CYdATable=CYdATable,
        CYdRTable=CYdRTable,
        CYdASTable=CYdASTable,
        ClBetaTable=ClBetaTable,
        ClpHatTable=ClpHatTable,
        ClrHatTable=ClrHatTable,
        CldATable=CldATable,
        CldRTable=CldRTable,
        CldASTable=CldASTable,
        CnBetaTable=CnBetaTable,
        CnpHatTable=CnpHatTable,
        CnrHatTable=CnrHatTable,
        CndATable=CndATable,
        CndRTable=CndRTable,
        CndASTable=CndASTable,
        geometry=dict(_GEOMETRY),
        **common,
    )


def busin_jet_m() -> ModelData:
    """Business jet, Mach-dependent, low-angle-of-attack model.

    Low-alpha coefficients from [B-1], with compressibility applied through the
    Prandtl factor (drag) and the modified Helmbold equation (lifting-surface
    slopes), each normalised to its incompressible value.
    """
    common = _business_jet_common()
    ARw, sweepw = _GEOMETRY["ARw"], _GEOMETRY["sweepw"]
    ARh, sweeph = _GEOMETRY["ARh"], _GEOMETRY["sweeph"]
    ARv, sweepv = _GEOMETRY["ARv"], _GEOMETRY["sweepv"]

    MachTable = np.array(
        [
            0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.725, 0.75, 0.76,
            0.77, 0.78, 0.79, 0.8, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87,
            0.88, 0.89, 0.9,
        ],
        dtype=float,
    )
    n = MachTable.size

    # --- Mach effects ----------------------------------------------------
    Mach = MachTable
    PrFac = 1.0 / np.sqrt(1.0 - Mach**2)  # Prandtl factor
    # Modified Helmbold equation, one per lifting surface
    WingMach = 1.0 / (
        1.0
        + np.sqrt(
            1.0 + ((ARw / (2 * np.cos(sweepw))) ** 2) * (1 - Mach**2 * np.cos(sweepw))
        )
    )
    HorizTailMach = 1.0 / (
        1.0
        + np.sqrt(
            1.0 + ((ARh / (2 * np.cos(sweeph))) ** 2) * (1 - Mach**2 * np.cos(sweeph))
        )
    )
    VertTailMach = 1.0 / (
        1.0
        + np.sqrt(
            1.0 + ((ARv / (2 * np.cos(sweepv))) ** 2) * (1 - Mach**2 * np.cos(sweepv))
        )
    )
    WingMach = WingMach / WingMach[0]
    HorizTailMach = HorizTailMach / HorizTailMach[0]
    VertTailMach = VertTailMach / VertTailMach[0]

    # --- Longitudinal ----------------------------------------------------
    # Compressible lift coefficients
    CLTable = 0.0747 * WingMach  # Zero-AoA lift coefficient
    CLAlphaTable = 5.8279 * WingMach  # Lift slope, per rad
    CLqHatTable = 7.4838 * WingMach  # Pitch-rate effect, per rad/s
    CLdETable = 0.5774 * WingMach  # Elevator effect, per rad
    CLdFTable = 0.859 * WingMach  # Wing flap effect, per rad
    CLdSTable = 2.5 * CLdETable

    # Compressible drag coefficients
    CDTable = 0.0254 * PrFac  # Parasite drag coefficient
    epsilon = 0.0718  # Induced-drag factor
    CDAlphaTable = np.zeros(n)
    CDqHatTable = np.zeros(n)
    CDdETable = np.zeros(n)
    CDdFTable = 0.057 * PrFac  # Wing flap effect, per rad
    CDdSTable = np.zeros(n)  # Stabilator effect, per rad

    # Compressible pitch moment coefficients
    CmTable = -0.0006 * HorizTailMach  # Zero-AoA moment coefficient
    CmAlphaTable = -1.0671 * HorizTailMach  # Static stability, per rad
    CmqHatTable = -15.1292 * HorizTailMach  # Pitch-rate + alpha-rate, per rad/s
    SMsim = -CmAlphaTable[0] / CLAlphaTable[0]
    CmdETable = -1.3749 * HorizTailMach  # Elevator effect, per rad
    CmdFTable = 0.114 * HorizTailMach  # Wing flap effect, per rad
    CmdSTable = 2.5 * CmdETable  # Stabilator effect, per rad

    # --- Lateral-directional --------------------------------------------
    CYBetaTable = -0.6261 * VertTailMach  # Side-force slope, per rad
    CYpHatTable = np.zeros(n)
    CYrHatTable = np.zeros(n)
    CYdATable = -0.00699 * WingMach  # Aileron effect, per rad
    CYdRTable = 0.1574 * VertTailMach  # Rudder effect, per rad
    CYdASTable = -0.1 * CYdATable  # Asymmetric spoiler effect, per rad

    ClBetaTable = -0.1649 * WingMach  # Dihedral effect, per rad
    ClpHatTable = -0.8124 * WingMach
    ClrHatTable = -0.0104 * WingMach
    CldATable = 0.1377 * WingMach  # Aileron effect, per rad
    CldRTable = 0.0175 * WingMach  # Rudder effect, per rad
    CldASTable = -0.1 * CldATable  # Asymmetric spoiler effect, per rad

    CnBetaTable = 0.1434 * VertTailMach
    CnpHatTable = 0.0104 * WingMach
    CnrHatTable = 0.0649 * VertTailMach
    CndATable = 0.0014 * WingMach
    CndRTable = -0.0698 * VertTailMach
    CndASTable = -0.1 * CndATable

    return ModelData(
        ACtype="BusinJetM",
        MODEL="Mach",
        SMsim=float(SMsim),
        epsilon=epsilon,
        indep=MachTable,
        CLTable=CLTable,
        CLAlphaTable=CLAlphaTable,
        CLqHatTable=CLqHatTable,
        CLdETable=CLdETable,
        CLdFTable=CLdFTable,
        CLdSTable=CLdSTable,
        CDTable=CDTable,
        CDAlphaTable=CDAlphaTable,
        CDqHatTable=CDqHatTable,
        CDdETable=CDdETable,
        CDdFTable=CDdFTable,
        CDdSTable=CDdSTable,
        CmTable=CmTable,
        CmAlphaTable=CmAlphaTable,
        CmqHatTable=CmqHatTable,
        CmdETable=CmdETable,
        CmdFTable=CmdFTable,
        CmdSTable=CmdSTable,
        CYBetaTable=CYBetaTable,
        CYpHatTable=CYpHatTable,
        CYrHatTable=CYrHatTable,
        CYdATable=CYdATable,
        CYdRTable=CYdRTable,
        CYdASTable=CYdASTable,
        ClBetaTable=ClBetaTable,
        ClpHatTable=ClpHatTable,
        ClrHatTable=ClrHatTable,
        CldATable=CldATable,
        CldRTable=CldRTable,
        CldASTable=CldASTable,
        CnBetaTable=CnBetaTable,
        CnpHatTable=CnpHatTable,
        CnrHatTable=CnrHatTable,
        CndATable=CndATable,
        CndRTable=CndRTable,
        CndASTable=CndASTable,
        geometry=dict(_GEOMETRY),
        **common,
    )


# The jet-trainer tables come from the ModelBuildJT.m port, which imports
# ModelData from here; the imports are deferred to keep the cycle from closing.
def _jet_train_a() -> ModelData:
    from .modelbuild_jt import jet_train_a

    return jet_train_a()


def _jet_train_m() -> ModelData:
    from .modelbuild_jt import jet_train_m

    return jet_train_m()


def _mb339() -> ModelData:
    from .mb339 import mb339_model

    return mb339_model()


def _b747_pa() -> ModelData:
    from .reference_aircraft import reference_model
    return reference_model("B747_PA")


def _f104_pa() -> ModelData:
    from .reference_aircraft import reference_model
    return reference_model("F104_PA")


#: Aircraft types this port can build.
AC_TYPES = {
    "BusinJetA": busin_jet_a,
    "BusinJetM": busin_jet_m,
    "JetTrainA": _jet_train_a,
    "JetTrainM": _jet_train_m,
    "MB339": _mb339,
    "B747_PA": _b747_pa,
    "F104_PA": _f104_pa,
}

# The original envelope exercises require tabulated aerodynamic databases.
TABLE_TYPES = {k:v for k,v in AC_TYPES.items() if k not in ("B747_PA", "F104_PA")}


def load_model(actype: str) -> ModelData:
    """Return the :class:`ModelData` for ``actype``.

    Replaces ``load('AlphaModelData.mat')`` / ``load('MachModelData.mat')``.
    The jet-trainer tables are built on first use by
    :mod:`flightv2.modelbuild_jt` and cached.
    """
    if actype in AC_TYPES:
        return AC_TYPES[actype]()
    raise ValueError(
        f"unknown ACtype {actype!r}; available: " + ", ".join(sorted(AC_TYPES))
    )
