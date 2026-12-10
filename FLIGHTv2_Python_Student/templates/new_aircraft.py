"""Template: build a model for an aircraft that is not in the library.

Copy this file, put your own numbers in, run it.  It builds a complete
:class:`~flightv2.models.ModelData`, validates it, trims it and flies it.

    python templates/new_aircraft.py

--------------------------------------------------------------------------
WHICH FORM TO USE
--------------------------------------------------------------------------
There are two, and the trailing letter of the aircraft type picks between them.

**Mach-dependent (`MODEL = 'Mach'`) -- use this one unless you need stall.**
Every coefficient is one number at the reference condition, multiplied by a
compressibility factor that comes from the geometry.  Angle of attack enters
linearly through ``CLAlpha`` and ``CmAlpha``.  You need about twenty numbers.
Valid up to the onset of stall, which is where most coursework lives.  This
template uses this form.

**Alpha-dependent (`MODEL = 'Alph'`)** -- every coefficient is a *curve*
against angle of attack, so it can represent stall and post-stall flight out to
90 degrees.  Compressibility is ignored.  You need the same twenty numbers plus
a shape for each curve.  See ``busin_jet_a`` in ``flightv2/models.py`` for the
tabulated version, or ``flightv2/modelbuild_jt.py`` for how to *generate* the
curves from a three-view drawing.

--------------------------------------------------------------------------
WHERE THE NUMBERS COME FROM
--------------------------------------------------------------------------
In rough order of preference:

1. **A published set of derivatives.** NASA technical notes, flight-test
   reports and the appendices of most flight-dynamics textbooks tabulate
   exactly these quantities for real aircraft. Best case: transcribe and go.
2. **A handbook build-up from a three-view.** Estimate lift slopes from aspect
   ratio and sweep, tail contributions from tail volume, damping from tail arm.
   ``flightv2/modelbuild_jt.py`` is a complete worked example.
3. **Scaling a similar aircraft.** Start from whichever model here is closest
   and scale by area, span and tail volume. Crude, but it gets you flying.

WATCH THE SIGN CONVENTIONS. They are not universal, and a derivative copied
from a source that defines the elevator positive trailing-edge-*up* will have
the wrong sign here. The conventions of this simulation are listed in
``flightv2.validate.SIGN_CONVENTIONS``, and the validator checks them.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flightv2.models import ModelData  # noqa: E402
from flightv2.validate import validate_model  # noqa: E402

D2R = np.pi / 180.0


# ==========================================================================
# 1.  GEOMETRY, MASS AND INERTIA
# ==========================================================================
# The numbers below are ILLUSTRATIVE PLACEHOLDERS, in the right ballpark for a
# light single-engine trainer and self-consistent enough to trim and fly. They
# are not measured data for any aircraft and should not be quoted as such.
# Replace every one of them.
NAME = "MyAircraft"

mass = 1100.0        # kg
S = 16.2             # Reference (wing) area, m^2
b = 11.0             # Wing span, m
cBar = 1.50          # Mean aerodynamic chord, m

Ixx = 1300.0         # Roll moment of inertia, kg-m^2
Iyy = 1800.0         # Pitch
Izz = 2900.0         # Yaw
Ixz = 100.0          # Product of inertia (small unless the layout is odd)

StaticThrust = 3000.0  # Maximum thrust at sea level, N

# Planform, used only for the compressibility weighting
wing_AR = b**2 / S
wing_sweep = 2.0 * D2R      # Quarter-chord sweep, rad
htail_AR = 4.0
htail_sweep = 5.0 * D2R
vtail_AR = 1.5
vtail_sweep = 25.0 * D2R


# ==========================================================================
# 2.  THE DERIVATIVES
# ==========================================================================
# One number each, at the reference (incompressible) condition. Per radian
# unless noted. This is the whole aerodynamic model.

# --- Longitudinal ---------------------------------------------------------
CL_0 = 0.20          # Lift coefficient at zero angle of attack
CL_alpha = 4.80      # Lift-curve slope
CL_q = 6.50          # Lift due to pitch rate
CL_dE = 0.43         # Lift due to elevator (trailing edge down is positive)
CL_dF = 0.70         # Lift due to flap

CD_0 = 0.032         # Parasite drag coefficient
oswald = 0.80        # Oswald efficiency factor
CD_dF = 0.030        # Drag due to flap

Cm_0 = 0.00          # Pitching moment at zero angle of attack
Cm_alpha = -0.90     # Static stability: MUST be negative
Cm_q = -12.0         # Pitch damping: MUST be negative
Cm_dE = -1.10        # Elevator power: negative in this convention
Cm_dF = -0.05        # Pitching moment due to flap

# --- Lateral-directional --------------------------------------------------
CY_beta = -0.31      # Side force due to sideslip: MUST be negative
CY_dR = 0.187        # Side force due to rudder

Cl_beta = -0.089     # Dihedral effect: MUST be negative
Cl_p = -0.47         # Roll damping: MUST be negative
Cl_r = 0.096         # Rolling moment due to yaw rate
Cl_dA = 0.178        # Aileron power: MUST be positive
Cl_dR = 0.0147       # Rolling moment due to rudder

Cn_beta = 0.065      # Weathercock stability: MUST be positive
Cn_p = -0.030        # Yawing moment due to roll rate
Cn_r = -0.099        # Yaw damping: MUST be negative
Cn_dA = -0.053       # Adverse yaw from the ailerons
Cn_dR = -0.0657      # Rudder power: negative in this convention

# A stabilator (all-moving tail) is usually a few times more effective than a
# plain elevator. If your aircraft has no stabilator, leave these as the
# elevator values and simply never deflect it.
stabilator_gain = 2.5

# Asymmetric spoilers, if fitted. Zero is a perfectly good answer.
spoiler_gain = 0.0


# ==========================================================================
# 3.  BUILD THE TABLES
# ==========================================================================
# Below here is mechanical: the derivatives above are spread across a Mach
# table using compressibility factors from the geometry. You should not need
# to change any of it.

#: Mach numbers to tabulate. Stop below the drag rise unless you have
#: transonic data -- see modelbuild_jt.py for how to carry it through Mach 1.
MachTable = np.array(
    [0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7], dtype=float
)
n = MachTable.size
zeros = np.zeros(n)


def helmbold(AR, sweep, mach):
    """Modified Helmbold factor, normalised to its incompressible value.

    How much a lifting surface's slope grows with Mach number. Reduces to the
    Prandtl-Glauert factor for an unswept, high-aspect-ratio wing.
    """
    f = 1.0 / (
        1.0 + np.sqrt(1.0 + ((AR / (2 * np.cos(sweep))) ** 2) * (1 - mach**2 * np.cos(sweep)))
    )
    return f / f[0]


prandtl = 1.0 / np.sqrt(1.0 - MachTable**2)   # for drag
wing = helmbold(wing_AR, wing_sweep, MachTable)
htail = helmbold(htail_AR, htail_sweep, MachTable)
vtail = helmbold(vtail_AR, vtail_sweep, MachTable)


def build() -> ModelData:
    """Assemble the ModelData for this aircraft."""
    CLdE = CL_dE * htail
    CmdE = Cm_dE * htail
    CYdA = zeros.copy()
    CndA = Cn_dA * wing

    return ModelData(
        ACtype=NAME,
        MODEL="Mach",
        mSim=mass,
        Ixx=Ixx,
        Iyy=Iyy,
        Izz=Izz,
        Ixz=Ixz,
        cBar=cBar,
        b=b,
        S=S,
        # Static margin, as a fraction of the mean aerodynamic chord
        SMsim=-Cm_alpha / CL_alpha,
        moment_reference="cg",  # entered moment derivatives are already about this c.g.
        StaticThrust=StaticThrust,
        epsilon=1.0 / (np.pi * oswald * wing_AR),
        indep=MachTable,
        # --- Longitudinal ---
        CLTable=CL_0 * wing,
        CLAlphaTable=CL_alpha * wing,
        CLqHatTable=CL_q * wing,
        CLdETable=CLdE,
        CLdFTable=CL_dF * wing,
        CLdSTable=stabilator_gain * CLdE,
        CDTable=CD_0 * prandtl,
        CDAlphaTable=zeros.copy(),
        CDqHatTable=zeros.copy(),
        CDdETable=zeros.copy(),
        CDdFTable=CD_dF * prandtl,
        CDdSTable=zeros.copy(),
        CmTable=Cm_0 * htail,
        CmAlphaTable=Cm_alpha * htail,
        CmqHatTable=Cm_q * htail,
        CmdETable=CmdE,
        CmdFTable=Cm_dF * htail,
        CmdSTable=stabilator_gain * CmdE,
        # --- Lateral-directional ---
        CYBetaTable=CY_beta * vtail,
        CYpHatTable=zeros.copy(),
        CYrHatTable=zeros.copy(),
        CYdATable=CYdA,
        CYdRTable=CY_dR * vtail,
        CYdASTable=spoiler_gain * CYdA,
        ClBetaTable=Cl_beta * wing,
        ClpHatTable=Cl_p * wing,
        ClrHatTable=Cl_r * wing,
        CldATable=Cl_dA * wing,
        CldRTable=Cl_dR * vtail,
        CldASTable=spoiler_gain * Cl_dA * wing,
        CnBetaTable=Cn_beta * vtail,
        CnpHatTable=Cn_p * wing,
        CnrHatTable=Cn_r * vtail,
        CndATable=CndA,
        CndRTable=Cn_dR * vtail,
        CndASTable=spoiler_gain * CndA,
    )


# ==========================================================================
# 4.  CHECK IT, THEN FLY IT
# ==========================================================================
if __name__ == "__main__":
    model = build()

    print("VALIDATION")
    print("==========")
    report = validate_model(
        model,
        conditions=[(1500.0, "TASm", 55.0), (3000.0, "TASm", 65.0)],
    )

    if not report:
        print("\nFix the errors above before flying.")
        raise SystemExit(1)

    # Register it so the rest of the library can find it by name, then fly.
    from flightv2 import Config, load_model  # noqa: E402
    from flightv2.models import AC_TYPES  # noqa: E402
    from flightv2.teaching import fly  # noqa: E402

    AC_TYPES[NAME] = build

    print("\n\nFLIGHT")
    print("======")
    delu = np.zeros(7)
    delu[0] = -1.0 * D2R          # a 1-degree elevator step, as a test input
    fly(
        Config(ACtype=NAME, ALTITUDE=1500.0, Vunit="TASm", VELOCITY=55.0,
               LINEAR=1, tf=30.0, delu=delu),
        plots=False,
    )
    print("\nAdd `plots=True` above to see the figures.")
