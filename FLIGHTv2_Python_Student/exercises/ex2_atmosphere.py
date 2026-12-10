"""Exercise 2 -- the standard atmosphere.

Every aerodynamic force in the simulation is proportional to dynamic pressure,
and dynamic pressure depends on air density.  Density in turn depends on how
high you are, through the 1976 U.S. Standard Atmosphere.

WHAT YOU WRITE
    A table lookup with two different interpolation rules, because the two
    groups of quantities behave differently with altitude:

      * Temperature and speed of sound vary roughly LINEARLY inside each layer
        of the atmosphere, so interpolate them linearly -- but in GEOPOTENTIAL
        altitude, which corrects for gravity weakening as you climb.

      * Pressure and density fall off roughly EXPONENTIALLY, so a linear
        interpolation between table points would be visibly wrong over a
        2500 m gap.  Fit an exponential through the bracketing pair instead,
        in GEOMETRIC altitude.

    This exercise implements the original approximate table; the simulation
    uses the exact 1976 standard. check(table_atmos=...) grades this table.
    The tables are given below.  Do not extrapolate: outside the tabulated
    range the honest answer is NaN, not a guess.

HOW TO CHECK YOUR WORK
    python exercises/ex2_atmosphere.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flightv2.matlab import interp1  # noqa: E402  linear, NaN outside the range
from flightv2.teaching import check  # noqa: E402

# --- Tabulated data, 1976 U.S. Standard Atmosphere ------------------------
Z = np.array([-1000, 0, 2500, 5000, 10000, 11100, 15000, 20000, 47400, 51000], float)
H = np.array([-1000, 0, 2499, 4996, 9984, 11081, 14965, 19937, 47049, 50594], float)
PPO = np.array([1, 1, 0.737, 0.533, 0.262, 0.221, 0.12, 0.055, 0.0011, 0.0007], float)
RRO = np.array([1, 1, 0.781, 0.601, 0.338, 0.293, 0.159, 0.073, 0.0011, 0.0007], float)
T = np.array([288.15, 288.15, 271.906, 255.676, 223.252, 216.65, 216.65, 216.65,
              270.65, 270.65], float)
A = np.array([340.294, 340.294, 330.563, 320.545, 299.532, 295.069, 295.069,
              295.069, 329.799, 329.799], float)

R_EARTH = 6367435.0  # Mean radius of the Earth, m
DENS_SL = 1.225  # Air density at sea level, kg/m^3
PRES_SL = 101300.0  # Air pressure at sea level, N/m^2


def atmos(geom_alt):
    """Return ``(airDens, airPres, temp, soundSpeed)`` at ``geom_alt`` metres.

    Units: kg/m^3, N/m^2, K, m/s.  Positive altitude is up.
    """
    geom_alt = float(geom_alt)

    # ==================================================================
    # YOUR CODE STARTS HERE
    # ==================================================================

    # Geopotential altitude: the altitude an unchanging gravity would need in
    # order to give the same potential energy as the real, weakening one.
    geop_alt = 0.0

    # Linear interpolation in geopotential altitude.
    # interp1(x_table, y_table, x_query) is available and returns NaN outside.
    temp = 0.0
    sound_speed = 0.0

    # Exponential interpolation in geometric altitude.  Find the pair of table
    # points that brackets geom_alt, fit ratio = ratio[k-1] * exp(beta * dz)
    # through them, and evaluate it.  Multiply the ratio by the sea-level value.
    air_pres = 0.0
    air_dens = 0.0

    # ==================================================================
    # YOUR CODE ENDS HERE
    # ==================================================================

    return air_dens, air_pres, temp, sound_speed


def self_test(fn):
    """Sea level is the one condition you can check against memory."""
    dens, pres, temp, a = fn(0.0)
    for name, got, want in [
        ("density, kg/m^3", dens, 1.225),
        ("pressure, N/m^2", pres, 101300.0),
        ("temperature, K", temp, 288.15),
        ("speed of sound, m/s", a, 340.294),
    ]:
        mark = "ok  " if np.isclose(got, want) else "FAIL"
        print(f"  {mark} sea-level {name}: {got:.6g} (want {want:g})")


if __name__ == "__main__":
    print("Sea level:")
    self_test(atmos)
    print()
    check(table_atmos=atmos)
