"""Atmos.m -- air properties for FLIGHT, from the exact 1976 standard.

Stengel's ``Atmos.m`` interpolates a ten-point table: temperature and speed of
sound linearly in *geopotential* altitude, density and pressure exponentially
in *geometric* altitude.  It is fast, it is what the MATLAB source does, and it
is wrong by up to about 0.9% in density at mid altitude, because the tabulated
ratios are quoted to three figures and the exponential fit between them is only
an approximation to the real profile.

That error does not matter much numerically.  It matters pedagogically: MAE 331
derives the 1976 standard from hydrostatic equilibrium and the perfect gas law
in Unit 1, and ``ussa1976.py`` is that derivation's product.  If ``Atmos.m``
kept its own table, the density a student derives by hand in Unit 1 would not
be the density their aeroplane flies in during Unit 4 -- two atmospheres in one
course, disagreeing in the third figure, for no reason anyone could defend.

So :func:`atmos` now evaluates the exact model.  The return signature is
unchanged, so every caller in the package is unaffected.

The original table is kept below as :data:`STENGEL_TABLE`.  It is not used for
anything here; it is retained so the stability lab can plot the two against
each other and show what interpolating a coarse table costs.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .ussa1976 import Z_MAX, atmosphere as _exact

__all__ = ["AtmosState", "atmos", "STENGEL_TABLE", "Z_MAX", "table_atmos"]


#: The ten-point table from Stengel's Atmos.m, retained for comparison only.
#: Columns: geometric altitude [m], geopotential altitude [m], p/p_SL,
#: rho/rho_SL, temperature [K], speed of sound [m/s].
STENGEL_TABLE = {
    "Z": np.array([-1000, 0, 2500, 5000, 10000, 11100, 15000, 20000, 47400, 51000], float),
    "H": np.array([-1000, 0, 2499, 4996, 9984, 11081, 14965, 19937, 47049, 50594], float),
    "p_ratio": np.array([1, 1, 0.737, 0.533, 0.262, 0.221, 0.12, 0.055, 0.0011, 0.0007], float),
    "rho_ratio": np.array([1, 1, 0.781, 0.601, 0.338, 0.293, 0.159, 0.073, 0.0011, 0.0007], float),
    "T": np.array(
        [288.15, 288.15, 271.906, 255.676, 223.252, 216.65, 216.65, 216.65, 270.65, 270.65],
        float,
    ),
    "a": np.array(
        [340.294, 340.294, 330.563, 320.545, 299.532, 295.069, 295.069, 295.069,
         329.799, 329.799],
        float,
    ),
}


class AtmosState(NamedTuple):
    """MATLAB return order: ``[airDens, airPres, temp, soundSpeed]``."""

    airDens: float  # kg/m^3
    airPres: float  # N/m^2
    temp: float  # K
    soundSpeed: float  # m/s


def atmos(geom_alt: float) -> AtmosState:
    """Air density, pressure, temperature and speed of sound at ``geom_alt``.

    Parameters
    ----------
    geom_alt:
        Geometric altitude, m, positive up.

    Notes
    -----
    The 1976 standard is defined from sea level to 86 km.  An aircraft on the
    ground can dip a little below zero while the integrator is deciding it has
    landed, so altitudes below sea level are evaluated at sea level rather than
    raising -- the terminal event in :func:`~flightv2.equations_of_motion.event`
    is what stops the run.  Above 86 km this raises, as the old table did above
    its own ceiling.
    """
    geom_alt = float(geom_alt)

    if not np.isfinite(geom_alt):
        raise ValueError("atmos: altitude must be finite")
    if geom_alt > Z_MAX:
        raise ValueError(
            f"atmos: geometric altitude {geom_alt:g} m is above the "
            f"{Z_MAX:g} m ceiling of the 1976 standard atmosphere"
        )

    a = _exact(max(geom_alt, 0.0))

    return AtmosState(float(a["rho"]), float(a["p"]), float(a["T"]), float(a["a"]))


def table_atmos(geom_alt: float) -> AtmosState:
    """Stengel's original interpolation, used to grade exercise 2 only.

    The flight simulation uses atmos(), the exact standard. Keeping this
    reference explicit lets students implement the supplied table honestly.
    """
    from .matlab import interp1
    z = float(geom_alt)
    tab = STENGEL_TABLE
    if not np.isfinite(z) or not tab["Z"][0] <= z <= tab["Z"][-1]:
        return AtmosState(*([float("nan")]*4))
    h = 6367435.0*z/(6367435.0+z)
    k = min(max(int(np.searchsorted(tab["Z"], z)), 1), len(tab["Z"])-1)
    dz = tab["Z"][k]-tab["Z"][k-1]
    def exponential(values, scale):
        return scale*values[k-1]*np.exp(np.log(values[k]/values[k-1])*(z-tab["Z"][k-1])/dz)
    return AtmosState(exponential(tab["rho_ratio"],1.225),
                      exponential(tab["p_ratio"],101300.0),
                      float(interp1(tab["H"],tab["T"],h)),
                      float(interp1(tab["H"],tab["a"],h)))
