"""DCM.m / RMQ.m / WindField.m -- rotation matrices and the wind field.

Ports of DCM.m, RMQ.m and WindField.m (Copyright 2023 by Robert F. Stengel).
Both rotation matrices take the Earth-relative frame to body axes, so the
transpose carries body-axis vectors back to Earth-relative components.
"""

from __future__ import annotations

import numpy as np

from .matlab import interp1

__all__ = ["dcm", "rmq", "wind_field", "WINDH", "WINDX", "WINDY", "WINDZ"]


def dcm(phi: float, theta: float, psi: float) -> np.ndarray:
    """Earth-to-body-axis rotation (direction-cosine) matrix from Euler angles.

    Parameters
    ----------
    phi, theta, psi:
        Roll, pitch and yaw angle, rad.
    """
    sin_r, cos_r = np.sin(phi), np.cos(phi)
    sin_p, cos_p = np.sin(theta), np.cos(theta)
    sin_y, cos_y = np.sin(psi), np.cos(psi)

    return np.array(
        [
            [cos_p * cos_y, cos_p * sin_y, -sin_p],
            [
                sin_r * sin_p * cos_y - cos_r * sin_y,
                sin_r * sin_p * sin_y + cos_r * cos_y,
                sin_r * cos_p,
            ],
            [
                cos_r * sin_p * cos_y + sin_r * sin_y,
                cos_r * sin_p * sin_y - sin_r * cos_y,
                cos_r * cos_p,
            ],
        ],
        dtype=float,
    )


def rmq(q1: float, q2: float, q3: float, q4: float) -> np.ndarray:
    """Earth-to-body-axis rotation matrix from the quaternion ``[q1 q2 q3 q4]``.

    ``q4`` is the ``cos(Euler)`` component.
    """
    return np.array(
        [
            [
                q1**2 - q2**2 - q3**2 + q4**2,
                2 * (q1 * q2 + q3 * q4),
                2 * (q1 * q3 - q2 * q4),
            ],
            [
                2 * (q1 * q2 - q3 * q4),
                -(q1**2) + q2**2 - q3**2 + q4**2,
                2 * (q2 * q3 + q1 * q4),
            ],
            [
                2 * (q1 * q3 + q2 * q4),
                2 * (q2 * q3 - q1 * q4),
                -(q1**2) - q2**2 + q3**2 + q4**2,
            ],
        ],
        dtype=float,
    )


#: Wind-field tabulation height, m.  The first point sits at negative altitude
#: so that a lookup at exactly zero altitude stays inside the table.
WINDH = np.array([-10, 0, 100, 200, 500, 1000, 2000, 4000, 8000, 16000], float)
#: Northerly wind, m/s
WINDX = np.zeros(10)
#: Easterly wind, m/s
WINDY = np.zeros(10)
#: Vertical wind, m/s
WINDZ = np.zeros(10)


def wind_field(height: float, phir: float, thetar: float, psir: float) -> np.ndarray:
    """Body-axis wind components at ``height``, interpolated linearly.

    Returns the 3-vector ``windb``.  The stock tables are identically zero; edit
    :data:`WINDX`, :data:`WINDY`, :data:`WINDZ` to fly through a shear.
    """
    if not np.isfinite(height):
        raise ValueError("Wind lookup height must be finite")
    if not any(np.any(component) for component in (WINDX,WINDY,WINDZ)):
        return np.zeros(3)
    winde = np.array(
        [
            interp1(WINDH, WINDX, height),
            interp1(WINDH, WINDY, height),
            interp1(WINDH, WINDZ, height),
        ],
        dtype=float,
    )  # Earth-relative frame
    return dcm(phir, thetar, psir) @ winde  # Body-axis frame


def euler_to_quaternion(phi, theta, psi):
    """Scalar-last unit quaternion for a 3-2-1 attitude, including 180 degrees."""
    cr,sr=np.cos(phi/2),np.sin(phi/2)
    cp,sp=np.cos(theta/2),np.sin(theta/2)
    cy,sy=np.cos(psi/2),np.sin(psi/2)
    return np.array([sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy,
                     cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy])
