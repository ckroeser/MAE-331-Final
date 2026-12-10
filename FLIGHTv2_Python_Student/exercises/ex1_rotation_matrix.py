"""Exercise 1 -- the rotation matrix.

Almost every quantity in flight dynamics is measured in one of two frames: the
Earth-relative frame, where gravity points straight down and the flight path is
described, and the body frame, where the aerodynamic forces act and the
instruments are mounted.  The direction-cosine matrix is what carries a vector
from one to the other.

WHAT YOU WRITE
    The nine elements of the Earth-to-body rotation matrix, given the three
    Euler angles.  Build it as three successive rotations -- yaw about z, then
    pitch about the new y, then roll about the new x -- and multiply them out,
    or write the product directly.

WATCH THE DIRECTION
    This matrix takes a vector expressed in EARTH axes and returns it in BODY
    axes.  Many textbooks tabulate the transpose.  If your matrix is the
    transpose of the expected answer, the diagonal will match and the
    off-diagonal terms will be swapped in pairs -- that is the giveaway.

HOW TO CHECK YOUR WORK
    python exercises/ex1_rotation_matrix.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flightv2.teaching import check, fly  # noqa: E402


def dcm(phi, theta, psi):
    """Earth-to-body rotation matrix for roll ``phi``, pitch ``theta``, yaw ``psi``.

    All three angles are in radians.  Returns a 3x3 array.
    """
    # ==================================================================
    # YOUR CODE STARTS HERE
    # ==================================================================
    H = np.zeros((3, 3))

    H[0, 0] = 0.0
    H[0, 1] = 0.0
    H[0, 2] = 0.0

    H[1, 0] = 0.0
    H[1, 1] = 0.0
    H[1, 2] = 0.0

    H[2, 0] = 0.0
    H[2, 1] = 0.0
    H[2, 2] = 0.0

    return H
    # ==================================================================
    # YOUR CODE ENDS HERE
    # ==================================================================


def self_test(H_of):
    """Two properties your matrix must have, whatever form you wrote it in.

    A rotation preserves lengths, so H @ H.T is the identity; and it is a
    rotation rather than a reflection, so its determinant is +1, not -1.  If
    these fail, the checker's element-by-element output will not help much --
    fix these first.
    """
    ok = True
    for angles in [(0.0, 0.0, 0.0), (0.4, -0.3, 1.1), (-0.9, 0.8, -2.0)]:
        H = np.asarray(H_of(*angles), dtype=float)
        if not np.allclose(H @ H.T, np.eye(3), atol=1e-12):
            print(f"  not orthogonal at phi,theta,psi = {angles}")
            ok = False
        elif not np.isclose(np.linalg.det(H), 1.0):
            print(f"  determinant is {np.linalg.det(H):+.4f}, should be +1"
                  f" at {angles} -- you may have a reflection, not a rotation")
            ok = False
    print("  orthonormal with determinant +1" if ok else "  properties FAILED")
    return ok


if __name__ == "__main__":
    print("Properties:")
    self_test(dcm)
    print()
    report = check(dcm=dcm)
    if report:
        print("\nAll cases passed. Flying with your rotation matrix...\n")
        from flightv2 import Config

        fly(Config(LINEAR=1), dcm=dcm)
