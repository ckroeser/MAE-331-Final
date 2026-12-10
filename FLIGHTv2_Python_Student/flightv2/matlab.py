"""MATLAB-compatibility shims used by the FLIGHTv2 port.

The MATLAB original leans on a handful of built-ins whose semantics differ from
the closest NumPy/SciPy equivalent.  Each shim below reproduces the MATLAB
behaviour that FLIGHTv2 actually depends on -- most importantly ``interp1``,
which returns NaN outside the tabulated range where ``numpy.interp`` silently
clamps to the end points.  Preserving the NaN is deliberate: an aerodynamic
table lookup running off the end of its Mach or alpha table is a modelling
error, and the MATLAB run makes that loud rather than quietly extrapolating.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "interp1",
    "pchip1",
    "esort",
    "numjac",
    "num2str",
    "num2str_vector",
    "cubic_fit",
]


def interp1(x_tab, y_tab, xq):
    """MATLAB ``interp1(X, Y, XQ)`` -- linear, NaN outside ``[X(1), X(end)]``.

    ``y_tab`` may be 1-D (one tabulated curve) or 2-D with one *column* per
    curve, matching MATLAB's column-wise convention.  For 2-D ``y_tab`` and
    scalar ``xq`` the result is a 1-D array with one entry per column, which is
    how ``interp1(tuHis, deluHis, t)`` produces the control increment vector.
    """
    x_tab = np.asarray(x_tab, dtype=float).ravel()
    y_tab = np.asarray(y_tab, dtype=float)
    if y_tab.ndim == 1:
        y_cols = y_tab[:, None]
        squeeze_cols = True
    else:
        y_cols = y_tab
        squeeze_cols = False
    if y_cols.shape[0] != x_tab.size:
        raise ValueError(
            f"interp1: Y has {y_cols.shape[0]} rows but X has {x_tab.size} points"
        )

    xq_arr = np.asarray(xq, dtype=float)
    scalar_query = xq_arr.ndim == 0
    q = np.atleast_1d(xq_arr).ravel()

    out = np.empty((q.size, y_cols.shape[1]), dtype=float)
    for j in range(y_cols.shape[1]):
        out[:, j] = np.interp(q, x_tab, y_cols[:, j])
    # MATLAB returns NaN rather than extrapolating (or clamping, as np.interp
    # does) outside the tabulated range.
    outside = (q < x_tab[0]) | (q > x_tab[-1]) | np.isnan(q)
    out[outside, :] = np.nan

    if squeeze_cols and scalar_query:
        return float(out[0, 0])
    if squeeze_cols:
        return out[:, 0]
    if scalar_query:
        return out[0, :]
    return out


def pchip1(x_tab, y_tab, xq):
    """MATLAB ``interp1(X, Y, XQ, 'pchip')`` -- shape-preserving cubic.

    Used only for the fixed-interval resampling of the state history.
    """
    from scipy.interpolate import PchipInterpolator

    x_tab = np.asarray(x_tab, dtype=float).ravel()
    y_tab = np.asarray(y_tab, dtype=float)
    return PchipInterpolator(x_tab, y_tab, axis=0, extrapolate=True)(
        np.asarray(xq, dtype=float)
    )


def esort(eigenvalues):
    """MATLAB ``esort`` -- continuous-time eigenvalue sort, most unstable first.

    Ordering is by descending real part, which is what ``NatFreq.m`` relies on
    to walk the modes from least to most stable.
    """
    ev = np.asarray(eigenvalues)
    return ev[np.argsort(-ev.real, kind="stable")]


def numjac(fun, t, y, fty, thresh, method="forward"):
    """Numerical Jacobian ``dF/dy``, standing in for MATLAB's ``numjac``.

    ``method='forward'`` reproduces MATLAB's *first-call* behaviour: an initial
    ``fac`` of ``sqrt(eps)`` and the increment
    ``del = (y + fac*max(|y|, thresh)) - y``, evaluated as written so the step
    is exactly representable.  MATLAB's ``numjac`` may then refine ``fac`` when
    a column's difference looks like pure round-off; with the well-scaled
    twelfth-order state used here that refinement does not trigger, so the
    columns agree.  ``method='central'`` uses the same increment in a central
    difference -- more accurate, and what ``LinModelv2.m``'s own header comment
    describes.

    Returns the ``(len(fty), len(y))`` Jacobian.
    """
    y = np.asarray(y, dtype=float).ravel()
    fty = np.asarray(fty, dtype=float).ravel()
    thresh = np.broadcast_to(np.asarray(thresh, dtype=float).ravel(), y.shape)

    fac = math.sqrt(np.finfo(float).eps)
    facmax = 0.1
    yscale = np.maximum(np.abs(y), thresh)

    dfdy = np.empty((fty.size, y.size), dtype=float)
    for j in range(y.size):
        # Evaluate the increment the way MATLAB does, so that adding it back to
        # y(j) is exact in floating point.
        f_j = fac
        delta = (y[j] + f_j * yscale[j]) - y[j]
        while delta == 0.0 and f_j < facmax:
            f_j = min(100.0 * f_j, facmax)
            delta = (y[j] + f_j * yscale[j]) - y[j]
        if delta == 0.0:
            delta = thresh[j]

        if method == "forward":
            y_del = y.copy()
            y_del[j] = y[j] + delta
            f_del = np.asarray(fun(t, y_del), dtype=float).ravel()
            dfdy[:, j] = (f_del - fty) / delta
        elif method == "central":
            y_plus = y.copy()
            y_plus[j] = y[j] + delta
            y_minus = y.copy()
            y_minus[j] = y[j] - delta
            f_plus = np.asarray(fun(t, y_plus), dtype=float).ravel()
            f_minus = np.asarray(fun(t, y_minus), dtype=float).ravel()
            dfdy[:, j] = (f_plus - f_minus) / (2.0 * delta)
        else:
            raise ValueError(f"numjac: unknown method {method!r}")

    return dfdy


def num2str(value, fmt=None):
    """MATLAB ``num2str`` for a real scalar.

    MATLAB picks ``%.*g`` with precision ``max(floor(log10(|x|)) + 5, 5)``, so
    ``pi`` prints as ``3.1416`` while ``1234.5678`` keeps all eight digits.
    Reproduced here only so the console transcript matches the original run.
    """
    if fmt is not None:
        return fmt % value
    x = float(value)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == 0.0:
        return "0"
    precision = max(int(math.floor(math.log10(abs(x)))) + 5, 5)
    return f"%.{precision}g" % x


def num2str_vector(values) -> str:
    """MATLAB ``num2str`` applied to a row vector.

    MATLAB pads every element to a common width; this joins the per-element
    representations with two spaces instead, which reads the same but does not
    reproduce the column alignment.
    """
    return "  ".join(num2str(v) for v in np.asarray(values, dtype=float).ravel())


def cubic_fit(x, y):
    """CubicFit.m -- cubic through two points with both slopes prescribed.

    ``x`` is ``[x1, x2]`` and ``y`` is ``[y(x1), y(x2), dy/dx(x1), dy/dx(x2)]``.
    Returns the coefficients ``a`` of ``a[0] + a[1] x + a[2] x^2 + a[3] x^3``.
    Used to bridge the transonic region and the stall-to-post-stall region,
    matching values and slopes at the interior points.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    X = np.array(
        [
            [1.0, x[0], x[0] ** 2, x[0] ** 3],
            [1.0, x[1], x[1] ** 2, x[1] ** 3],
            [0.0, 1.0, 2 * x[0], 3 * x[0] ** 2],
            [0.0, 1.0, 2 * x[1], 3 * x[1] ** 2],
        ]
    )
    return np.linalg.solve(X, y)
