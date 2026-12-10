"""Identifying modes from a simulated time history.

The linear model gives the natural frequencies and damping ratios directly, as
eigenvalues.  These functions recover the same numbers the other way round --
from the response of the nonlinear simulation -- which is what you would have to
do with flight-test data, and which is the check that the linear model actually
describes the aircraft it was linearised from.

Two estimators for an oscillation:

:func:`damped_mode_from_peaks`
    The log-decrement method.  Measure the spacing and the height of successive
    peaks; the spacing gives the damped period and the ratio gives the damping.
    This is what you would do by hand on a strip chart, and it needs several
    clean peaks -- so it is accurate for a lightly damped mode like the Dutch
    roll and rough for a heavily damped one like the short period, which is
    down to about an eighth of its amplitude after a single cycle.

:func:`damped_mode_by_fit`
    Least squares against ``A exp(-zeta*wn*t) cos(wd*t + phi) + c``.  Uses every
    sample rather than just the peaks, so it stays accurate on a heavily damped
    mode.  Seed it from the log-decrement estimate.

and one for a non-oscillatory mode:

:func:`first_order_time_constant`
    Straight-line fit to the logarithm of a decaying quantity, for roll
    subsidence and the spiral.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = [
    "ModeEstimate",
    "damped_mode_from_peaks",
    "damped_mode_by_fit",
    "first_order_time_constant",
]


class ModeEstimate(NamedTuple):
    """Second-order parameters recovered from a time history."""

    wn: float  # Undamped natural frequency, rad/s
    zeta: float  # Damping ratio
    period: float  # Damped period, s
    n_peaks: int = 0  # Peaks used, for the log-decrement method

    def __repr__(self) -> str:
        return f"wn {self.wn:.4f} rad/s, zeta {self.zeta:.4f}, T {self.period:.3f} s"


def _window(t, y, tmin, tmax):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = (t >= tmin) & (t <= (t[-1] if tmax is None else tmax))
    return t[mask], y[mask]


def damped_mode_from_peaks(
    t, y, tmin: float = 0.0, tmax: float | None = None, floor: float = 0.01
) -> ModeEstimate | None:
    """Log-decrement estimate from successive peaks of ``y``.

    The damped period is the mean spacing of the peaks.  The logarithmic
    decrement is the mean of ``ln(y_k / y_(k+1))``, and

        zeta = delta / sqrt(4*pi^2 + delta^2),
        wn   = 2*pi / (Td * sqrt(1 - zeta^2)).

    ``floor`` drops peaks smaller than that fraction of the largest, so the
    estimate is not contaminated once the mode has decayed into whatever else
    is left in the response.  Returns ``None`` if fewer than two peaks survive
    -- usually a sign that the window is too short or the mode is too heavily
    damped for this method.
    """
    t, y = _window(t, y, tmin, tmax)
    if len(t) < 3:
        return None
    y = y - y[-1]  # remove the settled value

    peaks = [k for k in range(1, len(y) - 1) if y[k] > y[k - 1] and y[k] >= y[k + 1]]
    threshold = floor * np.max(np.abs(y))
    peaks = [k for k in peaks if y[k] > threshold]
    if len(peaks) < 2:
        return None

    tp, yp = t[peaks], y[peaks]
    period = float(np.mean(np.diff(tp)))
    delta = float(np.mean(np.log(yp[:-1] / yp[1:])))
    zeta = delta / np.sqrt(4 * np.pi**2 + delta**2)
    wn = 2 * np.pi / (period * np.sqrt(1 - zeta**2))
    return ModeEstimate(float(wn), float(zeta), period, len(peaks))


def damped_mode_by_fit(
    t,
    y,
    tmin: float = 0.0,
    tmax: float | None = None,
    seed: tuple[float, float] | None = None,
) -> ModeEstimate | None:
    """Least-squares fit of a decaying sinusoid to ``y``.

    ``seed`` is an optional ``(wn, zeta)`` starting guess -- pass the
    log-decrement estimate when you have one.  Returns ``None`` if the fit does
    not converge.
    """
    from scipy.optimize import curve_fit

    t, y = _window(t, y, tmin, tmax)
    if len(t) < 8 or not np.isfinite(y).all() or np.ptp(y) <= 1e-12*max(1.0,np.max(np.abs(y))):
        return None
    if not np.all(np.diff(t) > 0):
        return None
    t = t - t[0]

    def model(tt, A, wn, zeta, phi, c):
        return A * np.exp(-zeta * wn * tt) * np.cos(
            wn * np.sqrt(max(1 - zeta**2, 1e-9)) * tt + phi
        ) + c

    if seed is None:
        seed = (2 * np.pi / (t[-1] / 3), 0.2)
    p0 = [np.max(np.abs(y - np.mean(y))), seed[0], seed[1], 0.0, float(np.mean(y))]
    try:
        popt, _ = curve_fit(model, t, y, p0=p0, maxfev=40000)
    except (RuntimeError, ValueError):
        return None

    # Normalize frequency sign without changing the fitted exponential rate.
    wn = abs(float(popt[1]))
    zeta = float(popt[2]) * np.sign(popt[1])
    if wn <= 0 or not np.isfinite([wn, zeta]).all() or abs(zeta) >= 1.0:
        return None
    return ModeEstimate(wn, zeta, 2 * np.pi / (wn * np.sqrt(1 - zeta**2)))


def first_order_time_constant(
    t, y, tmin: float = 0.0, tmax: float | None = None, floor: float = 0.02
) -> float | None:
    """Time constant of a first-order decay, by a straight-line fit to ``ln|y|``.

    A positive result is a stable, decaying mode.  Samples smaller than
    ``floor`` times the peak are dropped, since their logarithm is dominated by
    whatever else is left in the response.

    Be careful applying this to roll subsidence.  The roll mode is usually over
    within a second or two, and what remains in the roll rate after that is
    Dutch roll, so the answer depends strongly on the window you choose --
    anywhere from a 2% error to a factor of three on the same run.  The
    response to an aileron step and the 63%-of-steady-state rule is the more
    robust hand method, and even that is only as good as your ability to see
    the steady state through the Dutch roll.  Separating the two cleanly is
    exactly what the linear model is for.
    """
    t, y = _window(t, y, tmin, tmax)
    y = np.abs(y)
    if len(t) < 3 or y.max() <= 0:
        return None
    mask = y > floor * y.max()
    if mask.sum() < 3:
        return None
    slope = np.polyfit(t[mask], np.log(y[mask]), 1)[0]
    if slope == 0:
        return None
    return float(-1.0 / slope)
