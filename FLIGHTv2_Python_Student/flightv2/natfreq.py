"""NatFreq.m -- modal summary of the linear model.

Port of NatFreq.m (Copyright 2023 by Robert F. Stengel).  Walks the eigenvalues
of ``F`` from least to most stable, reporting a time constant for each real root
and a natural frequency, damping ratio and period for each complex pair.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .matlab import esort, num2str

__all__ = ["Mode", "nat_freq", "classify_modes", "NamedMode"]


class Mode(NamedTuple):
    """One eigenvalue's modal characteristics."""

    eigenvalue: complex
    #: Time constant, s -- real roots only
    tau: float | None = None
    #: Undamped natural frequency, rad/s -- complex roots only
    wn: float | None = None
    #: Damping ratio -- complex roots only
    zeta: float | None = None
    #: Period, s -- complex roots only
    period: float | None = None


#: State indices that make up the longitudinal motion: u, w, z, q, theta.
LONGITUDINAL = (0, 2, 5, 7, 10)
#: State indices that make up the lateral-directional motion: v, y, p, r, phi, psi.
LATERAL = (1, 4, 6, 8, 9, 11)


class NamedMode(NamedTuple):
    """A mode of the linear model, identified by which motion it belongs to.

    At a wings-level symmetric trim the longitudinal and lateral-directional
    dynamics decouple, so each eigenvector lies almost entirely in one group or
    the other.  That is what ``axis`` reports, and it is what makes the naming
    reliable even when, say, the Dutch roll and the short period happen to sit
    at nearly the same frequency.
    """

    name: str
    eigenvalue: complex
    axis: str  # 'longitudinal', 'lateral' or 'mixed'
    wn: float | None = None  # Undamped natural frequency, rad/s
    zeta: float | None = None  # Damping ratio
    period: float | None = None  # s
    tau: float | None = None  # Time constant, s (real roots)

    @property
    def stable(self) -> bool:
        return self.eigenvalue.real < 0

    def describe(self) -> str:
        """One line, in the units a flight dynamicist would want to read."""
        if self.wn is not None:
            return (
                f"wn {self.wn:7.4f} rad/s   zeta {self.zeta:+.4f}   "
                f"T {self.period:8.2f} s"
            )
        if self.tau is None or not np.isfinite(self.tau):
            return "neutral (eigenvalue at the origin)"
        word = "tau" if self.stable else "doubling"
        value = self.tau if self.stable else np.log(2) / self.eigenvalue.real
        return f"{word} {abs(value):8.2f} s" + ("" if self.stable else "  DIVERGENT")


def classify_modes(F, tol: float = 1e-10) -> list[NamedMode]:
    """Name the modes of ``F``: phugoid, short period, Dutch roll, and so on.

    Each eigenvector is split into its longitudinal and lateral-directional
    parts to decide which motion the mode belongs to; within a group, the
    ordering by frequency (or by time constant) then fixes the name.  Modes
    that cannot be placed keep a descriptive label rather than a wrong one.
    """
    F = np.asarray(F, dtype=float)
    eigenvalues, eigenvectors = np.linalg.eig(F)

    entries = []
    for lam, vec in zip(eigenvalues, eigenvectors.T):
        mag = np.abs(vec)
        if mag.max() > 0:
            mag = mag / mag.max()
        lon = float(np.sum(mag[list(LONGITUDINAL)]))
        lat = float(np.sum(mag[list(LATERAL)]))
        if lon > 4 * lat:
            axis = "longitudinal"
        elif lat > 4 * lon:
            axis = "lateral"
        else:
            axis = "mixed"
        entries.append([lam, axis])

    # Keep one entry per conjugate pair, ordered most unstable first.
    order = np.argsort([-e[0].real for e in entries], kind="stable")
    entries = [entries[i] for i in order]
    seen: list[complex] = []
    unique = []
    for lam, axis in entries:
        if lam.imag < 0 and any(abs(lam - np.conj(s)) < tol for s in seen):
            continue
        seen.append(lam)
        unique.append((lam, axis))

    oscillatory = [(lam, axis) for lam, axis in unique if abs(lam.imag) > tol]
    real_roots = [(lam, axis) for lam, axis in unique if abs(lam.imag) <= tol]

    names: dict[int, str] = {}

    # Oscillatory: within the longitudinal pair, the faster one is the short
    # period; the lateral oscillation is the Dutch roll.
    lon_osc = sorted(
        [i for i, (_, ax) in enumerate(oscillatory) if ax == "longitudinal"],
        key=lambda i: abs(oscillatory[i][0]),
    )
    if len(lon_osc) >= 1:
        names[lon_osc[0]] = "Phugoid"
    if len(lon_osc) >= 2:
        names[lon_osc[-1]] = "Short period"
    for i, (_, ax) in enumerate(oscillatory):
        if ax == "lateral":
            names[i] = "Dutch roll"
    for i in range(len(oscillatory)):
        names.setdefault(i, "Oscillatory mode")

    modes = [
        NamedMode(
            name=names[i],
            eigenvalue=lam,
            axis=axis,
            wn=float(abs(lam)),
            zeta=float(-lam.real / abs(lam)),
            period=float(2 * np.pi / abs(lam.imag)),
        )
        for i, (lam, axis) in enumerate(oscillatory)
    ]

    # Real roots: the fast lateral root is roll subsidence, the slow one the
    # spiral; a lone longitudinal real root is the height mode.
    # Zero roots are the free position and heading states, not modes of the
    # airframe, so they take no part in the roll/spiral assignment.
    lat_real = sorted(
        [
            i
            for i, (lam, ax) in enumerate(real_roots)
            if ax == "lateral" and abs(lam) > tol
        ],
        key=lambda i: abs(real_roots[i][0].real),
        reverse=True,
    )
    real_names: dict[int, str] = {}
    if lat_real:
        real_names[lat_real[0]] = "Roll subsidence"
    if len(lat_real) >= 2:
        real_names[lat_real[-1]] = "Spiral"
    lon_real = [i for i,(lam,ax) in enumerate(real_roots) if ax == "longitudinal" and abs(lam)>tol]
    if lon_real:
        height_index=min(lon_real,key=lambda i:abs(real_roots[i][0]))
        real_names[height_index]="Height mode"
    for i, (lam, ax) in enumerate(real_roots):
        if abs(lam) <= tol:
            real_names.setdefault(i, "Neutral (position/heading)")
        elif ax == "longitudinal":
            real_names.setdefault(i, "Longitudinal aperiodic mode")
        else:
            real_names.setdefault(i, "Real root")

    modes += [
        NamedMode(
            name=real_names[i],
            eigenvalue=lam,
            axis=axis,
            tau=float(-np.inf if lam.real == 0 else -1.0 / lam.real),
        )
        for i, (lam, axis) in enumerate(real_roots)
    ]

    # Report in the order a reader expects: oscillations by frequency, then
    # the real roots by how fast they decay.
    def sort_key(m: NamedMode):
        return (0, -(m.wn or 0.0)) if m.wn is not None else (1, -abs(m.eigenvalue.real))

    return sorted(modes, key=sort_key)


def nat_freq(F, verbose: bool = True) -> list[Mode]:
    """Eigenvalues, natural frequencies, damping ratios and real roots of ``F``.

    Returns one :class:`Mode` per eigenvalue, ordered by descending real part.
    """
    eigenvalues = esort(np.linalg.eigvals(np.asarray(F, dtype=float)))

    modes: list[Mode] = []
    for lam in eigenvalues:
        if lam.imag == 0:
            # A zero root -- position and heading are not fed back -- gives an
            # infinite time constant, which is what MATLAB prints too.
            tau = -np.inf if lam.real == 0 else -1.0 / lam.real
            modes.append(Mode(lam, tau=tau))
            if verbose:
                print(f"Time constant = {num2str(tau)} s")
        else:
            wn = float(np.sqrt(lam.real**2 + lam.imag**2))
            zeta = -lam.real / wn
            period = 2 * np.pi / abs(lam.imag)
            modes.append(Mode(lam, wn=wn, zeta=zeta, period=period))
            if verbose:
                print(
                    f"Natural frequency = {num2str(wn)} rad/s"
                    f", Damping ratio = {num2str(zeta)}"
                )
                print(f"Period = {num2str(period)} s")

    return modes
