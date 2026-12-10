"""Chapter 7 of FLIGHTv2.m -- the control and state history plots.

One function per figure, in the order the original creates them, plus
:func:`make_plots` to draw the whole set.  Each returns its Matplotlib figure so
it can be styled or saved by the caller.
"""

from __future__ import annotations

import numpy as np

from .flight import R2D, Result

__all__ = [
    "make_plots",
    "fig_trim",
    "fig_controls",
    "fig_velocity",
    "fig_position",
    "fig_rates",
    "fig_euler",
    "fig_airdata",
    "fig_angles",
]


def _figure(**kwargs):
    import matplotlib.pyplot as plt

    return plt.figure(**kwargs)


def fig_trim(res: Result):
    """Figure 1 -- trim parameter iteration history and trim cost."""
    if res.TrimHist is None:
        return None
    fig = _figure(figsize=(10, 4))
    index = np.arange(1, res.TrimHist.shape[1] + 1)

    ax = fig.add_subplot(1, 2, 1)
    ax.plot(index, res.TrimHist[0, :], "b", label="Stabilator, dS, rad")
    ax.plot(index, res.TrimHist[1, :], "g", label="Throttle, dT, 100%")
    ax.plot(index, res.TrimHist[2, :], "r", label="dTheta, rad")
    ax.grid(True)
    ax.set_ylabel("dS, dT, dTheta")
    ax.set_title(f"Trim Parameters, {res.config.ACtype}")
    ax.legend()

    ax = fig.add_subplot(1, 2, 2)
    ax.semilogy(index, res.TrimHist[3, :])
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Trim Cost")
    ax.grid(True)
    ax.set_title("Trim Cost")

    fig.tight_layout()
    return fig


def fig_controls(res: Result):
    """Figure 2 -- control test inputs over the control-history times."""
    cfg = res.config
    tuHis = cfg.resolved_tuHis()
    knots = tuHis
    history = np.asarray(cfg.deluHis, dtype=float)
    if res.t is not None:
        tuHis = np.unique(np.r_[res.t[0],knots[(knots>res.t[0]) & (knots<res.t[-1])],res.t[-1]])
    deluHis = np.column_stack([np.interp(tuHis,knots,history[:,j]) for j in range(7)]) if cfg.CONHIS else np.zeros((len(tuHis),7))
    # The plotted control is the perturbation history plus the *initial
    # perturbation*, not the trimmed control vector.
    delu = np.asarray(cfg.delu, dtype=float)

    fig = _figure(figsize=(11, 7))

    ax = fig.add_subplot(2, 2, 1)
    ax.plot(tuHis, R2D * deluHis[:, 0] + R2D * delu[0], label="Elevator, dE")
    ax.plot(tuHis, R2D * deluHis[:, 6] + R2D * delu[6], label="Stabilator, dS")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("dE, dS, deg")
    ax.grid(True)
    ax.set_title(f"Pitch Control Test Inputs, {cfg.ACtype}")
    ax.legend()

    ax = fig.add_subplot(2, 2, 2)
    ax.plot(tuHis, R2D * deluHis[:, 1] + R2D * delu[1], label="Aileron, dA")
    ax.plot(tuHis, R2D * deluHis[:, 2] + R2D * delu[2], label="Rudder, dR")
    ax.plot(tuHis, R2D * deluHis[:, 4] + R2D * delu[4], label="Asymmetric Spoiler, dAS")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("dA, dR, dAS, deg")
    ax.grid(True)
    ax.set_title("Lateral-Directional Control Test Inputs")
    ax.legend()

    ax = fig.add_subplot(2, 2, 3)
    ax.plot(tuHis, 100*(deluHis[:, 3] + delu[3]))
    ax.set_xlabel("Time, s")
    ax.set_ylabel("dT, %")
    ax.grid(True)
    ax.set_title("Throttle Test Inputs, dT")

    ax = fig.add_subplot(2, 2, 4)
    # FLIGHTv2.m writes deluHis(6) here -- a linear index into the matrix, which
    # yields a scalar. The flap column is plainly what was meant.
    ax.plot(tuHis, R2D * deluHis[:, 5] + R2D * delu[5])
    ax.set_xlabel("Time, s")
    ax.set_ylabel("dF, deg")
    ax.grid(True)
    ax.set_title("Flap Test Inputs, dF")

    fig.tight_layout()
    return fig


def fig_velocity(res: Result):
    """Figure 3 -- body-axis components of inertial velocity."""
    t, x = res.t, res.x
    fig = _figure(figsize=(11, 7))

    for k, (idx, label, title) in enumerate(
        [
            (0, "u, m/s", f"Forward Body-Axis Velocity, u, {res.config.ACtype}"),
            (1, "v, m/s", "Side Body-Axis Velocity, v"),
            (2, "w, m/s", "Normal Body-Axis Velocity, z"),
        ]
    ):
        ax = fig.add_subplot(2, 2, k + 1)
        ax.plot(t, x[:, idx])
        ax.set_xlabel("Time, s")
        ax.set_ylabel(label)
        ax.grid(True)
        ax.set_title(title)

    ax = fig.add_subplot(2, 2, 4)
    ax.plot(t, x[:, 0], label="Axial velocity, u")
    ax.plot(t, x[:, 1], label="Side velocity, v")
    ax.plot(t, x[:, 2], label="Normal velocity, w")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("u, v, w, m/s")
    ax.grid(True)
    ax.set_title("Body-Axis Velocity Components")
    ax.legend()

    fig.tight_layout()
    return fig


def fig_position(res: Result):
    """Figure 4 -- position, altitude, ground track and the 3-D flight path."""
    t, x = res.t, res.x
    fig = _figure(figsize=(11, 9))

    ax = fig.add_subplot(3, 2, 1)
    ax.plot(t, x[:, 3])
    ax.set_xlabel("Time, s")
    ax.set_ylabel("x, m")
    ax.grid(True)
    ax.set_title(f"North Location, x, {res.config.ACtype}")

    ax = fig.add_subplot(3, 2, 2)
    ax.plot(t, x[:, 4])
    ax.set_xlabel("Time, s")
    ax.set_ylabel("y, m")
    ax.grid(True)
    ax.set_title("East Location, y")

    ax = fig.add_subplot(3, 2, 3)
    ax.plot(t, -x[:, 5])
    ax.set_xlabel("Time, s")
    ax.set_ylabel("-z, m")
    ax.grid(True)
    ax.set_title("Altitude, -z")

    ax = fig.add_subplot(3, 2, 4)
    ax.plot(np.sqrt(x[:, 3] ** 2 + x[:, 4] ** 2), -x[:, 5])
    ax.set_xlabel("Ground Range, m")
    ax.set_ylabel("Altitude, m")
    ax.grid(True)
    ax.set_title("Altitude vs. Ground Range")

    ax = fig.add_subplot(3, 2, 5)
    ax.plot(x[:, 3], x[:, 4])
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m")
    ax.grid(True)
    ax.set_title("Ground Track, East vs. North")

    ax = fig.add_subplot(3, 2, 6, projection="3d")
    ax.plot(x[:, 3], x[:, 4], -x[:, 5])
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m")
    ax.set_zlabel("-z, m")
    ax.grid(True)
    ax.set_title("3D Flight Path")

    fig.tight_layout()
    return fig


def fig_rates(res: Result):
    """Figure 5 -- body-axis angular rates."""
    t, x = res.t, res.x
    fig = _figure(figsize=(11, 7))

    for k, (idx, label, title) in enumerate(
        [
            (6, "p, deg/s", f"Body-Axis Roll Rate, p, {res.config.ACtype}"),
            (7, "q, deg/s", "Body-Axis Pitch Rate, q"),
            (8, "r, deg/s", "Body-Axis Yaw Rate, r"),
        ]
    ):
        ax = fig.add_subplot(2, 2, k + 1)
        ax.plot(t, x[:, idx] * R2D)
        ax.set_xlabel("Time, s")
        ax.set_ylabel(label)
        ax.grid(True)
        ax.set_title(title)

    ax = fig.add_subplot(2, 2, 4)
    ax.plot(t, x[:, 6] * R2D, label="Roll rate, p")
    ax.plot(t, x[:, 7] * R2D, label="Pitch rate, q")
    ax.plot(t, x[:, 8] * R2D, label="Yaw rate, r")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("p, q, r, deg/s")
    ax.grid(True)
    ax.set_title("Body-Axis Rate Vector Components")
    ax.legend()

    fig.tight_layout()
    return fig


def fig_euler(res: Result):
    """Figure 6 -- Earth-relative attitude."""
    t, x = res.t, res.x
    fig = _figure(figsize=(11, 7))

    for k, (idx, label, title) in enumerate(
        [
            (9, "phi, deg", f"Earth-Relative Roll Attitude, phi, {res.config.ACtype}"),
            (10, "theta, deg", "Earth-Relative Pitch Attitude, theta"),
            (11, "psi, deg", "Earth-Relative Yaw Attitude, psi"),
        ]
    ):
        ax = fig.add_subplot(2, 2, k + 1)
        ax.plot(t, x[:, idx] * R2D)
        ax.set_xlabel("Time, s")
        ax.set_ylabel(label)
        ax.grid(True)
        ax.set_title(title)

    ax = fig.add_subplot(2, 2, 4)
    ax.plot(t, x[:, 9] * R2D, label="Roll angle, phi")
    ax.plot(t, x[:, 10] * R2D, label="Pitch angle, theta")
    ax.plot(t, x[:, 11] * R2D, label="Yaw angle, psi")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("phi, theta, psi, deg")
    ax.grid(True)
    ax.set_title("Euler Angles")
    ax.legend()

    fig.tight_layout()
    return fig


def fig_airdata(res: Result):
    """Figure 7 -- true airspeed, Mach number and dynamic pressure."""
    t = res.t
    fig = _figure(figsize=(9, 8))

    ax = fig.add_subplot(3, 1, 1)
    ax.plot(t, res.VAirRel)
    ax.set_xlabel("Time, s")
    ax.set_ylabel("TAS, m/s")
    ax.grid(True)
    ax.set_title(f"True AirSpeed (TAS), Vair, {res.config.ACtype}")

    ax = fig.add_subplot(3, 1, 2)
    ax.plot(t, res.MachHis)
    ax.set_xlabel("Time, s")
    ax.set_ylabel("M, -")
    ax.grid(True)
    ax.set_title("Mach Number, M")

    ax = fig.add_subplot(3, 1, 3)
    ax.plot(t, res.qbarHis)
    ax.set_xlabel("Time, s")
    ax.set_ylabel("qbar, N/m^2")
    ax.grid(True)
    ax.set_title("Dynamic Pressure, qbar")

    fig.tight_layout()
    return fig


def fig_angles(res: Result):
    """Figure 8 -- aerodynamic angles, flight path angles and load factor."""
    t = res.t
    fig = _figure(figsize=(9, 8))

    ax = fig.add_subplot(3, 1, 1)
    ax.plot(t, res.AlphaDegHis, label="Angle of Attack, alpha")
    ax.plot(t, res.BetaDegHis, label="Sideslip Angle, beta")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("Alpha, Beta, deg")
    ax.grid(True)
    ax.set_title(f"Aerodynamic Angles, {res.config.ACtype}")
    ax.legend()

    ax = fig.add_subplot(3, 1, 2)
    ax.plot(t, res.GammaDegHis, label="Flight Path Angle, gamma")
    ax.plot(t, res.XiDegHis, label="Heading Angle, psi")
    ax.set_xlabel("Time, s")
    ax.set_ylabel("Gamma, Psi, deg")
    ax.grid(True)
    ax.set_title("Flight Path Angles")
    ax.legend()

    ax = fig.add_subplot(3, 1, 3)
    ax.plot(t, -res.nz)
    ax.set_xlabel("Time, s")
    ax.set_ylabel("nz, g")
    ax.grid(True)
    ax.set_title("Normal Load Factor Increment, nz, positive up")

    fig.tight_layout()
    return fig


def make_plots(res: Result, show: bool = True, save_dir=None):
    """Draw every figure the original produces, in order.

    Figure 1 appears only when a trim was run; figures 2 to 8 only when a
    simulation was run.  Pass ``save_dir`` to write ``Figure1.png`` and so on.
    """
    from pathlib import Path

    import matplotlib.pyplot as plt

    figures = []
    if res.TrimHist is not None:
        figures.append(fig_trim(res))
    if res.t is not None:
        figures += [
            fig_controls(res),
            fig_velocity(res),
            fig_position(res),
            fig_rates(res),
            fig_euler(res),
            fig_airdata(res),
            fig_angles(res),
        ]

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for k, fig in enumerate(figures, start=1):
            fig.savefig(save_dir / f"Figure{k}.png", dpi=130)

    if show:
        plt.show()

    return figures
