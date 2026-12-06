#!/usr/bin/env python3
"""Visualisations for the chaotic dynamics engine.

Reads CSVs in ./output/ and renders figures into ./output/figs/.

Usage:
    python3 visualize.py            # render every figure for which CSVs exist
    python3 visualize.py lorenz     # one specific figure
    python3 visualize.py animate    # animated 3D Lorenz attractor
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

OUT  = Path("output")
FIGS = OUT / "figs"
FIGS.mkdir(parents=True, exist_ok=True)


def _load(name):
    path = OUT / name
    if not path.exists():
        return None
    return np.genfromtxt(path, delimiter=",", names=True)


# ----- 3D attractors -------------------------------------------------------

def plot_attractor(csv, cols, title, fname, cmap="viridis"):
    data = _load(csv)
    if data is None:
        print(f"  skip {csv} (not found)")
        return
    x, y, z = (data[c] for c in cols)
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    # colour by time index for a sense of trajectory direction
    colours = plt.get_cmap(cmap)(np.linspace(0, 1, len(x)))
    ax.scatter(x, y, z, c=colours, s=0.4, alpha=0.7, linewidths=0)
    ax.plot(x, y, z, color="black", linewidth=0.15, alpha=0.4)
    ax.set_xlabel(cols[0]); ax.set_ylabel(cols[1]); ax.set_zlabel(cols[2])
    ax.set_title(title)
    fig.tight_layout()
    out = FIGS / fname
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"  wrote {out}")


# ----- double pendulum: cartesian trace + energy ---------------------------

def plot_pendulum():
    data = _load("pendulum.csv")
    if data is None:
        print("  skip pendulum (not found)")
        return
    th1, th2 = data["theta1"], data["theta2"]
    L1 = L2 = 1.0
    x1 =  L1 * np.sin(th1);  y1 = -L1 * np.cos(th1)
    x2 = x1 + L2 * np.sin(th2);  y2 = y1 - L2 * np.cos(th2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.plot(x2, y2, linewidth=0.4, color="crimson")
    ax.set_aspect("equal")
    ax.set_title("Double pendulum: trace of bob 2")
    ax.set_xlabel("x"); ax.set_ylabel("y")

    ax = axes[1]
    if "energy" in data.dtype.names:
        E = data["energy"]
        ax.plot(data["t"], (E - E[0]) / abs(E[0]), color="navy")
        ax.set_xlabel("t"); ax.set_ylabel(r"$(E-E_0)/|E_0|$")
        ax.set_title("Energy drift along the RK45 integration")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out = FIGS / "pendulum.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"  wrote {out}")


# ----- Lyapunov convergence ------------------------------------------------

def plot_lyapunov():
    data = _load("lyapunov.csv")
    if data is None:
        print("  skip lyapunov (not found)")
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(data["t"], data["running_lambda1"], color="C2",
            label="running estimate")
    ax.axhline(0.9056, color="black", linestyle="--", linewidth=1,
               label=r"published $\lambda_1\!\approx\!0.9056$")
    ax.set_xlabel("t"); ax.set_ylabel(r"$\lambda_1$")
    ax.set_title("Largest Lyapunov exponent (Lorenz '63, Benettin)")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    out = FIGS / "lyapunov.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"  wrote {out}")


# ----- Poincare sections ---------------------------------------------------

def plot_poincare():
    lor = _load("poincare_lorenz.csv")
    hh  = _load("poincare_hh.csv")
    if lor is None and hh is None:
        print("  skip poincare (not found)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    if lor is not None:
        ax = axes[0]
        ax.scatter(lor["x"], lor["y"], s=2, alpha=0.5, color="C0")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_title(f"Lorenz Poincare section (z=27, n={len(lor)})")
        ax.grid(True, alpha=0.3)

    if hh is not None:
        ax = axes[1]
        # colour-code by energy level so the regular vs chaotic regions stand out
        for E in np.unique(hh["energy"]):
            sel = hh["energy"] == E
            ax.scatter(hh["y"][sel], hh["py"][sel], s=2, alpha=0.55,
                       label=f"E={E:.4f}")
        ax.set_xlabel("y"); ax.set_ylabel(r"$p_y$")
        ax.set_title(f"Henon-Heiles Poincare section (x=0)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, markerscale=3)

    fig.tight_layout()
    out = FIGS / "poincare.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"  wrote {out}")


# ----- Energy benchmark ----------------------------------------------------

def plot_benchmark():
    rk    = _load("energy_rk4.csv")
    ver   = _load("energy_verlet.csv")
    yo    = _load("energy_yoshida4.csv")
    if rk is None or ver is None or yo is None:
        print("  skip benchmark (not found)")
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(rk["t"],  rk["rel_drift"],  color="crimson",  label="RK4 (non-symplectic)")
    ax.plot(ver["t"], ver["rel_drift"], color="C0",       label="Velocity Verlet (sympl., 2nd)")
    ax.plot(yo["t"],  yo["rel_drift"],  color="C2",       label="Yoshida-4 (sympl., 4th)")
    ax.set_xlabel("t"); ax.set_ylabel(r"$(E-E_0)/|E_0|$")
    ax.set_title("Energy conservation: simple pendulum, dt = 0.05")
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    out = FIGS / "energy_benchmark.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"  wrote {out}")


# ----- Stability sweep -----------------------------------------------------

def plot_stability():
    data = _load("stability.csv")
    if data is None:
        print("  skip stability (not found)")
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    dt  = data["dt"]
    err = data["error"]
    ax.loglog(dt, err, "o-", color="C3", label="measured")
    # 4th-order reference line through the smallest dt
    ref = err[-1] * (dt / dt[-1]) ** 4
    ax.loglog(dt, ref, "--", color="black", alpha=0.6,
              label=r"$\propto \Delta t^4$")
    ax.set_xlabel(r"$\Delta t$"); ax.set_ylabel(r"$\|y(t_f)-y_{\rm ref}(t_f)\|$")
    ax.set_title("RK4 timestep refinement on Lorenz (tf=10)")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout()
    out = FIGS / "stability.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"  wrote {out}")


# ----- Animated Lorenz attractor ------------------------------------------

def animate_lorenz():
    data = _load("lorenz.csv")
    if data is None:
        print("  skip animate (lorenz.csv not found)")
        return
    from matplotlib.animation import FuncAnimation, PillowWriter

    x, y, z = data["x"], data["y"], data["z"]
    n = len(x)
    stride = max(1, n // 600)
    xs, ys, zs = x[::stride], y[::stride], z[::stride]

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(xs.min(), xs.max())
    ax.set_ylim(ys.min(), ys.max())
    ax.set_zlim(zs.min(), zs.max())
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_title("Lorenz attractor")

    line, = ax.plot([], [], [], lw=0.7, color="C0")
    head, = ax.plot([], [], [], "o", color="crimson", markersize=4)

    def update(i):
        line.set_data(xs[:i], ys[:i])
        line.set_3d_properties(zs[:i])
        head.set_data([xs[i-1]], [ys[i-1]])
        head.set_3d_properties([zs[i-1]])
        return line, head

    anim = FuncAnimation(fig, update, frames=range(2, len(xs)),
                         interval=20, blit=True)
    out = FIGS / "lorenz_animation.gif"
    anim.save(out, writer=PillowWriter(fps=30))
    plt.close(fig)
    print(f"  wrote {out}")


# ----- dispatch ------------------------------------------------------------

ALL = {
    "lorenz":    lambda: plot_attractor("lorenz.csv",  ("x","y","z"),
                                        "Lorenz '63 attractor",
                                        "lorenz.png", "viridis"),
    "rossler":   lambda: plot_attractor("rossler.csv", ("x","y","z"),
                                        "Rossler attractor",
                                        "rossler.png", "plasma"),
    "pendulum":  plot_pendulum,
    "lyapunov":  plot_lyapunov,
    "poincare":  plot_poincare,
    "benchmark": plot_benchmark,
    "stability": plot_stability,
    "animate":   animate_lorenz,
}


def main():
    if len(sys.argv) < 2:
        targets = [k for k in ALL if k != "animate"]
    else:
        targets = sys.argv[1:]
    for t in targets:
        if t == "all":
            targets = [k for k in ALL if k != "animate"]
            break
    for t in targets:
        if t not in ALL:
            print(f"unknown target: {t}", file=sys.stderr)
            continue
        print(f"[{t}]")
        ALL[t]()


if __name__ == "__main__":
    main()
