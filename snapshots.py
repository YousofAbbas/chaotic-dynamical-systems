"""Render the C++ samples with an orthographic camera and time-coloured linework."""
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

OUT = Path(__file__).resolve().parent / "output"
INK = LinearSegmentedColormap.from_list("violet_gold", [
    "#4d2478", "#732d85", "#993984", "#b24c70", "#ba6938", "#a6741a"
], N=1024)


def project(points, elevation, azimuth):
    el, az = np.radians([elevation, azimuth])
    right = [-np.sin(az), np.cos(az), 0]
    up = [-np.sin(el)*np.cos(az), -np.sin(el)*np.sin(az), np.cos(el)]
    forward = np.cross(right, up)
    return points @ np.array([right, up, forward]).T


def render(xy, time, destination, order=slice(None), rods=None, width=2400):
    bounds = xy if rods is None else np.vstack((xy, rods))
    half_span = np.ptp(bounds, axis=0) * .53
    centre = (bounds.max(axis=0) + bounds.min(axis=0)) / 2
    height = round(width * half_span[1] / half_span[0])
    fig = Figure(figsize=(width / 240, height / 240), dpi=240, facecolor="black")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(centre[0] - half_span[0], centre[0] + half_span[0])
    ax.set_ylim(centre[1] - half_span[1], centre[1] + half_span[1])
    segments = np.stack((xy[:-1], xy[1:]), axis=1)
    midpoint = (time[1:] + time[:-1]) * .5
    colors = INK((midpoint - time[0]) / (time[-1] - time[0]))
    ax.add_collection(LineCollection(segments[order], colors=colors[order],
                                    linewidths=.89 * width/2400, capstyle="round"))
    if rods is not None:
        ax.plot(*rods.T, color="#37343c", lw=1.3, zorder=3)
        ax.scatter(*rods.T, s=[12, 24, 30], c=["#504953", "#47404b", "#a6741a"],
                   edgecolors="black", linewidths=.65, zorder=4)
    canvas.print_png(destination)


def render_pendulum(destination):
    d = np.genfromtxt(OUT / "pendulum.csv", delimiter=",", names=True)
    d = d[d["t"] <= 18]
    # Both rods are one metre; angles are measured from downward vertical.
    first = np.column_stack((np.sin(d["theta1"]), -np.cos(d["theta1"])))
    second = first + np.column_stack((np.sin(d["theta2"]), -np.cos(d["theta2"])))
    rods = np.vstack(([0, 0], first[-1], second[-1]))
    render(second, d["t"], destination, rods=rods)


if __name__ == "__main__":
    dest = OUT / "snapshots"
    dest.mkdir(exist_ok=True)
    for name, start, angle in [("lorenz", 15, (-24, -64)), ("rossler", 160, (26, -74))]:
        d = np.genfromtxt(OUT / f"{name}.csv", delimiter=",", names=True)
        d = d[d["t"] >= start]
        camera = project(np.column_stack([d[c] for c in ("x", "y", "z")]), *angle)
        order = np.argsort((camera[:-1, 2] + camera[1:, 2]) / 2)
        render(camera[:, :2], d["t"], dest / f"{name}.png", order=order)
    render_pendulum(dest / "pendulum.png")
