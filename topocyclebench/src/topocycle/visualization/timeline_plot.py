"""Dynamic coordinate, topology, Betti, and activity timelines."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from topocycle.models.results import HarmonicCoordinate
from topocycle.models.sequence import DynamicComplexSequence


def plot_coordinates(
    coordinates: Sequence[HarmonicCoordinate],
    *,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot all coordinate dimensions over time without padding dimension changes."""
    if ax is None:
        figure, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    else:
        figure = ax.figure
    max_dimension = max((len(value.values) for value in coordinates), default=0)
    timestamps = [
        value.timestamp if value.timestamp is not None else index
        for index, value in enumerate(coordinates)
    ]
    for component in range(max_dimension):
        values = [
            value.values[component] if value.defined and component < len(value.values) else np.nan
            for value in coordinates
        ]
        ax.plot(timestamps, values, label=f"coordinate {component}")
    undefined = [
        timestamp
        for timestamp, value in zip(timestamps, coordinates, strict=True)
        if not value.defined
    ]
    for timestamp in undefined:
        ax.axvline(timestamp, color="#d62728", alpha=0.08)
    ax.set_xlabel("Time")
    ax.set_ylabel("Coordinate")
    ax.set_title("Harmonic coordinates (red shading marks undefined samples)")
    if max_dimension:
        ax.legend(ncol=min(max_dimension, 4))
    ax.grid(alpha=0.2)
    return figure, ax


def plot_topology_timeline(
    sequence: DynamicComplexSequence,
    *,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot categorical active topology modes over time."""
    if ax is None:
        figure, ax = plt.subplots(figsize=(10, 2.5), constrained_layout=True)
    else:
        figure = ax.figure
    modes = {key: index for index, key in enumerate(sequence.topology_modes)}
    x = [snapshot.timestamp for snapshot in sequence.snapshots]
    y = [modes[snapshot.topology_key] for snapshot in sequence.snapshots]
    ax.step(x, y, where="post", color="#4c78a8")
    ax.set_yticks(list(modes.values()), [f"mode {index}" for index in modes.values()])
    ax.set_xlabel("Time")
    ax.set_title("Topology-mode timeline")
    ax.grid(axis="x", alpha=0.2)
    return figure, ax


def plot_betti_timeline(
    sequence: DynamicComplexSequence,
    *,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot first Betti number over time."""
    if ax is None:
        figure, ax = plt.subplots(figsize=(10, 3), constrained_layout=True)
    else:
        figure = ax.figure
    x = [snapshot.timestamp for snapshot in sequence.snapshots]
    y = [snapshot.beta_1 for snapshot in sequence.snapshots]
    ax.step(x, y, where="post", color="#8c564b")
    ax.set_xlabel("Time")
    ax.set_ylabel("β₁")
    ax.set_title("First Betti number over time")
    ax.set_ylim(bottom=-0.1)
    ax.grid(alpha=0.2)
    return figure, ax


def plot_activity_timeline(
    activity: np.ndarray,
    labels: Sequence[str],
    *,
    timestamps: np.ndarray | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot contact, active-node, or sensor-availability booleans."""
    matrix = np.asarray(activity, dtype=bool).T
    if matrix.shape[0] != len(labels):
        raise ValueError("Activity columns and labels differ")
    if ax is None:
        figure, ax = plt.subplots(
            figsize=(10, max(2.5, len(labels) * 0.45)), constrained_layout=True
        )
    else:
        figure = ax.figure
    extent = None
    if timestamps is not None and len(timestamps):
        extent = [float(timestamps[0]), float(timestamps[-1]), len(labels) - 0.5, -0.5]
    ax.imshow(matrix, cmap="Greens", aspect="auto", interpolation="nearest", extent=extent)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Time")
    ax.set_title("Contact / active-node timeline")
    return figure, ax
