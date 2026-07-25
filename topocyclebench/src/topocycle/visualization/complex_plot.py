"""Static oriented-complex and incidence-matrix plots."""

from __future__ import annotations

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Polygon

from topocycle.models.complex import CellComplex
from topocycle.models.sequence import ComplexSnapshot
from topocycle.topology.incidence import hodge_laplacians


def circular_layout(complex_: CellComplex) -> dict[str, tuple[float, float]]:
    """Return deterministic unit-circle node positions."""
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, len(complex_.nodes), endpoint=False)
    return {
        node_id: (float(np.cos(angle)), float(np.sin(angle)))
        for node_id, angle in zip(complex_.node_ids, angles, strict=True)
    }


def plot_complex(
    complex_: CellComplex,
    *,
    positions: Mapping[str, tuple[float, float]] | None = None,
    ax: Axes | None = None,
    title: str = "Oriented cell complex",
) -> tuple[Figure, Axes]:
    """Plot oriented edges, nodes, and translucent filled faces."""
    if ax is None:
        figure, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    else:
        figure = ax.figure
    layout = dict(positions or circular_layout(complex_))
    for face in complex_.faces:
        polygon = Polygon(
            [layout[str(node)] for node in face.nodes],
            closed=True,
            facecolor="#69b3a2",
            edgecolor="#237a6b",
            alpha=0.22,
            linewidth=1.4,
        )
        ax.add_patch(polygon)
        centroid = np.mean([layout[str(node)] for node in face.nodes], axis=0)
        ax.text(*centroid, str(face.id), color="#1f6156", fontsize=8, ha="center")
    for edge in complex_.edges:
        start, finish = layout[str(edge.source)], layout[str(edge.target)]
        arrow = FancyArrowPatch(
            start,
            finish,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.4,
            color="#31456a",
            shrinkA=15,
            shrinkB=15,
            connectionstyle="arc3,rad=0.04",
        )
        ax.add_patch(arrow)
    for node in complex_.nodes:
        x, y = layout[str(node.id)]
        ax.scatter(x, y, s=500, color="#f4c95d", edgecolor="#493f27", zorder=3)
        ax.text(x, y, str(node.id), ha="center", va="center", fontsize=9, zorder=4)
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.25, 1.25)
    ax.axis("off")
    return figure, ax


def plot_active_topology(
    snapshot: ComplexSnapshot,
    *,
    positions: Mapping[str, tuple[float, float]] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot a selected dynamic topology snapshot."""
    return plot_complex(
        snapshot.complex,
        positions=positions,
        ax=ax,
        title=f"Active topology at t={snapshot.timestamp} (β₁={snapshot.beta_1})",
    )


def plot_incidence_heatmaps(complex_: CellComplex) -> tuple[Figure, np.ndarray]:
    """Plot labeled ``B1`` and ``B2`` matrix heatmaps."""
    operators = hodge_laplacians(complex_)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    matrices = (operators.b1.toarray(), operators.b2.toarray())
    labels = (
        (complex_.edge_ids, complex_.node_ids, "$B_1$ (nodes × edges)"),
        (complex_.face_ids, complex_.edge_ids, "$B_2$ (edges × faces)"),
    )
    for ax, matrix, (xlabels, ylabels, title) in zip(axes, matrices, labels, strict=True):
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(len(xlabels)), xlabels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(ylabels)), ylabels, fontsize=8)
        figure.colorbar(image, ax=ax, fraction=0.046)
    return figure, axes
