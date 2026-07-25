"""Hodge component and harmonic-basis plots."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from topocycle.models.results import HarmonicBasis, HodgeDecompositionResult


def plot_hodge_energies(
    result: HodgeDecompositionResult,
    *,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot gradient, curl, harmonic, and residual energy."""
    if ax is None:
        figure, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    else:
        figure = ax.figure
    names = ["gradient", "curl", "harmonic", "residual"]
    values = [result.energy[name] for name in names]
    ax.bar(names, values, color=["#4c78a8", "#f58518", "#54a24b", "#b6b6b6"])
    ax.set_ylabel("Squared L2 energy")
    ax.set_title("Hodge component energies")
    ax.grid(axis="y", alpha=0.25)
    return figure, ax


def plot_harmonic_basis(
    basis: HarmonicBasis,
    *,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot harmonic basis edge coefficients."""
    if ax is None:
        figure, ax = plt.subplots(
            figsize=(max(7, len(basis.edge_ids) * 0.6), 4), constrained_layout=True
        )
    else:
        figure = ax.figure
    if basis.dimension == 0:
        ax.text(0.5, 0.5, "No harmonic component (β₁ = 0)", ha="center", va="center")
        ax.set_axis_off()
        return figure, ax
    x = np.arange(len(basis.edge_ids))
    for component in range(basis.dimension):
        ax.plot(x, basis.vectors[:, component], marker="o", label=f"basis {component}")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, basis.edge_ids, rotation=45, ha="right")
    ax.set_ylabel("Basis coefficient")
    ax.set_title(f"Harmonic basis (β₁={basis.dimension})")
    ax.legend(ncol=min(basis.dimension, 4))
    ax.grid(alpha=0.2)
    return figure, ax
