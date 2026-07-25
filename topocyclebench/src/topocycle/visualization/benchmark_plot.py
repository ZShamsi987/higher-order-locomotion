"""Publication-ready benchmark curves, bars, matrices, and confusion plots."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure


def plot_metric_curve(
    results: pd.DataFrame,
    x: str,
    metric: str,
    *,
    ax: Axes | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot descriptor mean and standard-deviation bands against a parameter."""
    if x not in results or metric not in results:
        raise ValueError(f"Results require {x!r} and {metric!r} columns")
    if ax is None:
        figure, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    else:
        figure = ax.figure
    for descriptor, frame in results.groupby("descriptor"):
        grouped = frame.groupby(x)[metric].agg(["mean", "std"]).reset_index().sort_values(x)
        x_values = pd.to_numeric(grouped[x], errors="coerce").to_numpy(dtype=float)
        means = grouped["mean"].to_numpy(dtype=float)
        std = grouped["std"].fillna(0).to_numpy(dtype=float)
        ax.plot(x_values, means, marker="o", label=str(descriptor))
        ax.fill_between(x_values, means - std, means + std, alpha=0.15)
    ax.set_xlabel(x.removeprefix("parameter_").replace("_", " ").title())
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or f"{metric.replace('_', ' ').title()} degradation")
    ax.legend()
    ax.grid(alpha=0.2)
    return figure, ax


def plot_descriptor_bars(
    results: pd.DataFrame,
    metric: str,
    *,
    ax: Axes | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot a mean metric per descriptor with standard-deviation error bars."""
    if ax is None:
        figure, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    else:
        figure = ax.figure
    grouped = results.groupby("descriptor")[metric].agg(["mean", "std"])
    ax.bar(
        grouped.index,
        grouped["mean"],
        yerr=grouped["std"].fillna(0),
        color="#4c78a8",
        alpha=0.85,
        capsize=4,
    )
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(title or metric.replace("_", " ").title())
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.2)
    return figure, ax


def plot_alignment_matrix(
    matrix: np.ndarray,
    *,
    source_labels: Sequence[str] | None = None,
    target_labels: Sequence[str] | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot a cross-system absolute basis-correlation matrix."""
    values = np.asarray(matrix, dtype=float)
    if ax is None:
        figure, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    else:
        figure = ax.figure
    image = ax.imshow(values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(
        range(values.shape[1]), target_labels or [f"target {i}" for i in range(values.shape[1])]
    )
    ax.set_yticks(
        range(values.shape[0]), source_labels or [f"source {i}" for i in range(values.shape[0])]
    )
    ax.set_title("Cross-system basis alignment")
    figure.colorbar(image, ax=ax, label="|inner product|")
    return figure, ax


def plot_confusion_matrix(
    reference: Sequence[str],
    predicted: Sequence[str],
    *,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot a count confusion matrix for coordination labels."""
    labels = sorted(set(reference) | set(predicted))
    index = {label: i for i, label in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for truth, estimate in zip(reference, predicted, strict=True):
        matrix[index[truth], index[estimate]] += 1
    if ax is None:
        figure, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    else:
        figure = ax.figure
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Reference")
    ax.set_title("Coordination-mode confusion matrix")
    for row in range(len(labels)):
        for column in range(len(labels)):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.colorbar(image, ax=ax)
    return figure, ax


def save_figure(figure: Figure, output_base: Path) -> None:
    """Save one figure as both PNG and vector PDF."""
    output_base.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_base.with_suffix(".png"), dpi=200, bbox_inches="tight")
    figure.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def generate_standard_figures(raw: pd.DataFrame, summary: pd.DataFrame, output: Path) -> list[Path]:
    """Generate the applicable standard benchmark figures from persisted results."""
    del summary  # Raw trials retain the uncertainty and failure information needed here.
    output.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    plot_specs = [
        ("descriptor_availability", "descriptor-availability"),
        ("coordinate_mse", "coordinate-error"),
        ("coordinate_discontinuity", "transition-discontinuity"),
        ("runtime_per_sample", "runtime-scaling"),
    ]
    for metric, filename in plot_specs:
        if metric not in raw or not np.any(
            np.isfinite(pd.to_numeric(raw[metric], errors="coerce"))
        ):
            continue
        figure, _ = plot_descriptor_bars(raw, metric)
        base = output / filename
        save_figure(figure, base)
        generated.append(base.with_suffix(".png"))
    curve_specs = [
        ("parameter_noise", "coordinate_mse", "degradation-vs-noise"),
        ("parameter_missing_fraction", "coordinate_mse", "degradation-vs-missingness"),
        ("parameter_missing_fraction", "descriptor_availability", "availability-vs-missingness"),
        ("parameter_samples", "runtime_per_sample", "runtime-vs-samples"),
        ("parameter_steps", "runtime_per_sample", "runtime-vs-samples"),
    ]
    used: set[str] = set()
    for x, metric, filename in curve_specs:
        if filename in used or x not in raw or metric not in raw or raw[x].nunique() < 2:
            continue
        figure, _ = plot_metric_curve(raw, x, metric)
        base = output / filename
        save_figure(figure, base)
        generated.append(base.with_suffix(".png"))
        used.add(filename)
    return generated
