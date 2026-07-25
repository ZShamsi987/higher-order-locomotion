"""Reusable Matplotlib visualization suite."""

from topocycle.visualization.benchmark_plot import (
    generate_standard_figures,
    plot_alignment_matrix,
    plot_confusion_matrix,
    plot_descriptor_bars,
    plot_metric_curve,
    save_figure,
)
from topocycle.visualization.complex_plot import (
    plot_active_topology,
    plot_complex,
    plot_incidence_heatmaps,
)
from topocycle.visualization.decomposition_plot import plot_harmonic_basis, plot_hodge_energies
from topocycle.visualization.timeline_plot import (
    plot_activity_timeline,
    plot_betti_timeline,
    plot_coordinates,
    plot_topology_timeline,
)

__all__ = [
    "generate_standard_figures",
    "plot_active_topology",
    "plot_activity_timeline",
    "plot_alignment_matrix",
    "plot_betti_timeline",
    "plot_complex",
    "plot_confusion_matrix",
    "plot_coordinates",
    "plot_descriptor_bars",
    "plot_harmonic_basis",
    "plot_hodge_energies",
    "plot_incidence_heatmaps",
    "plot_metric_curve",
    "plot_topology_timeline",
    "save_figure",
]
