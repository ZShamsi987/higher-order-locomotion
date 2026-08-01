# Fixed least-squares and selected-edge readers, kept as comparison baselines for
# the harmonic gait readout.
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from holo.morphology.cell_complex import FULL_FOOT_EDGES, PACE_CYCLE, TROT_CYCLE
from holo.morphology.homology import (
    default_gait_generator_flows,
    edge_flow_from_cycle,
    matrix_rank,
)


@dataclass(frozen=True)
class CirculationEstimate:
    names: tuple[str, ...]
    coordinates: np.ndarray
    residual_norm: float
    rank: int


def classify_trot_pace(
    coordinates: np.ndarray,
    names: tuple[str, ...] = ("trot", "pace"),
) -> str:
    """Classify by the larger generator coordinate."""
    if coordinates.shape[0] != len(names):
        raise ValueError("coordinates and names must have equal length")
    return names[int(np.argmax(coordinates))]


def least_squares_circulation(
    edge_signal: np.ndarray,
    generator_flows: Mapping[str, np.ndarray] | None = None,
    *,
    observed_mask: np.ndarray | None = None,
) -> CirculationEstimate:
    """Antisymmetric edge-flow least-squares reference that does not work as a gait reader.

    Fits fixed full-foot least squares to antisymmetric circulation generators.
    Physical gait coherence is symmetric rather than an edge flow, so this
    estimator is rank-deficient for gait classification. The fixed baseline to
    use is :class:`holo.eval.gait_readout.LeastSquaresGaitReader`, which works in
    the physical gait-coherence subspace. This function is kept only as a
    negative reference.
    """
    flows = generator_flows or default_gait_generator_flows(FULL_FOOT_EDGES)
    names = tuple(flows)
    design = np.column_stack([np.asarray(flows[name], float) for name in names])
    values = np.asarray(edge_signal, dtype=float)
    if values.shape != (design.shape[0],):
        raise ValueError(
            f"expected edge signal shape {(design.shape[0],)}, "
            f"received {values.shape}"
        )

    if observed_mask is not None:
        mask = np.asarray(observed_mask, dtype=bool)
        if mask.shape != values.shape:
            raise ValueError("observed_mask must match edge_signal shape")
        design = design[mask]
        values = values[mask]

    rank = matrix_rank(design)
    if rank == 0:
        coordinates = np.zeros(len(names), dtype=float)
        residual = float(np.linalg.norm(values))
    else:
        coordinates, residuals, *_ = np.linalg.lstsq(design, values, rcond=None)
        residual = (
            float(np.sqrt(residuals[0]))
            if residuals.size
            else float(np.linalg.norm(values - design @ coordinates))
        )
    return CirculationEstimate(
        names=names,
        coordinates=coordinates,
        residual_norm=residual,
        rank=rank,
    )


def cycle_circulation(edge_signal: np.ndarray, cycle: tuple[str, ...]) -> float:
    """Read circulation around one hard-coded cycle."""
    flow = edge_flow_from_cycle(FULL_FOOT_EDGES, cycle)
    return float(flow @ np.asarray(edge_signal, dtype=float) / np.dot(flow, flow))


def three_edge_phase_readout(edge_signal: np.ndarray) -> CirculationEstimate:
    """Fixed-cycle baseline: circulation around the trot and pace cycles only."""
    coordinates = np.asarray(
        [
            cycle_circulation(edge_signal, TROT_CYCLE),
            cycle_circulation(edge_signal, PACE_CYCLE),
        ],
        dtype=float,
    )
    return CirculationEstimate(
        names=("trot", "pace"),
        coordinates=coordinates,
        residual_norm=0.0,
        rank=2,
    )
