"""Hodge decomposition of oriented edge signals."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from topocycle.decomposition.solvers import least_squares_projection
from topocycle.exceptions import SignalValidationError
from topocycle.models.complex import CellComplex
from topocycle.models.results import HodgeDecompositionResult
from topocycle.models.signals import EdgeSignal
from topocycle.topology.homology import harmonic_basis
from topocycle.topology.incidence import HodgeOperators, hodge_laplacians
from topocycle.topology.validation import validate_complex


def _coerce_signal(complex_: CellComplex, signal: EdgeSignal | ArrayLike) -> np.ndarray:
    values = (
        signal.to_array(complex_)
        if isinstance(signal, EdgeSignal)
        else np.asarray(signal, dtype=float)
    )
    values = values.reshape(-1)
    if values.shape[0] != len(complex_.edges):
        raise SignalValidationError(
            f"Expected {len(complex_.edges)} edge values, received {len(values)}"
        )
    if not np.all(np.isfinite(values)):
        raise SignalValidationError(
            "Hodge decomposition requires finite values on every active edge; "
            "apply an explicit missing-data policy first"
        )
    return values


def hodge_decompose(
    complex_: CellComplex,
    signal: EdgeSignal | ArrayLike,
    *,
    tolerance: float = 1e-10,
    verify: bool = True,
    operators: HodgeOperators | None = None,
) -> HodgeDecompositionResult:
    """Decompose an edge signal into gradient, curl, and harmonic components."""
    validate_complex(complex_, tolerance)
    ops = operators or hodge_laplacians(complex_)
    values = _coerce_signal(complex_, signal)

    _, gradient = least_squares_projection(ops.b1.T, values, tolerance=tolerance)
    _, curl = least_squares_projection(ops.b2, values, tolerance=tolerance)
    basis = harmonic_basis(complex_, tolerance, ops)
    harmonic = basis.vectors @ (basis.vectors.T @ values)
    residual = values - gradient - curl - harmonic
    scale = max(float(np.linalg.norm(values)), 1.0)
    reconstruction_error = float(np.linalg.norm(residual) / scale)
    pairwise = (
        abs(float(gradient @ curl)),
        abs(float(gradient @ harmonic)),
        abs(float(curl @ harmonic)),
    )
    orthogonality_error = max(pairwise, default=0.0) / max(float(values @ values), 1.0)
    if verify and reconstruction_error > tolerance * max(10.0, len(values)):
        raise RuntimeError(
            "Hodge reconstruction failed numerical verification: "
            f"relative error {reconstruction_error:.3e}, tolerance {tolerance:.3e}"
        )

    total = float(values @ values)
    component_energy = {
        "total": total,
        "gradient": float(gradient @ gradient),
        "curl": float(curl @ curl),
        "harmonic": float(harmonic @ harmonic),
        "residual": float(residual @ residual),
    }
    denominator = total if total > tolerance else 1.0
    component_energy.update(
        {
            f"{name}_fraction": component_energy[name] / denominator
            for name in ("gradient", "curl", "harmonic")
        }
    )
    return HodgeDecompositionResult(
        values,
        gradient,
        curl,
        harmonic,
        residual,
        component_energy,
        reconstruction_error,
        orthogonality_error,
        tolerance,
        {
            "topology_key": complex_.topology_key,
            "betti_1": basis.dimension,
            "edge_ids": list(complex_.edge_ids),
        },
    )
