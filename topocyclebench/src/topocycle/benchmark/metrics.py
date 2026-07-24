"""Reusable scalar metrics that preserve undefined outcomes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from topocycle.models.results import HarmonicCoordinate, HodgeDecompositionResult


def signal_reconstruction_error(reference: ArrayLike, reconstruction: ArrayLike) -> float:
    """Return relative L2 reconstruction error over finite paired values."""
    truth = np.asarray(reference, dtype=float).reshape(-1)
    estimate = np.asarray(reconstruction, dtype=float).reshape(-1)
    if truth.shape != estimate.shape:
        return float("nan")
    mask = np.isfinite(truth) & np.isfinite(estimate)
    if not np.any(mask):
        return float("nan")
    return float(
        np.linalg.norm(truth[mask] - estimate[mask]) / max(np.linalg.norm(truth[mask]), 1e-12)
    )


def harmonic_projection_residual(result: HarmonicCoordinate) -> float:
    """Return a coordinate result's projection residual or NaN when undefined."""
    return (
        float(result.projection_error)
        if result.defined and result.projection_error is not None
        else float("nan")
    )


def hodge_energy_fractions(result: HodgeDecompositionResult) -> dict[str, float]:
    """Extract gradient, curl, and harmonic energy fractions."""
    return {
        name: float(result.energy[f"{name}_fraction"]) for name in ("gradient", "curl", "harmonic")
    }


def coordinate_mean_squared_error(reference: ArrayLike, estimate: ArrayLike) -> float:
    """Return coordinate MSE, refusing comparisons across dimensions."""
    truth = np.asarray(reference, dtype=float).reshape(-1)
    value = np.asarray(estimate, dtype=float).reshape(-1)
    if (
        truth.shape != value.shape
        or not np.all(np.isfinite(truth))
        or not np.all(np.isfinite(value))
    ):
        return float("nan")
    return float(np.mean((truth - value) ** 2)) if truth.size else 0.0


def angular_error(reference: ArrayLike, estimate: ArrayLike) -> float:
    """Return mean absolute wrapped angular error in radians."""
    truth = np.asarray(reference, dtype=float).reshape(-1)
    value = np.asarray(estimate, dtype=float).reshape(-1)
    if truth.shape != value.shape:
        return float("nan")
    mask = np.isfinite(truth) & np.isfinite(value)
    if not np.any(mask):
        return float("nan")
    wrapped = (value[mask] - truth[mask] + np.pi) % (2 * np.pi) - np.pi
    return float(np.mean(np.abs(wrapped)))


def descriptor_availability(results: Sequence[HarmonicCoordinate]) -> float:
    """Return the fraction of samples with explicitly defined output."""
    return float(np.mean([result.defined for result in results])) if results else float("nan")


def undefined_output_rate(results: Sequence[HarmonicCoordinate]) -> float:
    """Return the complement of descriptor availability."""
    value = descriptor_availability(results)
    return 1.0 - value if np.isfinite(value) else value


def classification_accuracy(reference: ArrayLike, predicted: ArrayLike) -> float:
    """Return ordinary classification accuracy."""
    truth = np.asarray(reference).reshape(-1)
    estimate = np.asarray(predicted).reshape(-1)
    if truth.shape != estimate.shape or truth.size == 0:
        return float("nan")
    return float(np.mean(truth == estimate))


def balanced_classification_accuracy(reference: ArrayLike, predicted: ArrayLike) -> float:
    """Return macro-average recall without a scikit-learn dependency."""
    truth = np.asarray(reference).reshape(-1)
    estimate = np.asarray(predicted).reshape(-1)
    if truth.shape != estimate.shape or truth.size == 0:
        return float("nan")
    recalls = [np.mean(estimate[truth == label] == label) for label in np.unique(truth)]
    return float(np.mean(recalls))


def nearest_centroid_predictions(
    results: Sequence[HarmonicCoordinate], labels: ArrayLike
) -> np.ndarray:
    """Create a deterministic diagnostic classifier over equal-dimensional outputs."""
    label_values = np.asarray(labels, dtype=str).reshape(-1)
    if len(results) != len(label_values) or not results:
        return np.full(len(label_values), "undefined", dtype=object)
    dimensions = [len(result.values) for result in results if result.defined]
    if not dimensions:
        return np.full(len(label_values), "undefined", dtype=object)
    modal_dimension = max(set(dimensions), key=dimensions.count)
    valid = np.array(
        [
            result.defined
            and len(result.values) == modal_dimension
            and np.all(np.isfinite(result.values))
            for result in results
        ]
    )
    if not np.any(valid):
        return np.full(len(label_values), "undefined", dtype=object)
    coordinates = np.vstack(
        [result.values for result, keep in zip(results, valid, strict=True) if keep]
    )
    valid_labels = label_values[valid]
    centroids = {
        label: np.mean(coordinates[valid_labels == label], axis=0)
        for label in np.unique(valid_labels)
    }
    predictions = np.full(len(results), "undefined", dtype=object)
    for index, result in enumerate(results):
        if not valid[index]:
            continue
        predictions[index] = min(
            centroids,
            key=lambda label: float(np.linalg.norm(result.values - centroids[label])),
        )
    return predictions


def transition_detection_latency(
    true_transition_indices: Iterable[int], detected_transition_indices: Iterable[int]
) -> float:
    """Return mean nonnegative sample latency to the next detected transition."""
    detected = sorted(map(int, detected_transition_indices))
    latencies = []
    for truth in map(int, true_transition_indices):
        future = [index for index in detected if index >= truth]
        if future:
            latencies.append(future[0] - truth)
    return float(np.mean(latencies)) if latencies else float("nan")


def recovery_time(
    defined: ArrayLike, transition_indices: Iterable[int], stable_samples: int = 1
) -> float:
    """Return mean samples after transitions until output is stably defined."""
    availability = np.asarray(defined, dtype=bool).reshape(-1)
    recoveries: list[int] = []
    for transition in map(int, transition_indices):
        for index in range(transition, len(availability) - stable_samples + 1):
            if np.all(availability[index : index + stable_samples]):
                recoveries.append(index - transition)
                break
    return float(np.mean(recoveries)) if recoveries else float("nan")


def coordinate_discontinuity(
    results: Sequence[HarmonicCoordinate], transition_indices: Iterable[int]
) -> float:
    """Return mean coordinate jump where dimensions and availability permit comparison."""
    jumps = []
    for index in map(int, transition_indices):
        if index <= 0 or index >= len(results):
            continue
        previous, current = results[index - 1], results[index]
        if previous.defined and current.defined and previous.values.shape == current.values.shape:
            jumps.append(float(np.linalg.norm(current.values - previous.values)))
    return float(np.mean(jumps)) if jumps else float("nan")


def basis_alignment_score(scores: Iterable[float | None]) -> float:
    """Return mean finite basis-alignment score."""
    values = np.asarray([value for value in scores if value is not None], dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else float("nan")


def cross_system_coordinate_agreement(first: ArrayLike, second: ArrayLike) -> float:
    """Return one minus normalized coordinate disagreement for equal shapes."""
    left = np.asarray(first, dtype=float)
    right = np.asarray(second, dtype=float)
    if left.shape != right.shape or left.size == 0:
        return float("nan")
    denominator = max(float(np.linalg.norm(left) + np.linalg.norm(right)), 1e-12)
    return float(1.0 - 2.0 * np.linalg.norm(left - right) / denominator)


def memory_use_bytes(*values: Any) -> int:
    """Estimate memory held by supplied NumPy-like arrays."""
    return int(sum(np.asarray(value).nbytes for value in values))
