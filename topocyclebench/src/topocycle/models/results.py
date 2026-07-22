"""Numerical and benchmark result models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class HarmonicBasis:
    """An orthonormal basis for the harmonic edge-signal subspace."""

    vectors: NDArray[np.float64]
    edge_ids: tuple[str, ...]
    eigenvalues: NDArray[np.float64] = field(default_factory=lambda: np.empty(0))
    tolerance: float = 1e-10
    method: str = "dense_null_space"
    topology_key: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.vectors = np.asarray(self.vectors, dtype=float)
        if self.vectors.ndim != 2 or self.vectors.shape[0] != len(self.edge_ids):
            raise ValueError("Harmonic basis rows must match edge IDs")
        self.eigenvalues = np.asarray(self.eigenvalues, dtype=float).reshape(-1)

    @property
    def dimension(self) -> int:
        """Return the first Betti number represented by this basis."""
        return int(self.vectors.shape[1])

    def project(
        self, signal: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return basis coordinates and the projected edge signal."""
        values = np.asarray(signal, dtype=float).reshape(-1)
        if values.shape[0] != self.vectors.shape[0]:
            raise ValueError("Signal length and harmonic basis ambient dimension differ")
        coordinates = self.vectors.T @ values
        return coordinates, self.vectors @ coordinates

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        """Return JSON-compatible metadata, optionally including numerical arrays."""
        result: dict[str, Any] = {
            "edge_ids": list(self.edge_ids),
            "dimension": self.dimension,
            "tolerance": self.tolerance,
            "method": self.method,
            "topology_key": self.topology_key,
            "metadata": dict(self.metadata),
        }
        if include_arrays:
            result.update(vectors=self.vectors.tolist(), eigenvalues=self.eigenvalues.tolist())
        return result


@dataclass
class HodgeDecompositionResult:
    """Orthogonal gradient, curl, and harmonic decomposition of an edge signal."""

    original: NDArray[np.float64]
    gradient: NDArray[np.float64]
    curl: NDArray[np.float64]
    harmonic: NDArray[np.float64]
    residual: NDArray[np.float64]
    energy: dict[str, float]
    reconstruction_error: float
    orthogonality_error: float
    tolerance: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        value: dict[str, Any] = {
            "energy": dict(self.energy),
            "reconstruction_error": self.reconstruction_error,
            "orthogonality_error": self.orthogonality_error,
            "tolerance": self.tolerance,
            "metadata": dict(self.metadata),
        }
        if include_arrays:
            for name in ("original", "gradient", "curl", "harmonic", "residual"):
                value[name] = getattr(self, name).tolist()
        return value


@dataclass
class HarmonicCoordinate:
    """Harmonic descriptor output for one topology snapshot."""

    values: NDArray[np.float64]
    defined: bool
    topology_key: str | None = None
    timestamp: float | int | str | None = None
    harmonic_energy: float | None = None
    projection_error: float | None = None
    reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=float).reshape(-1)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "values": self.values.tolist(),
            "defined": self.defined,
            "topology_key": self.topology_key,
            "timestamp": self.timestamp,
            "harmonic_energy": self.harmonic_energy,
            "projection_error": self.projection_error,
            "reason": self.reason,
            "metadata": dict(self.metadata),
        }


@dataclass
class BasisAlignmentResult:
    """Explicit report for an attempted harmonic-basis alignment."""

    source_dimension: int
    target_dimension: int
    aligned_source_basis: NDArray[np.float64]
    transform: NDArray[np.float64]
    matched_components: list[tuple[int, int]]
    unmatched_source: list[int]
    unmatched_target: list[int]
    score: float | None
    status: str
    method: str
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def comparable(self) -> bool:
        """Whether all coordinates have a dimension-compatible comparison."""
        return self.source_dimension == self.target_dimension and self.status != "undefined"

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        """Return a JSON-compatible report."""
        result: dict[str, Any] = {
            "source_dimension": self.source_dimension,
            "target_dimension": self.target_dimension,
            "matched_components": [list(match) for match in self.matched_components],
            "unmatched_source": self.unmatched_source,
            "unmatched_target": self.unmatched_target,
            "score": self.score,
            "status": self.status,
            "method": self.method,
            "message": self.message,
            "comparable": self.comparable,
            "metadata": dict(self.metadata),
        }
        if include_arrays:
            result["aligned_source_basis"] = self.aligned_source_basis.tolist()
            result["transform"] = self.transform.tolist()
        return result


@dataclass
class BenchmarkResult:
    """Serializable output of a descriptor evaluation in one trial."""

    scenario: str
    descriptor: str
    trial: int
    seed: int
    metrics: dict[str, float | int | None]
    configuration: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        """Flatten core fields and metrics into a tabular record."""
        return {
            "scenario": self.scenario,
            "descriptor": self.descriptor,
            "trial": self.trial,
            "seed": self.seed,
            **self.metrics,
        }


@dataclass
class BenchmarkScenario:
    """Named deterministic benchmark scenario configuration."""

    name: str
    parameters: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "name": self.name,
            "parameters": dict(self.parameters),
            "seed": self.seed,
            "metadata": dict(self.metadata),
        }


@dataclass
class ExperimentManifest:
    """Reproducibility metadata for a saved experiment."""

    experiment_id: str
    package_version: str
    created_at: str
    environment: dict[str, Any]
    configuration: dict[str, Any]
    descriptors: list[dict[str, Any]]
    random_seeds: list[int]
    input_dataset_hash: str | None = None
    git_commit: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "experiment_id": self.experiment_id,
            "package_version": self.package_version,
            "created_at": self.created_at,
            "environment": self.environment,
            "configuration": self.configuration,
            "descriptors": self.descriptors,
            "random_seeds": self.random_seeds,
            "input_dataset_hash": self.input_dataset_hash,
            "git_commit": self.git_commit,
        }
