"""Domain-adapter extension interface and generated dataset model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from topocycle.models.sequence import DynamicComplexSequence
from topocycle.models.signals import EdgeSignal, SignalBatch


@dataclass
class AdapterOutput:
    """Domain-neutral output consumed by descriptors and benchmarks."""

    sequence: DynamicComplexSequence
    signals: list[EdgeSignal]
    labels: NDArray[np.str_] | None = None
    timestamps: NDArray[np.float64] | None = None
    latent: dict[str, NDArray[Any]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.signals) != len(self.sequence.snapshots):
            raise ValueError("Adapter signal and snapshot counts differ")
        if self.labels is not None:
            self.labels = np.asarray(self.labels, dtype=str)
            if len(self.labels) != len(self.signals):
                raise ValueError("Adapter label and signal counts differ")
        if self.timestamps is None:
            self.timestamps = np.asarray(
                [float(snapshot.timestamp) for snapshot in self.sequence.snapshots], dtype=float
            )

    def signal_batch(self) -> SignalBatch:
        """Embed varying active edge sets into their first-seen union edge order."""
        edge_ids = tuple(
            dict.fromkeys(
                edge_id
                for snapshot in self.sequence.snapshots
                for edge_id in snapshot.complex.edge_ids
            )
        )
        values = np.full((len(self.signals), len(edge_ids)), np.nan)
        union_index = {edge_id: index for index, edge_id in enumerate(edge_ids)}
        for sample_index, (signal, snapshot) in enumerate(
            zip(self.signals, self.sequence.snapshots, strict=True)
        ):
            active = signal.to_array(snapshot.complex)
            for local_index, edge_id in enumerate(snapshot.complex.edge_ids):
                values[sample_index, union_index[edge_id]] = active[local_index]
        return SignalBatch(values, edge_ids, self.timestamps)

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return JSON-compatible metadata without embedding large arrays."""
        return {
            "samples": len(self.signals),
            "labels": None if self.labels is None else sorted(set(self.labels.tolist())),
            "topology_modes": list(self.sequence.topology_modes),
            "topology_changed": self.sequence.topology_changed,
            "latent_arrays": {name: list(value.shape) for name, value in self.latent.items()},
            "metadata": dict(self.metadata),
        }


class DomainAdapter(ABC):
    """Abstract extension point for domain-specific signal generation/conversion."""

    @abstractmethod
    def generate(self, **configuration: Any) -> AdapterOutput:
        """Generate or convert data into a dynamic complex and edge signals."""

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        """Return adapter configuration metadata."""
