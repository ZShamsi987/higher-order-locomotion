"""Common cycle-descriptor extension interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class CycleDescriptor(ABC):
    """Abstract interface implemented by all cycle descriptors."""

    @abstractmethod
    def fit(self, complex_or_sequence: Any, signals: Any = None) -> CycleDescriptor:
        """Prepare the descriptor for a complex or dynamic sequence."""

    @abstractmethod
    def transform(self, signals: Any, topology: Any = None) -> Any:
        """Transform one or more signals into descriptor coordinates."""

    def fit_transform(self, complex_or_sequence: Any, signals: Any) -> Any:
        """Fit and transform using the same topology input."""
        return self.fit(complex_or_sequence, signals).transform(signals)

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        """Return configuration and fitted-state metadata."""


class LearnedCycleDescriptor(CycleDescriptor, ABC):
    """Extension point for future PCA, autoencoder, or learned embeddings."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Stable learned-model identifier for experiment manifests."""
