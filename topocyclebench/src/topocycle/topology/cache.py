"""Instance-local operator cache for repeated topology modes."""

from __future__ import annotations

from dataclasses import dataclass, field

from topocycle.models.complex import CellComplex
from topocycle.models.results import HarmonicBasis
from topocycle.topology.homology import harmonic_basis
from topocycle.topology.incidence import HodgeOperators, hodge_laplacians
from topocycle.topology.validation import validate_complex


@dataclass(frozen=True)
class OperatorBundle:
    """Validated operators and harmonic basis for one topology key."""

    operators: HodgeOperators
    basis: HarmonicBasis
    boundary_residual: float


@dataclass
class OperatorCache:
    """Explicit, non-global topology-operator cache."""

    tolerance: float = 1e-10
    _entries: dict[str, OperatorBundle] = field(default_factory=dict, init=False)
    hits: int = 0
    misses: int = 0

    def get(self, complex_: CellComplex) -> OperatorBundle:
        """Return cached operators or construct them once."""
        key = complex_.topology_key
        if key in self._entries:
            self.hits += 1
            return self._entries[key]
        self.misses += 1
        report = validate_complex(complex_, self.tolerance)
        operators = hodge_laplacians(complex_)
        basis = harmonic_basis(complex_, self.tolerance, operators)
        bundle = OperatorBundle(operators, basis, report.boundary_residual)
        self._entries[key] = bundle
        return bundle

    def clear(self) -> None:
        """Discard cached modes and counters."""
        self._entries.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)
