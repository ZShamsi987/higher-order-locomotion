"""Built-in domain adapters."""

from topocycle.adapters.base import AdapterOutput, DomainAdapter
from topocycle.adapters.oscillators import SyntheticOscillatorAdapter, wrap_phase
from topocycle.adapters.quadruped import CANONICAL_FEET, QuadrupedGaitAdapter

__all__ = [
    "AdapterOutput",
    "CANONICAL_FEET",
    "DomainAdapter",
    "QuadrupedGaitAdapter",
    "SyntheticOscillatorAdapter",
    "wrap_phase",
]
