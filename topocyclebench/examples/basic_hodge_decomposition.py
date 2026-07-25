"""Minimal fixed-complex Hodge decomposition."""

from topocycle import CellComplex, EdgeSignal
from topocycle.decomposition import hodge_decompose

complex_ = CellComplex(
    ["a", "b", "c", "d"],
    [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("a", "c")],
    [["a", "b", "c"]],
)
signal = EdgeSignal.from_array(complex_, [0.8, 0.7, 0.9, 0.8, 0.1])
result = hodge_decompose(complex_, signal)
print(result.energy)
print(f"reconstruction error: {result.reconstruction_error:.3e}")
