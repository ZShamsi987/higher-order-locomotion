"""Track a harmonic cycle as a face fills and later disappears."""

from topocycle import CellComplex, ComplexSnapshot, DynamicComplexSequence, EdgeSignal
from topocycle.descriptors import AdaptiveHarmonicDescriptor

cycle = CellComplex(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
filled = cycle.with_faces([["a", "b", "c"]])
sequence = DynamicComplexSequence(
    [ComplexSnapshot(cycle, 0), ComplexSnapshot(filled, 1), ComplexSnapshot(cycle, 2)]
)
signals = [EdgeSignal.from_array(snapshot.complex, [1, 1, 1]) for snapshot in sequence.snapshots]
coordinates = AdaptiveHarmonicDescriptor().fit_transform(sequence, signals)

print("beta_1:", [snapshot.beta_1 for snapshot in sequence.snapshots])
print("coordinates:", [coordinate.to_dict() for coordinate in coordinates])
print("transitions:", [transition.to_dict() for transition in sequence.transitions])
