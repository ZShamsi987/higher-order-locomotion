import numpy as np
import pytest

from topocycle import ComplexSnapshot, DynamicComplexSequence, EdgeSignal
from topocycle.descriptors import (
    AdaptiveHarmonicDescriptor,
    DirectDifferenceDescriptor,
    FixedLeastSquaresCycleDescriptor,
)


def test_clean_adaptive_and_fixed_tie(one_cycle):
    signal = EdgeSignal.from_array(one_cycle, [1, 1, 1])
    adaptive = AdaptiveHarmonicDescriptor().fit_transform(one_cycle, signal)
    fixed = FixedLeastSquaresCycleDescriptor().fit_transform(one_cycle, signal)
    np.testing.assert_allclose(adaptive.values, fixed.values, atol=1e-12)


def test_masked_least_squares_is_defined_with_redundancy(one_cycle):
    signal = EdgeSignal.from_array(one_cycle, [1, 1, np.nan])
    adaptive = AdaptiveHarmonicDescriptor(missing_policy="masked_least_squares").fit_transform(
        one_cycle, signal
    )
    assert adaptive.defined
    assert len(adaptive.values) == 1


def test_fixed_error_policy_is_honest(one_cycle):
    descriptor = FixedLeastSquaresCycleDescriptor(missing_policy="error").fit(one_cycle)
    with pytest.raises(Exception, match="policy='error'"):
        descriptor.transform(EdgeSignal.from_array(one_cycle, [1, np.nan, 1]))


def test_direct_difference_and_absent_edge(one_cycle):
    descriptor = DirectDifferenceDescriptor(
        [("a", "b"), (("a", "b"), ("b", "c"))], missing_policy="drop_sample"
    ).fit(one_cycle)
    result = descriptor.transform(EdgeSignal.from_array(one_cycle, [3, 1, 2]))
    np.testing.assert_allclose(result.values, [3, 2])
    missing = descriptor.transform(EdgeSignal.from_mapping({("a", "b"): 3}))
    assert not missing.defined


def test_adaptive_reports_zero_harmonic_space(filled_triangle):
    result = AdaptiveHarmonicDescriptor().fit_transform(
        filled_triangle, EdgeSignal.from_array(filled_triangle, [1, 1, 1])
    )
    assert result.defined
    assert len(result.values) == 0
    assert result.reason == "topology_has_no_harmonic_component"


def test_dynamic_descriptor_dimensions_change(one_cycle, filled_triangle):
    sequence = DynamicComplexSequence(
        [ComplexSnapshot(one_cycle, 0), ComplexSnapshot(filled_triangle, 1)]
    )
    signals = [
        EdgeSignal.from_array(snapshot.complex, [1, 1, 1]) for snapshot in sequence.snapshots
    ]
    result = AdaptiveHarmonicDescriptor().fit_transform(sequence, signals)
    assert [len(value.values) for value in result] == [1, 0]
