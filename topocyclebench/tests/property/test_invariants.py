import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from topocycle import CellComplex, EdgeSignal
from topocycle.decomposition import hodge_decompose
from topocycle.topology import first_betti_number


@given(st.lists(st.floats(-5, 5, allow_nan=False, allow_infinity=False), min_size=3, max_size=3))
@settings(max_examples=25)
def test_orientation_reversal_changes_coordinates_not_physics(values):
    original = CellComplex(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
    reversed_edge = CellComplex(["a", "b", "c"], [("b", "a"), ("b", "c"), ("c", "a")])
    original_signal = EdgeSignal.from_array(original, values)
    reversed_signal = EdgeSignal.from_array(reversed_edge, [-values[0], values[1], values[2]])
    first = hodge_decompose(original, original_signal)
    second = hodge_decompose(reversed_edge, reversed_signal)
    np.testing.assert_allclose(
        first.harmonic, [-second.harmonic[0], *second.harmonic[1:]], atol=1e-9
    )
    assert first.energy["harmonic"] == pytest.approx(second.energy["harmonic"], abs=1e-9)


@given(st.permutations(["a", "b", "c", "d"]))
def test_relabeling_preserves_betti(permutation):
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    complex_ = CellComplex(permutation, [(permutation[a], permutation[b]) for a, b in edges])
    assert first_betti_number(complex_) == 2


def test_geometry_metadata_does_not_change_betti():
    first = CellComplex(
        ["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")], metadata={"scale": 1}
    )
    second = CellComplex(
        ["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")], metadata={"scale": 99}
    )
    assert first_betti_number(first) == first_betti_number(second) == 1
    assert first.topology_key == second.topology_key


def test_adding_independent_face_reduces_betti():
    cycle = CellComplex(["a", "b", "c"], [("a", "b"), ("b", "c"), ("c", "a")])
    assert first_betti_number(cycle.with_faces([["a", "b", "c"]])) == first_betti_number(cycle) - 1
