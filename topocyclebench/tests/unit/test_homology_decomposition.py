import numpy as np
import pytest
import scipy.sparse as sp

from topocycle import EdgeSignal
from topocycle.decomposition import hodge_decompose
from topocycle.exceptions import SignalValidationError
from topocycle.topology import first_betti_number, harmonic_basis, hodge_laplacians
from topocycle.topology.homology import numerical_rank


def test_fixture_betti_numbers(one_cycle, filled_triangle, two_cycles, quadruped_k4):
    assert first_betti_number(one_cycle) == 1
    assert first_betti_number(filled_triangle) == 0
    assert first_betti_number(two_cycles) == 2
    assert first_betti_number(quadruped_k4) == 3


def test_harmonic_basis_is_orthonormal_and_in_kernel(two_cycles):
    basis = harmonic_basis(two_cycles)
    operators = hodge_laplacians(two_cycles)
    np.testing.assert_allclose(basis.vectors.T @ basis.vectors, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(operators.b1 @ basis.vectors, 0, atol=1e-12)
    np.testing.assert_allclose(operators.b2.T @ basis.vectors, 0, atol=1e-12)


def test_hodge_reconstruction_and_orthogonality(quadruped_k4):
    signal = np.array([0.2, -0.7, 1.3, 0.4, -0.1, 0.9])
    result = hodge_decompose(quadruped_k4, signal)
    np.testing.assert_allclose(
        result.original,
        result.gradient + result.curl + result.harmonic + result.residual,
        atol=1e-12,
    )
    assert result.reconstruction_error < 1e-12
    assert result.orthogonality_error < 1e-12


def test_pure_cycle_is_harmonic(one_cycle):
    result = hodge_decompose(one_cycle, [1, 1, 1])
    np.testing.assert_allclose(result.harmonic, [1, 1, 1], atol=1e-12)
    assert result.energy["harmonic_fraction"] == pytest.approx(1.0)


def test_filled_cycle_is_curl(filled_triangle):
    result = hodge_decompose(filled_triangle, [1, 1, 1])
    np.testing.assert_allclose(result.curl, [1, 1, 1], atol=1e-12)
    assert result.energy["curl_fraction"] == pytest.approx(1.0)


def test_missing_decomposition_input_is_rejected(one_cycle):
    signal = EdgeSignal.from_mapping({("a", "b"): 1, ("b", "c"): 1})
    with pytest.raises(SignalValidationError, match="explicit missing-data policy"):
        hodge_decompose(one_cycle, signal)


def test_sparse_rank_path_resolves_nullity_without_densifying():
    matrix = sp.diags([1.0, 2.0, 0.0, 0.0], format="csr")
    assert numerical_rank(matrix, dense_threshold=2) == 2
