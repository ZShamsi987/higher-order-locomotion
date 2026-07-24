import numpy as np

from topocycle.topology.alignment import align_harmonic_bases


def test_one_dimensional_sign_alignment():
    source = np.array([[1.0], [0.0]])
    target = -source
    result = align_harmonic_bases(source, target)
    assert result.status == "exact"
    assert result.method == "sign"
    np.testing.assert_allclose(result.aligned_source_basis, target)


def test_permutation_and_rotation_alignment():
    source = np.eye(3)[:, :2]
    rotation = np.array([[0, -1], [1, 0]], dtype=float)
    target = source @ rotation
    result = align_harmonic_bases(source, target)
    assert result.comparable
    assert result.method == "orthogonal_procrustes"
    np.testing.assert_allclose(result.aligned_source_basis, target, atol=1e-12)
    assert sorted(result.matched_components) == [(0, 1), (1, 0)]


def test_dimension_change_is_explicit():
    source = np.eye(3)[:, :2]
    target = np.eye(3)[:, :1]
    result = align_harmonic_bases(source, target)
    assert result.status == "undefined"
    assert not result.comparable
    assert result.source_dimension == 2
    assert result.target_dimension == 1
    assert result.unmatched_source


def test_zero_dimensional_alignment():
    result = align_harmonic_bases(np.empty((4, 0)), np.empty((4, 0)))
    assert result.status == "exact"
    assert result.score == 1.0
