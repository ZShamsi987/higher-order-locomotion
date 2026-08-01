"""Exact algebraic properties of the gait coordinate system on the foot complex."""

from __future__ import annotations

import numpy as np
import pytest

from holo.morphology.cell_complex import FULL_FOOT_EDGES
from holo.morphology.gait_homology import (
    GAIT_NAMES,
    PURE_GAIT_NAMES,
    coherence_pattern,
    gait_basis,
    gait_design_matrix,
    gait_generator_flows,
    identifiability,
    observed_edge_mask,
    readout_validity_report,
)
from holo.morphology.homology import betti_numbers, harmonic_projector, matrix_rank
from holo.morphology.gait_homology import contact_complex


def test_open_foot_complex_has_three_gait_classes():
    assert betti_numbers(contact_complex(())).beta1 == 3
    assert GAIT_NAMES == ("trot", "pace", "bound")


def test_generators_are_harmonic_and_orthogonal():
    flows = np.column_stack([gait_generator_flows()[name] for name in GAIT_NAMES])
    projector = harmonic_projector(contact_complex(()))
    assert np.allclose(projector @ flows, flows, atol=1e-12)
    assert np.allclose(flows.T @ flows, 4.0 * np.eye(3), atol=1e-12)


def test_harmonic_only_readout_cannot_represent_a_gait():
    """Harmonic-only readout is rank 2 on the four pure gaits and cannot separate them."""
    report = readout_validity_report()["harmonic_only_readout"]
    assert report["pace_generator_orthogonal_to_every_pure_gait"] is True
    assert report["bound_collides_with_pronk"] is True
    assert report["rank_over_the_four_pure_gaits"] == 2
    assert report["separates_all_four_pure_gaits"] is False


def test_gait_subspace_represents_all_four_pure_gaits_exactly():
    design = gait_design_matrix()
    expected = {
        "trot": [1.0, 0.0, 0.0],
        "pace": [0.0, 1.0, 0.0],
        "bound": [0.0, 0.0, 1.0],
        "pronk": [-1.0, -1.0, -1.0],
    }
    for gait, coordinates in expected.items():
        pattern = coherence_pattern(gait)
        solved, *_ = np.linalg.lstsq(design, pattern, rcond=None)
        assert np.allclose(solved, coordinates, atol=1e-9), gait
        assert np.linalg.norm(pattern - design @ solved) < 1e-9


def test_pronk_is_minus_the_sum_of_the_generators():
    patterns = gait_basis().coherence_patterns
    assert np.allclose(coherence_pattern("pronk"), -patterns.sum(axis=1), atol=1e-12)


def test_losing_one_leg_still_identifies_every_gait_coordinate():
    """With one leg's phase lost, the three readable edges still give rank 3."""
    result = identifiability(silent_feet=("FL",), stance_feet=("FL",))
    assert result.observed_edges == 3
    assert result.rank == 3
    assert result.identifiable is True


def test_losing_two_legs_loses_identifiability():
    result = identifiability(silent_feet=("FL", "RR"), stance_feet=("FL", "RR"))
    assert result.rank < len(GAIT_NAMES)
    assert result.identifiable is False


def test_observed_mask_drops_exactly_the_edges_touching_a_silent_foot():
    mask = observed_edge_mask(("FL",))
    for index, (source, target) in enumerate(FULL_FOOT_EDGES):
        assert mask[index] == ("FL" not in (source, target))


def test_stance_face_removes_a_cycle_from_homology():
    open_beta = betti_numbers(contact_complex(())).beta1
    supported_beta = betti_numbers(contact_complex(("FL", "FR", "RL"))).beta1
    assert supported_beta == open_beta - 1


def test_unknown_gait_is_rejected():
    with pytest.raises(ValueError):
        coherence_pattern("gallop")


def test_every_pure_gait_is_named():
    assert set(PURE_GAIT_NAMES) == {"trot", "pace", "bound", "pronk"}
    assert matrix_rank(gait_design_matrix()) == 3
