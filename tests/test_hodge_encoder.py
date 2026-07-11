import unittest

import numpy as np
import torch

from holo.encoders.gnn import PairwiseMorphologyGNNEncoder
from holo.encoders.hodge import (
    HigherOrderMorphologyEncoder,
    HigherOrderMorphologyPolicy,
)
from holo.morphology.hodge_ops import verify_boundary_of_boundary_is_zero
from holo.morphology.policy_complex import (
    build_policy_morphology_complex,
    joint_node_indices,
)
from holo.policies.joint_type_policy import JOINT_NAMES


class PolicyComplexTests(unittest.TestCase):
    def test_boundary_of_boundary_is_zero(self) -> None:
        complex_ = build_policy_morphology_complex()
        b1 = complex_.incidence_b1()
        b2 = complex_.incidence_b2()
        self.assertEqual(b1.shape, (17, 26))
        self.assertEqual(b2.shape, (26, 5))
        self.assertTrue(verify_boundary_of_boundary_is_zero(b1, b2))

    def test_all_twelve_joints_are_nodes(self) -> None:
        complex_ = build_policy_morphology_complex()
        for joint_name in JOINT_NAMES:
            self.assertIn(joint_name, complex_.nodes)
        self.assertEqual(len(joint_node_indices()), 12)


class HigherOrderEncoderTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(3)

    def test_shapes_match_pairwise_contract(self) -> None:
        encoder = HigherOrderMorphologyEncoder(observation_dimension=12)
        observations = torch.randn(4, 12, 12)
        embeddings = encoder(observations)
        self.assertEqual(embeddings.shape, (4, 12, 32))

    def test_policy_outputs_bounded_shared_actions(self) -> None:
        policy = HigherOrderMorphologyPolicy(observation_dimension=12)
        observations = torch.randn(2, 12, 12)
        actions = policy(observations)
        self.assertEqual(actions.shape, (2, 12))
        self.assertTrue(torch.all(actions.abs() <= 1.0))
        self.assertIs(
            policy.actor_for_joint("FL_calf_joint"),
            policy.actor_for_joint("RR_calf_joint"),
        )

    def test_dropping_faces_removes_the_up_laplacian_pathway(self) -> None:
        # with faces on, perturbing one foot's incident structure can reach the
        # diagonal partner through a 2-cell in a single layer; with faces off it
        # cannot. here we check that the up-pathway adds parameters.
        with_faces = HigherOrderMorphologyEncoder(
            observation_dimension=12, number_of_layers=1, use_faces=True
        )
        without_faces = HigherOrderMorphologyEncoder(
            observation_dimension=12, number_of_layers=1, use_faces=False
        )
        self.assertLess(
            sum(p.numel() for p in without_faces.parameters()),
            sum(p.numel() for p in with_faces.parameters()),
        )

    def test_parameter_count_is_within_a_small_factor_of_pairwise(self) -> None:
        hodge = HigherOrderMorphologyEncoder(observation_dimension=12)
        gnn = PairwiseMorphologyGNNEncoder(observation_dimension=12)
        hodge_params = sum(p.numel() for p in hodge.parameters())
        gnn_params = sum(p.numel() for p in gnn.parameters())
        # same order of magnitude; the extra params are the face pathway.
        self.assertLess(hodge_params, 6 * gnn_params)

    def test_batch_dimensions_are_preserved(self) -> None:
        encoder = HigherOrderMorphologyEncoder(observation_dimension=12)
        observations = torch.randn(3, 5, 12, 12)
        embeddings = encoder(observations)
        self.assertEqual(embeddings.shape, (3, 5, 12, 32))


if __name__ == "__main__":
    unittest.main(verbosity=2)
