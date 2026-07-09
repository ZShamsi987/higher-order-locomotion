import unittest

import torch

from holo.encoders.attention import (
    AttentionMorphologyEncoder,
    AttentionMorphologyPolicy,
    build_morphology_hop_indices,
)


class AttentionMorphologyEncoderTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(13)

    def test_shapes_match_common_encoder_contract(self) -> None:
        encoder = AttentionMorphologyEncoder(observation_dimension=14)
        observations = torch.randn(5, 12, 14)
        embeddings = encoder(observations)
        self.assertEqual(embeddings.shape, (5, 12, 32))

    def test_batch_dimensions_are_preserved(self) -> None:
        encoder = AttentionMorphologyEncoder(observation_dimension=14)
        observations = torch.randn(2, 3, 12, 14)
        embeddings = encoder(observations)
        self.assertEqual(embeddings.shape, (2, 3, 12, 32))

    def test_policy_outputs_bounded_shared_actions(self) -> None:
        policy = AttentionMorphologyPolicy(observation_dimension=14)
        observations = torch.randn(4, 12, 14)
        actions = policy(observations)
        self.assertEqual(actions.shape, (4, 12))
        self.assertTrue(torch.all(actions >= -1.0))
        self.assertTrue(torch.all(actions <= 1.0))

    def test_hop_indices_encode_morphology_distances(self) -> None:
        hops = build_morphology_hop_indices()
        self.assertEqual(hops.shape, (13, 13))
        self.assertTrue(
            torch.equal(torch.diag(hops), torch.zeros(13, dtype=torch.long))
        )
        self.assertTrue(torch.all(hops == hops.T))
        # trunk to fl hip is one morphology hop; trunk to fl calf is three.
        self.assertEqual(int(hops[0, 1]), 1)
        self.assertEqual(int(hops[0, 3]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
