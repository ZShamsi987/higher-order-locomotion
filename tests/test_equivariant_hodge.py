import unittest

import torch

from holo.encoders.eq_hodge import (
    EquivariantHigherOrderMorphologyEncoder,
    EquivariantHigherOrderMorphologyPolicy,
    joint_permutation,
    permute_joint_tensor,
    transform_joint_actions,
    transform_joint_observations,
)
from holo.morphology.symmetry import (
    DIAGONAL,
    FORE_AFT,
    LEFT_RIGHT,
    QUADRUPED_SYMMETRIES,
)
from holo.policies.joint_type_policy import JOINT_NAMES, JOINT_TYPES


class EquivariantHodgeEncoderTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(21)

    def test_joint_permutation_swaps_leg_modules(self) -> None:
        permutation = joint_permutation(LEFT_RIGHT)
        fl_hip = JOINT_NAMES.index("FL_hip_joint")
        fr_hip = JOINT_NAMES.index("FR_hip_joint")
        self.assertEqual(permutation[fr_hip], fl_hip)
        self.assertEqual(permutation[fl_hip], fr_hip)

    def test_group_averaged_encoder_is_left_right_equivariant(self) -> None:
        encoder = EquivariantHigherOrderMorphologyEncoder(
            observation_dimension=12,
            hidden_dimension=24,
            embedding_dimension=16,
            number_of_layers=1,
        )
        encoder.eval()
        observations = torch.randn(2, 12, 12)
        transformed = permute_joint_tensor(observations, LEFT_RIGHT)

        with torch.no_grad():
            baseline_embeddings = encoder(observations)
            transformed_embeddings = encoder(transformed)

        expected = permute_joint_tensor(baseline_embeddings, LEFT_RIGHT)
        torch.testing.assert_close(
            transformed_embeddings,
            expected,
            rtol=1e-5,
            atol=1e-6,
        )

    def test_shapes_match_common_encoder_contract(self) -> None:
        encoder = EquivariantHigherOrderMorphologyEncoder(observation_dimension=14)
        observations = torch.randn(3, 12, 14)
        embeddings = encoder(observations)
        self.assertEqual(embeddings.shape, (3, 12, 32))

    def test_signed_deployable_reflection_is_involutive(self) -> None:
        observations = torch.randn(2, 12, 21)
        actions = torch.randn(2, 12)
        for operation in QUADRUPED_SYMMETRIES:
            torch.testing.assert_close(
                transform_joint_observations(
                    transform_joint_observations(observations, operation), operation
                ),
                observations,
            )
            torch.testing.assert_close(
                transform_joint_actions(
                    transform_joint_actions(actions, operation), operation
                ),
                actions,
            )

    def test_joint_proprioception_signs_follow_physical_joint_types_in_every_frame(self) -> None:
        observations = torch.randn(2, 12, 42)
        expected_flipped_types = {
            LEFT_RIGHT.name: {"HAA"},
            FORE_AFT.name: {"HFE", "KFE"},
            DIAGONAL.name: {"HAA", "HFE", "KFE"},
        }
        for operation in (LEFT_RIGHT, FORE_AFT, DIAGONAL):
            transformed = transform_joint_observations(observations, operation)
            permuted = permute_joint_tensor(observations, operation)
            signs = torch.tensor(
                [
                    -1.0 if joint_type in expected_flipped_types[operation.name] else 1.0
                    for joint_type in JOINT_TYPES
                ]
            )
            for frame_offset in (0, 21):
                for column in (0, 1, 2):
                    torch.testing.assert_close(
                        transformed[..., frame_offset + column],
                        permuted[..., frame_offset + column] * signs,
                    )

    def test_proprioceptive_and_action_signs_match_for_every_operation(self) -> None:
        observations = torch.zeros(2, 12, 21)
        observations[..., 0] = 1.0
        actions = torch.ones(2, 12)
        for operation in QUADRUPED_SYMMETRIES:
            transformed_observations = transform_joint_observations(observations, operation)
            transformed_actions = transform_joint_actions(actions, operation)
            torch.testing.assert_close(transformed_observations[..., 0], transformed_actions)

    def test_complete_policy_is_signed_left_right_equivariant(self) -> None:
        policy = EquivariantHigherOrderMorphologyPolicy(
            observation_dimension=21, hidden_dimension=24, embedding_dimension=16,
            number_of_layers=1, actor_hidden_dimension=12,
        ).eval()
        observations = torch.randn(2, 12, 21)
        with torch.no_grad():
            baseline = policy(observations)
            reflected = policy(transform_joint_observations(observations, LEFT_RIGHT))
        torch.testing.assert_close(
            reflected, transform_joint_actions(baseline, LEFT_RIGHT), rtol=1e-5, atol=1e-5
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
