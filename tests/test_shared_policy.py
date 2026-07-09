import unittest

import torch

from holo.policies.joint_type_policy import (
    JOINT_NAMES,
    OBSERVATION_FEATURES,
    SharedJointTypePolicy,
    create_fake_observations,
)


class SharedJointTypePolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(3)
        self.policy = SharedJointTypePolicy()

    def test_forward_shape_and_action_bounds(self) -> None:
        observations = create_fake_observations(batch_size=5)
        actions = self.policy(observations)

        self.assertEqual(actions.shape, (5, 12))
        self.assertTrue(torch.all(actions >= -1.0))
        self.assertTrue(torch.all(actions <= 1.0))

    def test_unbatched_forward_shape(self) -> None:
        observations = create_fake_observations(batch_size=1)[0]
        actions = self.policy(observations)
        self.assertEqual(actions.shape, (12,))

    def test_all_joints_of_same_type_share_actor_object(self) -> None:
        for part in ("hip", "thigh", "calf"):
            joint_names = [
                name for name in JOINT_NAMES if name.endswith(f"_{part}_joint")
            ]
            actors = [self.policy.actor_for_joint(name) for name in joint_names]
            self.assertTrue(all(actor is actors[0] for actor in actors))

    def test_different_joint_types_use_different_actor_objects(self) -> None:
        haa_actor = self.policy.actor_for_joint("FL_hip_joint")
        hfe_actor = self.policy.actor_for_joint("FL_thigh_joint")
        kfe_actor = self.policy.actor_for_joint("FL_calf_joint")

        self.assertIsNot(haa_actor, hfe_actor)
        self.assertIsNot(haa_actor, kfe_actor)
        self.assertIsNot(hfe_actor, kfe_actor)
        self.assertEqual(len(self.policy.actor_heads), 3)

    def test_each_shared_actor_is_called_once_per_forward_pass(self) -> None:
        call_counts = {joint_type: 0 for joint_type in self.policy.actor_heads}
        hooks = []

        for joint_type, actor in self.policy.actor_heads.items():
            def count_call(_module, _inputs, _output, key=joint_type):
                call_counts[key] += 1

            hooks.append(actor.register_forward_hook(count_call))

        self.policy(create_fake_observations(batch_size=2))

        for hook in hooks:
            hook.remove()

        self.assertEqual(call_counts, {"HAA": 1, "HFE": 1, "KFE": 1})

    def test_rejects_wrong_observation_shape(self) -> None:
        wrong_joint_count = torch.randn(2, 11, len(OBSERVATION_FEATURES))
        wrong_feature_count = torch.randn(2, 12, 7)

        with self.assertRaisesRegex(ValueError, "expected 12 joints"):
            self.policy(wrong_joint_count)
        with self.assertRaisesRegex(ValueError, "expected observation dimension 8"):
            self.policy(wrong_feature_count)


if __name__ == "__main__":
    unittest.main(verbosity=2)
