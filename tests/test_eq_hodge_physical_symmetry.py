"""Physical regression tests for the signed symmetry-equivariant representation.

The mirrored MuJoCo keyframe states are built independently of the encoder
transform, so the test checks the canonical Go2 joint mapping as well as the
sign rule: a representation that is algebraically self-consistent but
physically wrong cannot pass.
"""

from __future__ import annotations

import unittest

import mujoco
import numpy as np
import torch

from holo.encoders.eq_hodge import (
    joint_permutation,
    transform_joint_actions,
    transform_joint_observations,
)
from holo.morphology.symmetry import DIAGONAL, FORE_AFT, LEFT_RIGHT
from holo.policies.joint_type_policy import JOINT_TYPES
from holo.sim.robot_model import get_simulation_robot


_FLIPPED_TYPES = {
    LEFT_RIGHT.name: frozenset({"HAA"}),
    FORE_AFT.name: frozenset({"HFE", "KFE"}),
    DIAGONAL.name: frozenset({"HAA", "HFE", "KFE"}),
}


class EqHodgePhysicalSymmetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = get_simulation_robot("go2")
        cls.spec = spec
        cls.model = mujoco.MjModel.from_xml_path(str(spec.model_path))
        keyframe_id = mujoco.mj_name2id(
            cls.model, mujoco.mjtObj.mjOBJ_KEY, spec.keyframe_name
        )
        if keyframe_id < 0:
            raise RuntimeError(f"Go2 model lacks {spec.keyframe_name!r} keyframe")
        cls.qpos_indices = np.asarray(
            [
                cls.model.jnt_qposadr[
                    mujoco.mj_name2id(cls.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                ]
                for joint_name in spec.model_joint_names
            ],
            dtype=np.int32,
        )
        cls.home_qpos = cls.model.key_qpos[keyframe_id].copy()

    def test_keyframe_joint_state_and_actions_match_physical_mirror(self) -> None:
        # These are normalized-coordinate deviations from the actual Go2 home
        # keyframe; distinct magnitudes make a wrong leg permutation observable.
        source_delta = np.linspace(-0.18, 0.21, 12, dtype=np.float32)
        source_qpos = self.home_qpos.copy()
        source_qpos[self.qpos_indices] += source_delta
        source_actions = np.linspace(-0.9, 0.8, 12, dtype=np.float32)
        observations = torch.zeros(1, 12, 21)
        observations[0, :, 0] = torch.from_numpy(
            source_qpos[self.qpos_indices] - self.home_qpos[self.qpos_indices]
        )
        observations[0, :, 1] = observations[0, :, 0] * 0.5
        observations[0, :, 2] = torch.from_numpy(source_actions)
        actions = torch.from_numpy(source_actions).unsqueeze(0)

        for operation in (LEFT_RIGHT, FORE_AFT, DIAGONAL):
            permutation = np.asarray(joint_permutation(operation), dtype=np.int32)
            coordinate_sign = np.asarray(
                [
                    -1.0 if joint_type in _FLIPPED_TYPES[operation.name] else 1.0
                    for joint_type in JOINT_TYPES
                ],
                dtype=np.float32,
            )
            mirrored_qpos = self.home_qpos.copy()
            mirrored_qpos[self.qpos_indices] += coordinate_sign * source_delta[permutation]
            expected_q = mirrored_qpos[self.qpos_indices] - self.home_qpos[self.qpos_indices]
            expected_qd = coordinate_sign * (source_delta * 0.5)[permutation]
            expected_action = coordinate_sign * source_actions[permutation]

            transformed = transform_joint_observations(observations, operation)
            transformed_actions = transform_joint_actions(actions, operation)
            np.testing.assert_allclose(transformed[0, :, 0].numpy(), expected_q)
            np.testing.assert_allclose(transformed[0, :, 1].numpy(), expected_qd)
            np.testing.assert_allclose(transformed[0, :, 2].numpy(), expected_action)
            np.testing.assert_allclose(transformed_actions[0].numpy(), expected_action)


if __name__ == "__main__":
    unittest.main(verbosity=2)
