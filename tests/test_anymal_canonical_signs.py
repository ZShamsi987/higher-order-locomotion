"""FK regression for the Go2-to-ANYmal-C canonical joint mapping.

Joint-axis signs alone are insufficient to compare robot conventions: the body
frame that carries the joint axis also determines the resulting foot motion.
This test measures a canonical positive joint delta in the two MuJoCo models.
"""

from __future__ import annotations

import unittest

import mujoco
import numpy as np

from holo.sim.robot_model import SimulationRobotSpec, get_simulation_robot


DELTA_RAD = 0.25
HIP_AND_THIGH = (0, 1)
FRONT_KNEES = (2, 5)
HIND_KNEES = (8, 11)


class _ForwardKinematics:
    def __init__(self, robot: str) -> None:
        self.spec = get_simulation_robot(robot)
        self.model = mujoco.MjModel.from_xml_path(str(self.spec.model_path))
        self.data = mujoco.MjData(self.model)
        keyframe_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_KEY, self.spec.keyframe_name
        )
        if keyframe_id < 0:
            raise RuntimeError(f"{robot} lacks {self.spec.keyframe_name!r} keyframe")
        self.home_qpos = self.model.key_qpos[keyframe_id].copy()
        self.joint_qpos_indices = np.asarray(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(
                        self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name
                    )
                ]
                for joint_name in self.spec.model_joint_names
            ],
            dtype=np.int32,
        )
        self.trunk_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, self.spec.trunk_body_name
        )
        self.foot_geom_ids = self._foot_geom_ids(self.spec)

    def _foot_geom_ids(self, spec: SimulationRobotSpec) -> tuple[int, ...]:
        if spec.foot_geom_names is not None:
            return tuple(
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                for name in spec.foot_geom_names
            )
        assert spec.foot_body_names is not None
        foot_geoms: list[int] = []
        for body_name in spec.foot_body_names:
            body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, body_name
            )
            foot_geoms.append(
                next(
                    geom_id
                    for geom_id in range(self.model.ngeom)
                    if self.model.geom_bodyid[geom_id] == body_id
                    and self.model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_SPHERE
                )
            )
        return tuple(foot_geoms)

    def foot_position_in_trunk(self, leg_index: int) -> np.ndarray:
        self.data.qpos[:] = self.home_qpos
        mujoco.mj_forward(self.model, self.data)
        trunk_rotation = self.data.xmat[self.trunk_id].reshape(3, 3)
        return trunk_rotation.T @ (
            self.data.geom_xpos[self.foot_geom_ids[leg_index]]
            - self.data.xpos[self.trunk_id]
        )

    def canonical_joint_displacement(self, joint_index: int) -> np.ndarray:
        leg_index = joint_index // 3
        home_foot_position = self.foot_position_in_trunk(leg_index)
        self.data.qpos[:] = self.home_qpos
        self.data.qpos[self.joint_qpos_indices[joint_index]] += (
            self.spec.canonical_signs[joint_index] * DELTA_RAD
        )
        mujoco.mj_forward(self.model, self.data)
        trunk_rotation = self.data.xmat[self.trunk_id].reshape(3, 3)
        perturbed_foot_position = trunk_rotation.T @ (
            self.data.geom_xpos[self.foot_geom_ids[leg_index]]
            - self.data.xpos[self.trunk_id]
        )
        return perturbed_foot_position - home_foot_position


class AnymalCanonicalSignsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.go2 = _ForwardKinematics("go2")
        cls.anymal = _ForwardKinematics("anymal_c")

    def test_anymal_uses_the_fk_calibrated_identity_mapping(self) -> None:
        self.assertEqual(self.anymal.spec.canonical_signs, (1.0,) * 12)

    def _foot_motion_cosine(self, joint_index: int) -> tuple[float, np.ndarray, np.ndarray]:
        go2_delta = self.go2.canonical_joint_displacement(joint_index)
        anymal_delta = self.anymal.canonical_joint_displacement(joint_index)
        cosine = float(
            np.dot(go2_delta, anymal_delta)
            / (np.linalg.norm(go2_delta) * np.linalg.norm(anymal_delta))
        )
        return cosine, go2_delta, anymal_delta

    def test_sign_alignable_joint_foot_directions_agree(self) -> None:
        for leg_index in range(4):
            for joint_offset in HIP_AND_THIGH:
                joint_index = leg_index * 3 + joint_offset
                cosine, _, _ = self._foot_motion_cosine(joint_index)
                self.assertGreater(
                    cosine,
                    0.5,
                    msg=f"joint {joint_index} has reversed canonical foot motion: {cosine}",
                )
        for joint_index in FRONT_KNEES:
            cosine, _, _ = self._foot_motion_cosine(joint_index)
            self.assertGreater(
                cosine,
                0.5,
                msg=f"front KFE {joint_index} is not sign-aligned: {cosine}",
            )

    def test_hind_knees_are_not_scalar_sign_alignable(self) -> None:
        for joint_index in HIND_KNEES:
            cosine, go2_delta, anymal_delta = self._foot_motion_cosine(joint_index)
            self.assertGreater(
                cosine,
                0.0,
                msg=f"hind KFE {joint_index} unexpectedly reverses under identity: {cosine}",
            )
            self.assertLess(
                cosine,
                0.5,
                msg=(
                    f"hind KFE {joint_index} now appears sign-aligned ({cosine}); "
                    "require an explicit FK remap decision before changing scope"
                ),
            )
            self.assertLess(
                go2_delta[2] * anymal_delta[2],
                0.0,
                msg=f"hind KFE {joint_index} lost its documented vertical mismatch",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
