import unittest

import numpy as np

from holo.paths import GO1_MODEL_PATH
from holo.sim.terrain import terrain_clearance

try:
    import mujoco
except ModuleNotFoundError:  # pragma: no cover
    mujoco = None

SIM_MISSING = mujoco is None or not GO1_MODEL_PATH.exists()


@unittest.skipIf(SIM_MISSING, "MuJoCo Go1 model asset is not available")
class VelocityEnvTests(unittest.TestCase):
    def _env(self, **kwargs):
        from holo.tasks.velocity import VelocityTrackingEnv

        return VelocityTrackingEnv(seed=0, **kwargs)

    def _reward_for_body_velocity(self, command, linear_velocity, yaw_rate):
        """Evaluate the CPU reward terms at a controlled body velocity."""
        env = self._env(use_gait_prior=False, randomize_initial_state=False)
        env.reset(command=np.asarray(command, dtype=np.float64))
        env.body_velocity = lambda: (
            np.asarray(linear_velocity, dtype=np.float64),
            np.asarray([0.0, 0.0, yaw_rate], dtype=np.float64),
        )
        env.gravity_in_trunk_frame = lambda: np.asarray([0.0, 0.0, -1.0])
        env.joint_torques = lambda: np.zeros(12)
        env.trunk_clearance = lambda: env.home_trunk_height
        components = env._diagnostics(
            np.zeros(12), landed_air_time=np.full(4, env.reward_config.target_air_time)
        )
        return (
            env.reward_from_components(components, env.reward_config),
            components,
        )

    def test_observation_shape_and_reset(self) -> None:
        env = self._env()
        observation, info = env.reset(command=np.array([0.5, 0.0, 0.0]))
        self.assertEqual(observation.shape, (12, 14))
        self.assertTrue(np.all(np.isfinite(observation)))
        self.assertIn("forward_velocity", info)

    def test_zero_residual_with_gait_prior_is_stable(self) -> None:
        env = self._env()
        env.reset(command=np.array([0.5, 0.0, 0.0]))
        fell = False
        for _ in range(200):
            _, _, terminated, truncated, info = env.step(np.zeros(12))
            if terminated:
                fell = True
                break
            if truncated:
                break
        self.assertFalse(fell)
        self.assertGreater(info["trunk_height"], 0.2)

    def test_actions_are_clipped_and_finite(self) -> None:
        env = self._env()
        env.reset(command=np.array([0.5, 0.0, 0.0]))
        observation, reward, *_ = env.step(np.full(12, 5.0))  # out of range
        self.assertTrue(np.all(np.isfinite(observation)))
        self.assertTrue(np.isfinite(reward))

    def test_full_command_tracking_is_materially_better_than_forward_only(self) -> None:
        command = (0.5, 0.25, 0.4)
        perfect, _ = self._reward_for_body_velocity(command, (0.5, 0.25, 0.0), 0.4)
        forward_only, _ = self._reward_for_body_velocity(command, (0.5, 0.0, 0.0), 0.0)
        standing, _ = self._reward_for_body_velocity(command, (0.0, 0.0, 0.0), 0.0)
        self.assertGreater(perfect, forward_only)
        # Ignoring the lateral and yaw commands must forfeit reward on the same
        # order as the forward-motion incentive.
        self.assertGreaterEqual(perfect - forward_only, 0.5 * (forward_only - standing))

    def test_turn_in_place_rewards_turning_over_standing(self) -> None:
        command = (0.0, 0.0, 0.6)
        turning, _ = self._reward_for_body_velocity(command, (0.0, 0.0, 0.0), 0.6)
        standing, _ = self._reward_for_body_velocity(command, (0.0, 0.0, 0.0), 0.0)
        self.assertGreater(turning, standing + 1.0)

    def test_lateral_command_enables_planar_progress_and_air_time(self) -> None:
        command = (0.0, 0.25, 0.0)
        tracking, components = self._reward_for_body_velocity(command, (0.0, 0.25, 0.0), 0.0)
        drifting, _ = self._reward_for_body_velocity(command, (0.25, 0.0, 0.0), 0.0)
        self.assertGreater(components["forward_progress_reward"], 0.99)
        self.assertGreater(components["air_time_reward"], 0.0)
        self.assertGreater(tracking, drifting)

    def test_foot_contacts_length_four(self) -> None:
        env = self._env()
        env.reset()
        contacts = env.foot_contacts()
        self.assertEqual(contacts.shape, (4,))
        self.assertEqual(contacts.dtype, bool)

    def test_disabled_joint_is_limp_not_locked(self) -> None:
        env = self._env(disabled_joint_index=2, use_gait_prior=False)
        env.reset(command=np.array([0.4, 0.0, 0.0]))
        actions = np.zeros(12)
        actions[2] = 1.0
        env.step(actions)
        disabled_actuator = env.actuator_ids[2]
        np.testing.assert_allclose(
            env.model.actuator_forcerange[disabled_actuator], 0.0
        )
        self.assertAlmostEqual(float(env.data.actuator_force[disabled_actuator]), 0.0)
        # The command is retained (and therefore remains observable); only its
        # force authority is removed.  A home-position lock would fail this.
        self.assertNotAlmostEqual(
            float(env.data.ctrl[disabled_actuator]),
            float(env.home_controls[disabled_actuator]),
        )
        healthy_actuators = np.delete(env.actuator_ids, 2)
        self.assertTrue(
            np.all(np.any(env.model.actuator_forcerange[healthy_actuators] != 0.0, axis=1))
        )

    def test_no_termination_flag_keeps_running_after_fall(self) -> None:
        env = self._env(terminate_on_fall=False, use_gait_prior=False)
        env.reset(command=np.array([0.5, 0.0, 0.0]))
        # drive it hard; even if it falls it should not terminate early.
        terminated_any = False
        for _ in range(60):
            _, _, terminated, truncated, _ = env.step(np.random.uniform(-1, 1, 12))
            if terminated:
                terminated_any = True
                break
            if truncated:
                break
        self.assertFalse(terminated_any)

    def test_observation_noise_perturbs_observation(self) -> None:
        clean = self._env(observation_noise_std=0.0)
        noisy = self._env(observation_noise_std=0.2)
        obs_clean, _ = clean.reset(seed=1, command=np.array([0.4, 0.0, 0.0]))
        obs_noisy, _ = noisy.reset(seed=1, command=np.array([0.4, 0.0, 0.0]))
        self.assertFalse(np.allclose(obs_clean, obs_noisy))

    def test_payload_changes_trunk_mass_and_inertia(self) -> None:
        clean = self._env(added_payload_kg=0.0)
        loaded = self._env(added_payload_kg=4.0)
        trunk = clean.trunk_id
        self.assertAlmostEqual(
            loaded.model.body_mass[trunk] - clean.model.body_mass[trunk],
            4.0,
            places=6,
        )
        self.assertTrue(
            np.all(loaded.model.body_inertia[trunk] > clean.model.body_inertia[trunk])
        )

    def test_slope_rotates_floor_without_changing_gravity(self) -> None:
        flat = self._env(slope_degrees=0.0)
        uphill = self._env(slope_degrees=10.0)
        self.assertTrue(np.allclose(flat.model.opt.gravity, uphill.model.opt.gravity))
        self.assertFalse(
            np.allclose(
                flat.model.geom_quat[flat.floor_geom_id],
                uphill.model.geom_quat[uphill.floor_geom_id],
            )
        )
        rotation = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(
            rotation,
            uphill.model.geom_quat[uphill.floor_geom_id],
        )
        normal = rotation.reshape(3, 3) @ np.asarray([0.0, 0.0, 1.0])
        # A positive slope rises along the commanded +x travel direction, so
        # its upward normal points partly toward -x.
        self.assertLess(normal[0], 0.0)
        self.assertGreater(normal[2], 0.0)

    def test_sloped_reset_is_surface_aligned_with_terrain_relative_clearance(self) -> None:
        env = self._env(slope_degrees=-8.0, randomize_initial_state=False)
        _, info = env.reset(command=np.array([0.4, 0.0, 0.0]))
        self.assertAlmostEqual(
            terrain_clearance(env.data.xpos[env.trunk_id], -8.0),
            env.home_trunk_height,
            delta=0.03,
        )
        self.assertAlmostEqual(info["trunk_clearance"], env.home_trunk_height, delta=0.03)
        rotation = env.data.xmat[env.trunk_id].reshape(3, 3)
        body_z = rotation @ np.asarray([0.0, 0.0, 1.0])
        self.assertGreater(float(body_z @ env.terrain_normal), 0.98)

    def test_invalid_generalization_parameters_fail_fast(self) -> None:
        with self.assertRaises(ValueError):
            self._env(added_payload_kg=-1.0)
        with self.assertRaises(ValueError):
            self._env(slope_degrees=31.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
