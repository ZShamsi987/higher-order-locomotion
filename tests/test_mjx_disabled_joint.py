"""Regression tests for limp single-joint robustness interventions."""

from __future__ import annotations

import numpy as np
import pytest


pytest.importorskip("brax")

import jax
import jax.numpy as jnp

from holo.sim.mjx_velocity_env import MJXVelocityConfig, MJXVelocityTrackingEnv
from holo.sim.robot_model import get_simulation_robot


def test_go2_loaded_force_ranges_match_the_declared_hardware_envelope():
    env = MJXVelocityTrackingEnv(MJXVelocityConfig(robot="go2"))
    actuator_ids = np.asarray(env._actuator_ids)
    loaded = np.asarray(env.sys.actuator_forcerange)[actuator_ids]
    expected = np.asarray(get_simulation_robot("go2").torque_limit_nm)
    np.testing.assert_allclose(loaded[:, 0], -expected)
    np.testing.assert_allclose(loaded[:, 1], expected)


def test_disabled_joint_and_disabled_leg_both_zero_actuator_force_ranges():
    single = MJXVelocityTrackingEnv(
        MJXVelocityConfig(robot="go2", disabled_joint_index=2)
    )
    leg = MJXVelocityTrackingEnv(
        MJXVelocityConfig(robot="go2", disabled_leg="FL")
    )
    single_force_ranges = np.asarray(single.sys.actuator_forcerange)
    leg_force_ranges = np.asarray(leg.sys.actuator_forcerange)
    single_actuator_id = int(np.asarray(single._actuator_ids)[2])
    leg_actuator_ids = np.asarray(leg._actuator_ids)[:3]

    np.testing.assert_allclose(single_force_ranges[single_actuator_id], 0.0)
    np.testing.assert_allclose(leg_force_ranges[leg_actuator_ids], 0.0)
    healthy_ids = np.asarray(single._actuator_ids)[[0, 1, 3]]
    assert np.all(np.any(single_force_ranges[healthy_ids] != 0.0, axis=1))

    state = single.reset(jax.random.PRNGKey(0))
    state = single.step(state, jnp.ones(12, dtype=jnp.float32))
    np.testing.assert_allclose(
        np.asarray(state.pipeline_state.actuator_force)[single_actuator_id], 0.0
    )
    # The policy command is retained in the normal observation history; force
    # removal must not silently turn this into an observation/action ablation.
    np.testing.assert_allclose(np.asarray(state.info["previous_action"])[2], 1.0)
    mask = np.asarray(single._diagnostic_actuator_mask)
    assert mask.sum() == 11
    assert not mask[2]
    assert float(state.metrics["disabled_actuators_quiet"]) == 1.0
