"""Structural reset/step parity for the MJX environment state carry."""

from __future__ import annotations

import inspect
import re

import pytest

from holo.sim.mjx_velocity_env import ROLLOUT_METRIC_KEYS


def _returned_keys(function) -> set[str]:
    source = inspect.getsource(function)
    returned = source.split("return {", 1)[1].split("}", 1)[0]
    return set(re.findall(r'"([^"]+)"\s*:', returned))


def test_reset_metric_template_matches_every_step_metric_without_jax() -> None:
    """Keep the scan carry static even in local CPU-only development installs."""
    from holo.sim.mjx_velocity_env import MJXVelocityTrackingEnv

    step_keys = (
        _returned_keys(MJXVelocityTrackingEnv._diagnostics)
        | _returned_keys(MJXVelocityTrackingEnv._gait_components)
        | {
            "reward", "terminated_by_fall", "numerical_divergence",
            "primitive_id", "primitive_intensity",
        }
    )
    assert set(ROLLOUT_METRIC_KEYS) == step_keys


@pytest.mark.parametrize(
    "config",
    [
        {"task": "velocity"},
        {"task": "gait", "use_gait_prior": False, "use_phase_clock": False},
        {"task": "gait", "use_gait_prior": True, "use_phase_clock": True},
        # The deployment-controller configuration used by the deployment-scenario
        # evaluation. The controller supplies the gait structure itself, so the
        # environment rejects an added gait prior; inheriting the default
        # use_gait_prior=True would test a combination that is never run.
        {
            "task": "velocity",
            "use_gait_prior": False,
            "use_phase_clock": False,
            "deployment_controller_enabled": True,
        },
        {"task": "gait", "disabled_leg": "FL"},
    ],
)
def test_reset_state_is_a_scan_carry_for_every_run_family(config) -> None:
    jax = pytest.importorskip("jax")
    pytest.importorskip("mujoco")
    pytest.importorskip("brax")
    import jax.numpy as jnp

    from holo.sim.mjx_velocity_env import MJXVelocityConfig, MJXVelocityTrackingEnv

    env = MJXVelocityTrackingEnv(MJXVelocityConfig(**config))
    initial = env.reset(jax.random.PRNGKey(0))
    assert initial.info["gait_private_leg_phases"].shape == (4,)
    assert initial.info["gait_private_leg_phases"].dtype == jnp.float32

    def body(state, _):
        stepped = env.step(state, jnp.zeros((env.action_size,), dtype=jnp.float32))
        return stepped, stepped.reward

    final, rewards = jax.jit(lambda state: jax.lax.scan(body, state, None, length=2))(initial)
    assert bool(jnp.isfinite(rewards).all())
    assert final.info["gait_private_leg_phases"].shape == initial.info["gait_private_leg_phases"].shape


def test_gait_waypoint_command_update_preserves_gait_coordinates() -> None:
    jax = pytest.importorskip("jax")
    pytest.importorskip("mujoco")
    pytest.importorskip("brax")
    import jax.numpy as jnp

    from holo.sim.mjx_velocity_env import MJXVelocityConfig, MJXVelocityTrackingEnv

    env = MJXVelocityTrackingEnv(
        MJXVelocityConfig(task="gait", use_gait_prior=False, use_phase_clock=False)
    )
    gait_command = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float32)
    leg_phases = jnp.asarray([0.0, 0.5, 0.5, 0.0], dtype=jnp.float32)
    state = env.reset_with_gait_command(
        jax.random.PRNGKey(0),
        jnp.asarray([0.4, 0.0, 0.0], dtype=jnp.float32),
        gait_command,
        leg_phases,
    )

    updated = env.set_velocity_command(
        state, jnp.asarray([0.3, 0.0, 0.25], dtype=jnp.float32)
    )

    assert jnp.allclose(updated.info["command"], jnp.asarray([0.3, 0.0, 0.25]))
    assert jnp.allclose(updated.info["gait_command"], state.info["gait_command"])
    assert jnp.allclose(
        updated.info["gait_private_leg_phases"], state.info["gait_private_leg_phases"]
    )
