"""Steppable low bars support feet but never hide non-foot impacts."""

from __future__ import annotations

import numpy as np
import pytest

from holo.sim.mjx_velocity_env import course_collision_contact_mask


FOOT = 10
LEG = 11
TRUNK = 12
FLOOR = 1
LOW_BAR = 20
OBSTACLE = 30
BOUNDARY = 40


def _contacts():
    # Include both contact orderings: MuJoCo does not promise that the robot is
    # always geom1 or that the course is always geom2.
    return (
        np.asarray([FOOT, FOOT, LOW_BAR, TRUNK, FOOT, BOUNDARY, LEG]),
        np.asarray([FLOOR, LOW_BAR, LEG, LOW_BAR, OBSTACLE, FOOT, LOW_BAR]),
        np.asarray([-0.01, -0.01, -0.01, -0.01, -0.01, -0.01, +0.01]),
    )


def test_low_bar_feet_are_support_while_body_and_leg_hits_are_collisions() -> None:
    geom1, geom2, distance = _contacts()
    expected = np.asarray([False, False, True, True, True, True, False])
    actual = course_collision_contact_mask(
        geom1,
        geom2,
        distance,
        robot_geom_ids=np.asarray([FOOT, LEG, TRUNK]),
        foot_geom_ids=np.asarray([FOOT]),
        obstacle_geom_ids=np.asarray([OBSTACLE]),
        boundary_geom_ids=np.asarray([BOUNDARY]),
        low_bar_geom_ids=np.asarray([LOW_BAR]),
        array_module=np,
    )
    np.testing.assert_array_equal(actual, expected)


def test_reward_and_rollout_backends_share_the_low_bar_collision_predicate() -> None:
    jnp = pytest.importorskip("jax.numpy")
    geom1, geom2, distance = _contacts()
    kwargs = {
        "robot_geom_ids": np.asarray([FOOT, LEG, TRUNK]),
        "foot_geom_ids": np.asarray([FOOT]),
        "obstacle_geom_ids": np.asarray([OBSTACLE]),
        "boundary_geom_ids": np.asarray([BOUNDARY]),
        "low_bar_geom_ids": np.asarray([LOW_BAR]),
    }
    numpy_mask = course_collision_contact_mask(
        geom1, geom2, distance, array_module=np, **kwargs
    )
    jax_mask = np.asarray(
        course_collision_contact_mask(
            jnp.asarray(geom1),
            jnp.asarray(geom2),
            jnp.asarray(distance),
            **kwargs,
        )
    )
    np.testing.assert_array_equal(jax_mask, numpy_mask)


def test_floor_and_low_bar_contacts_both_contribute_foot_support_force() -> None:
    jnp = pytest.importorskip("jax.numpy")
    from holo.sim.mjx_velocity_env import foot_support_force_from_contacts

    geom1, geom2, distance = _contacts()
    forces = np.asarray(
        foot_support_force_from_contacts(
            jnp.asarray(geom1),
            jnp.asarray(geom2),
            jnp.asarray(distance),
            foot_geom_ids=jnp.asarray([FOOT, 13]),
            support_geom_ids=jnp.asarray([FLOOR, LOW_BAR]),
        )
    )
    # FOOT penetrates floor and low bar by 1 cm each at the declared 10 kN/m.
    np.testing.assert_allclose(forces, [200.0, 0.0], atol=1e-5)
    # The leg/trunk low-bar contacts above must not leak into foot support.
    assert forces.sum() == pytest.approx(200.0)


def test_support_reward_and_rollout_metrics_are_wired_to_shared_semantics() -> None:
    """Mutation guard against fixing a helper but leaving a consumer stale."""
    import inspect
    from pathlib import Path

    from holo.sim.mjx_velocity_env import MJXVelocityTrackingEnv

    support_source = inspect.getsource(
        MJXVelocityTrackingEnv._foot_normal_force_estimate
    )
    reward_source = inspect.getsource(MJXVelocityTrackingEnv._diagnostics)
    rollout_source = Path("scripts/train.py").read_text()
    assert "foot_support_force_from_contacts(" in support_source
    assert "self._challenge_low_bar_geom_ids" in support_source
    assert "course_collision_contact_mask(" in reward_source
    assert "course_collision_contact_mask(" in rollout_source
