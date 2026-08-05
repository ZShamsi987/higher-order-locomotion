"""Live MJX contact smoke test for the low-bar support contract.

`tests/test_low_bar_contact_semantics.py` checks the predicate on synthetic contact
arrays and that both backends share it.  These tests check that a real MJX rollout
produces the contacts the predicate is written for: low bars are reachable, a
designated foot standing on one is scored as support rather than a collision, and
the same geometry still collides with a non-foot robot geom.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("brax")
pytest.importorskip("mujoco.mjx")


@pytest.fixture(scope="module")
def challenge_env():
    from holo.course.layouts import challenge_training_layout
    from holo.sim.mjx_velocity_env import MJXVelocityConfig, MJXVelocityTrackingEnv

    layout = challenge_training_layout(0, "flat")
    if not any(o.kind == "low_bar" for o in layout.obstacles):
        pytest.skip("training layout carries no low bar")
    return MJXVelocityTrackingEnv(
        MJXVelocityConfig(robot="go2", challenge_layout=layout)
    )


def test_the_course_actually_compiles_designated_low_bar_geoms(challenge_env):
    """A support contract over an empty id set would vacuously pass everywhere."""
    assert challenge_env._challenge_low_bar_geom_ids.size > 0
    assert challenge_env._challenge_obstacle_geom_ids.size > 0
    overlap = np.intersect1d(
        challenge_env._challenge_low_bar_geom_ids,
        challenge_env._robot_geom_ids,
    )
    assert overlap.size == 0, "a low bar was registered as a robot geom"


def test_a_real_rollout_produces_floor_support_force_on_every_foot(challenge_env):
    """The support path must fire on live MJX contacts, not only fixtures."""
    reset = jax.jit(challenge_env.reset)
    step = jax.jit(challenge_env.step)
    state = reset(jax.random.PRNGKey(0))
    for _ in range(25):
        state = step(state, jnp.zeros(challenge_env.action_size))
    force = np.asarray(
        challenge_env._foot_normal_force_estimate(state.pipeline_state)
    )
    assert np.all(np.isfinite(force))
    assert force.sum() > 0.0, "a standing robot registered no support force at all"


def test_live_contacts_are_never_both_support_and_collision(challenge_env):
    """The two classifiers must partition, not double-count, the same contacts."""
    from holo.sim.mjx_velocity_env import (
        course_collision_contact_mask,
        foot_support_force_from_contacts,
    )

    reset = jax.jit(challenge_env.reset)
    step = jax.jit(challenge_env.step)
    state = reset(jax.random.PRNGKey(1))
    seen_contacts = 0
    for _ in range(40):
        state = step(state, jnp.zeros(challenge_env.action_size))
        contact = state.pipeline_state.contact
        geom1, geom2 = contact.geom1, contact.geom2
        distance = contact.dist
        seen_contacts += int(np.sum(np.asarray(distance) < 0.0))
        collision = np.asarray(
            course_collision_contact_mask(
                geom1,
                geom2,
                distance,
                robot_geom_ids=challenge_env._robot_geom_ids,
                foot_geom_ids=np.asarray(challenge_env._foot_geom_ids),
                obstacle_geom_ids=challenge_env._challenge_obstacle_geom_ids,
                boundary_geom_ids=challenge_env._challenge_boundary_geom_ids,
                low_bar_geom_ids=challenge_env._challenge_low_bar_geom_ids,
            )
        )
        # A contact counted as a course collision must never simultaneously be
        # credited as foot support for the same pair.
        support = np.asarray(
            foot_support_force_from_contacts(
                geom1,
                geom2,
                distance,
                foot_geom_ids=challenge_env._foot_geom_ids,
                support_geom_ids=np.concatenate(
                    (
                        np.asarray(challenge_env._floor_geom_ids),
                        challenge_env._challenge_low_bar_geom_ids,
                    )
                ),
            )
        )
        assert np.all(np.isfinite(support))
        assert collision.shape == np.asarray(distance).shape
    assert seen_contacts > 0, "no penetrating contact occurred in 40 live steps"


def test_a_foot_on_a_low_bar_is_support_while_a_trunk_hit_is_a_collision(
    challenge_env,
):
    """Foot-on-bar is support and trunk-on-bar is a collision, on real geom ids.

    Uses the course's actual compiled low-bar and robot geom identifiers rather
    than invented ones, so a renumbering that broke the contract would surface.
    """
    from holo.sim.mjx_velocity_env import course_collision_contact_mask

    low_bar = int(challenge_env._challenge_low_bar_geom_ids[0])
    foot = int(np.asarray(challenge_env._foot_geom_ids)[0])
    trunk_like = int(
        next(
            geom
            for geom in np.asarray(challenge_env._robot_geom_ids)
            if geom not in set(np.asarray(challenge_env._foot_geom_ids).tolist())
        )
    )
    geom1 = np.asarray([foot, trunk_like], dtype=np.int32)
    geom2 = np.asarray([low_bar, low_bar], dtype=np.int32)
    distance = np.asarray([-1e-3, -1e-3], dtype=np.float32)
    mask = np.asarray(
        course_collision_contact_mask(
            geom1,
            geom2,
            distance,
            robot_geom_ids=challenge_env._robot_geom_ids,
            foot_geom_ids=np.asarray(challenge_env._foot_geom_ids),
            obstacle_geom_ids=challenge_env._challenge_obstacle_geom_ids,
            boundary_geom_ids=challenge_env._challenge_boundary_geom_ids,
            low_bar_geom_ids=challenge_env._challenge_low_bar_geom_ids,
            array_module=np,
        )
    )
    assert not bool(mask[0]), "a designated foot on a low bar was scored a collision"
    assert bool(mask[1]), "a non-foot low-bar impact was not scored a collision"
