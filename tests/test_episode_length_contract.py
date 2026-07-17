"""The realised training episode must equal the declared ``episode_seconds``.

``brax.envs.wrappers.training.EpisodeWrapper`` owns ``State.info["steps"]`` and
advances it by ``action_repeat`` on top of whatever value it finds there. If
``MJXVelocityTrackingEnv`` also incremented a counter under that name, the key
would advance by two per control step and the time limit would fire at half the
declared episode length (4 s of an ``--episode-seconds 8`` run). A source-level
check that needs no JAX catches this in any checkout; a behavioural check
composes the real wrapper and counts control steps.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from holo.rl.training_utils import BRAX_EPISODE_INFO_FIELDS

_ENV_SOURCE = (
    Path(__file__).resolve().parents[1] / "holo" / "sim" / "mjx_velocity_env.py"
)


def _info_dict_keys(source: str) -> set[str]:
    """Every string key the env writes into a ``State.info``-shaped dict literal.

    Collects the keys of dict literals that carry the env's recurrent state.
    ``"rng"`` is the marker: both the reset ``info`` literal and the ``step``
    literal that rebuilds it contain it, and nothing else in the module does.
    """
    keys: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Dict):
            continue
        literal_keys = {
            key.value
            for key in node.keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        }
        if "rng" in literal_keys:
            keys |= literal_keys
    return keys


def test_env_never_writes_a_brax_owned_episode_field() -> None:
    """The env must not author any key brax's EpisodeWrapper maintains.

    Any of these names would be double-counted or clobbered once the training
    wrappers are applied, and the damage is silent.
    """
    written = _info_dict_keys(_ENV_SOURCE.read_text())
    collisions = written & BRAX_EPISODE_INFO_FIELDS
    assert not collisions, (
        f"mjx_velocity_env writes brax-owned episode field(s) {sorted(collisions)} "
        "into State.info; EpisodeWrapper advances 'steps' on top of the env's "
        "own increment, halving the realised episode length"
    )


def test_env_keeps_its_own_control_step_counter() -> None:
    """The env still keeps a control-step counter under a non-brax name.

    The direct rollout path steps the env with no brax wrappers, so the env
    still needs a step counter of its own for the gait-transition schedule.
    """
    assert "control_steps" in _info_dict_keys(_ENV_SOURCE.read_text())


def test_realised_episode_length_equals_the_declared_length() -> None:
    """Compose the real wrapper and count control steps to the time limit."""
    jax = pytest.importorskip("jax")
    jp = pytest.importorskip("jax.numpy")
    pytest.importorskip("brax")
    from brax.envs.base import Env, State

    from holo.rl.training_utils import full_state_training_wrap

    episode_length = 12

    class _CounterEnv(Env):
        """Mirrors how MJXVelocityTrackingEnv maintains its recurrent counter."""

        def reset(self, rng):
            return State(
                pipeline_state=None,
                obs=jp.zeros(2),
                reward=jp.array(0.0),
                done=jp.array(0.0),
                metrics={"reward": jp.array(0.0)},
                info={
                    "rng": rng,
                    "control_steps": jp.array(0, dtype=jp.int32),
                },
            )

        def step(self, state, action):
            info = {**state.info, "control_steps": state.info["control_steps"] + 1}
            return state.replace(reward=jp.array(1.0), done=jp.array(0.0), info=info)

        @property
        def observation_size(self):
            return 2

        @property
        def action_size(self):
            return 1

        @property
        def backend(self):
            return "generalized"

    wrapped = full_state_training_wrap(
        _CounterEnv(), episode_length=episode_length, action_repeat=1
    )
    state = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(0), 2))
    step = jax.jit(wrapped.step)
    action = jp.zeros((2, 1))

    first_done_at = None
    for control_step in range(1, episode_length + 1):
        state = step(state, action)
        if first_done_at is None and float(state.info["episode_done"][0]) == 1.0:
            first_done_at = control_step

    assert first_done_at == episode_length, (
        f"time limit fired after {first_done_at} control steps, but "
        f"episode_length={episode_length} was declared"
    )
    assert float(state.info["truncation"][0]) == 1.0


def test_autoreset_redraws_episode_randomness_reproducibly() -> None:
    """Every completed vector element receives a fresh reset draw.

    A wrapper that restored the first reset forever would fix the command, start
    pose, latency, and noise scale of each vector slot for the whole PPO run.
    This small environment represents all four with one ``episode_draw`` and
    exposes the physical reset through ``pipeline_state``/``obs``.
    """
    jax = pytest.importorskip("jax")
    jp = pytest.importorskip("jax.numpy")
    pytest.importorskip("brax")
    from brax.envs.base import Env, State

    from holo.rl.training_utils import full_state_training_wrap

    class _EpisodeRandomEnv(Env):
        def reset(self, rng):
            draw_rng, next_rng = jax.random.split(rng)
            draw = jax.random.uniform(draw_rng, ())
            return State(
                pipeline_state=jp.asarray([draw]),
                obs=jp.asarray([draw]),
                reward=jp.array(0.0),
                done=jp.array(0.0),
                metrics={"reward": jp.array(0.0)},
                info={
                    "rng": next_rng,
                    "control_steps": jp.array(0, dtype=jp.int32),
                    "episode_draw": draw,
                },
            )

        def step(self, state, action):
            del action
            return state.replace(
                reward=jp.array(1.0),
                info={
                    **state.info,
                    "control_steps": state.info["control_steps"] + 1,
                },
            )

        @property
        def observation_size(self):
            return 1

        @property
        def action_size(self):
            return 1

        @property
        def backend(self):
            return "generalized"

    def sequence(seed):
        wrapped = full_state_training_wrap(
            _EpisodeRandomEnv(), episode_length=2, action_repeat=1
        )
        state = jax.jit(wrapped.reset)(jax.random.split(jax.random.PRNGKey(seed), 2))
        step = jax.jit(wrapped.step)
        action = jp.zeros((2, 1))
        initial = np.asarray(
            state.info["holo_first_base_info"]["episode_draw"]
        )
        state = step(state, action)
        state = step(state, action)
        assert np.all(np.asarray(state.info["episode_done"]) == 1.0)
        redrawn = np.asarray(
            state.info["holo_first_base_info"]["episode_draw"]
        )
        assert np.allclose(np.asarray(state.pipeline_state)[:, 0], redrawn)
        assert np.allclose(np.asarray(state.obs)[:, 0], redrawn)
        assert np.all(redrawn != initial)

        # The terminal transition still exposes the just-finished episode's
        # recurrent info.  The following call restores the fresh draw before
        # stepping, which is the value consumed by the next policy transition.
        state = step(state, action)
        assert np.allclose(np.asarray(state.info["episode_draw"]), redrawn)
        return initial, redrawn

    first = sequence(17)
    second = sequence(17)
    different = sequence(18)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert any(not np.array_equal(a, b) for a, b in zip(first, different))


def test_velocity_task_gait_diagnostics_are_finite() -> None:
    """A velocity run must never emit a NaN gait diagnostic.

    ``temporal_gait_components_jax`` returns ``inf`` for ``coordinate_error``
    when the executed contacts define no gait direction, which is the normal
    state of a randomly initialised policy. Masking that with an ``active = 0.0``
    factor for non-gait tasks gives ``0.0 * inf = NaN``, which
    ``validate_finite_training_outputs`` rejects, so non-gait tasks must report
    exactly zero instead.
    """
    jnp = pytest.importorskip("jax.numpy")

    inf_error = jnp.where(jnp.asarray(False), 0.0, jnp.inf)
    assert not jnp.isfinite(inf_error), "sanity: the source value really is inf"
    assert jnp.isnan(0.0 * inf_error), "sanity: 0 * inf is the NaN in question"

    from holo.sim.mjx_velocity_env import MJXVelocityConfig, MJXVelocityTrackingEnv

    env = MJXVelocityTrackingEnv(MJXVelocityConfig(episode_seconds=0.2))
    assert env.config.task == "velocity"

    import jax

    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    state = jax.jit(env.step)(state, jnp.zeros((env.action_size,)))
    for name in ("gait_coordinate_error", "gait_match_reward", "gait_cycling_score"):
        value = state.metrics[name]
        assert jnp.isfinite(value), f"{name} is {value} on a velocity task"
        assert float(value) == 0.0, f"{name} must be exactly 0 when gait is not scored"
