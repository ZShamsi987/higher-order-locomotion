"""Reset stochastic streams must not reuse the first step's JAX key."""

import numpy as np
import pytest


def test_reset_observation_and_persistent_step_rng_are_distinct():
    jax = pytest.importorskip("jax")
    from holo.sim.mjx_velocity_env import split_reset_rng

    keys = [np.asarray(key) for key in split_reset_rng(jax.random.PRNGKey(7))]
    assert len({tuple(key.tolist()) for key in keys}) == len(keys)
    reset_observation_rng, step_rng = keys[3], keys[-1]
    assert not np.array_equal(reset_observation_rng, step_rng)
