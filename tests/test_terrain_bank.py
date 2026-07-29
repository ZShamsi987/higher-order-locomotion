"""C5 per-episode mixed-terrain bank.

The bank lets one jitted MJX step run a different terrain realization on every
episode. The swapped surface must be identical to the directly compiled terrain
(otherwise the mixed arm and the single-terrain arms measure different physics),
the bank must fail closed on any structural mismatch it cannot express, and every
C5 arm must share the same representation.
"""
from __future__ import annotations

import numpy as np
import pytest

from holo.sim.terrain import (
    MIXED_TERRAIN_MEMBER_PROFILES,
    TERRAIN_BANK_ELEVATION_SCALE_M,
    TERRAIN_BANK_SWAPPED_FIELDS,
    TERRAIN_PROFILES,
    applied_terrain,
    compile_terrain_bank,
    compile_terrain_model,
    procedural_heightfield,
)

jax = pytest.importorskip("jax")
mjx = pytest.importorskip("mujoco.mjx")
jnp = jax.numpy


def _model_path() -> str:
    from holo.sim.robot_model import get_simulation_robot

    return str(get_simulation_robot("go2").model_path)


# --------------------------------------------------------------------------
# Representation
# --------------------------------------------------------------------------


def test_shared_elevation_scale_is_a_power_of_two_and_covers_every_profile():
    """A non-power-of-two scale loses a ULP per sample and contact amplifies it."""
    mantissa, _ = np.frexp(TERRAIN_BANK_ELEVATION_SCALE_M)
    assert mantissa == 0.5, "shared elevation scale must be a power of two"
    assert TERRAIN_BANK_ELEVATION_SCALE_M >= max(
        profile.maximum_relief_m for profile in TERRAIN_PROFILES.values()
    )


def test_shared_scale_round_trip_is_bit_exact_for_every_profile_and_seed():
    """bank_normalized * E must reproduce the profile's absolute surface exactly."""
    scale = np.float32(TERRAIN_BANK_ELEVATION_SCALE_M)
    for name, profile in TERRAIN_PROFILES.items():
        for seed in range(3):
            normalized = procedural_heightfield(name, seed=seed).astype(np.float32)
            absolute = normalized * np.float32(profile.maximum_relief_m)
            terrain = applied_terrain(name, seed=seed, uniform_heightfield=True)
            recovered = terrain.normalized_heights.astype(np.float32) * scale
            assert np.array_equal(recovered, absolute), (
                f"{name}/seed{seed} lost precision through the shared scale"
            )


def test_non_power_of_two_elevation_scale_is_rejected():
    with pytest.raises(ValueError, match="power of two"):
        applied_terrain(
            "hills", seed=0, uniform_heightfield=True, elevation_scale_m=0.18
        )


def test_elevation_scale_must_cover_the_profile_relief():
    with pytest.raises(ValueError, match="cannot represent"):
        applied_terrain(
            "hills", seed=0, uniform_heightfield=True, elevation_scale_m=0.125
        )


def test_uniform_representation_does_not_change_legacy_terrain_digests():
    """Saved layouts and manifests embed these digests, so they must not change."""
    for name in TERRAIN_PROFILES:
        legacy = applied_terrain(name, seed=0)
        assert legacy.elevation_scale_m is None
        assert legacy.uniform_heightfield is False
        uniform = applied_terrain(name, seed=0, uniform_heightfield=True)
        assert uniform.digest != legacy.digest, (
            "the uniform representation is a different treatment and must be "
            "distinguishable in provenance"
        )


def test_uniform_representation_makes_every_profile_structurally_identical():
    """This is what makes a single jitted step able to host all five profiles."""
    from holo.course.layouts import challenge_training_layout

    path = _model_path()
    signatures = set()
    for name in MIXED_TERRAIN_MEMBER_PROFILES:
        model, _ = compile_terrain_model(
            path,
            profile_name=name,
            seed=0,
            challenge_layout=challenge_training_layout(0, name),
            uniform_heightfield=True,
        )
        signatures.add(
            (
                model.ngeom,
                tuple(model.geom_type.tolist()),
                model.nhfield,
                model.hfield_data.shape,
                tuple(model.geom_sameframe.tolist()),
            )
        )
    assert len(signatures) == 1, "uniform bank members diverge structurally"


def test_flat_plane_and_zero_relief_heightfield_are_not_interchangeable():
    """Justifies forcing the uniform representation on *every* C5 arm.

    If these were identical, single-terrain flat could keep its plane floor.
    They are not, so a mixed arm containing flat would otherwise be compared
    against a differently-floored flat specialist.
    """
    path = _model_path()
    plane, _ = compile_terrain_model(path, profile_name="flat", seed=0)
    hfield, _ = compile_terrain_model(
        path, profile_name="flat", seed=0, uniform_heightfield=True
    )
    assert int(plane.geom_type[plane.geom_bodyid == 0][0]) != int(
        hfield.geom_type[hfield.geom_bodyid == 0][0]
    )


# --------------------------------------------------------------------------
# Bank construction
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bank():
    return compile_terrain_bank(
        _model_path(), members=[(n, 0) for n in MIXED_TERRAIN_MEMBER_PROFILES]
    )


def test_bank_is_content_addressed_and_reproducible(bank):
    again = compile_terrain_bank(
        _model_path(), members=[(n, 0) for n in MIXED_TERRAIN_MEMBER_PROFILES]
    )
    assert again.digest == bank.digest
    assert again.profile_names == bank.profile_names
    reordered = compile_terrain_bank(
        _model_path(),
        members=[(n, 0) for n in reversed(MIXED_TERRAIN_MEMBER_PROFILES)],
    )
    assert reordered.digest != bank.digest, "member order must be part of identity"


def test_bank_binds_every_member_terrain_hash(bank):
    payload = bank.payload()
    assert payload["member_count"] == len(MIXED_TERRAIN_MEMBER_PROFILES)
    digests = {member["terrain_sha256"] for member in payload["members"]}
    assert len(digests) == len(MIXED_TERRAIN_MEMBER_PROFILES)
    for member in payload["members"]:
        assert member["profile"] in MIXED_TERRAIN_MEMBER_PROFILES
        assert member["heightfield_sha256"]


def test_bank_rejects_duplicate_and_unknown_members():
    with pytest.raises(ValueError, match="unique"):
        compile_terrain_bank(_model_path(), members=[("hills", 0), ("hills", 0)])
    with pytest.raises(ValueError, match="unknown terrain profiles"):
        compile_terrain_bank(_model_path(), members=[("lava", 0)])
    with pytest.raises(ValueError, match="at least one member"):
        compile_terrain_bank(_model_path(), members=[])


def test_bank_swaps_only_declared_traceable_fields(bank):
    assert set(bank.swapped) <= set(TERRAIN_BANK_SWAPPED_FIELDS)
    for field, stacked in bank.swapped.items():
        assert stacked.shape[0] == len(bank), field


def test_bank_fails_closed_when_a_member_loses_the_uniform_representation(
    monkeypatch,
):
    """One member compiled with a plane floor instead of the uniform heightfield.

    A plane-floored ``flat`` differs from its heightfield siblings in *static*
    MJX arrays, which no runtime swap can express.  Without this guard the bank
    would silently run the donor's terrain for that member, which looks plausible
    and is wrong. Mutation: drop ``uniform_heightfield`` for ``flat``.
    """
    from holo.sim import terrain as terrain_module

    real = terrain_module.compile_terrain_model

    def sabotaged(model_path, *, profile_name, **kwargs):
        if profile_name == "flat":
            kwargs["uniform_heightfield"] = False
            kwargs.pop("elevation_scale_m", None)
        return real(model_path, profile_name=profile_name, **kwargs)

    monkeypatch.setattr(terrain_module, "compile_terrain_model", sabotaged)
    with pytest.raises(ValueError, match="differs from the donor in static MJX field"):
        compile_terrain_bank(_model_path(), members=[("hills", 0), ("flat", 0)])


def test_bank_fails_closed_on_a_mutated_static_field(monkeypatch):
    """Directly mutate a static array a swap cannot carry."""
    from holo.sim import terrain as terrain_module

    real = terrain_module.compile_terrain_model
    calls = {"n": 0}

    def sabotaged(model_path, **kwargs):
        model, applied = real(model_path, **kwargs)
        calls["n"] += 1
        if calls["n"] == 2:
            model.geom_condim[0] = 1 if model.geom_condim[0] != 1 else 4
        return model, applied

    monkeypatch.setattr(terrain_module, "compile_terrain_model", sabotaged)
    with pytest.raises(ValueError, match="differs from the donor in static MJX field"):
        compile_terrain_bank(_model_path(), members=[("hills", 0), ("sand", 0)])


# --------------------------------------------------------------------------
# Physics fidelity: the scientific claim
# --------------------------------------------------------------------------


def _settle_z(model_or_swapped, steps: int = 30):
    @jax.jit
    def run(mx):
        data = mjx.make_data(mx)
        data = jax.lax.fori_loop(0, steps, lambda _, d: mjx.step(mx, d), data)
        return data.qpos[2]

    return float(run(model_or_swapped))


def test_swapped_terrain_reproduces_the_directly_compiled_terrain_exactly(bank):
    """A bank episode must reproduce the single-terrain physics exactly.

    Compared under identical compilation so the only difference is the swap.
    """
    donor_mx = mjx.put_model(bank.donor_model)
    for index, entry in enumerate(bank.entries):
        direct, _ = compile_terrain_model(
            _model_path(),
            profile_name=entry.profile_name,
            seed=entry.seed,
            uniform_heightfield=True,
        )
        swapped = donor_mx.tree_replace(
            {f: jnp.asarray(v[index]) for f, v in bank.swapped.items()}
        )
        assert _settle_z(swapped) == _settle_z(mjx.put_model(direct)), (
            f"bank entry {entry.profile_name} diverged from its compiled terrain"
        )


def test_different_bank_entries_actually_change_the_physics(bank):
    """Guards the failure mode where the swap is silently ignored."""
    donor_mx = mjx.put_model(bank.donor_model)
    heights = []
    for index in range(len(bank)):
        swapped = donor_mx.tree_replace(
            {f: jnp.asarray(v[index]) for f, v in bank.swapped.items()}
        )
        heights.append(round(_settle_z(swapped), 6))
    assert len(set(heights)) > 1, (
        "every bank entry settled identically; the terrain swap is not reaching "
        "the collision geometry"
    )


def test_one_jitted_function_serves_the_whole_bank_without_retracing(bank):
    """Per-episode resampling is only affordable if the bank shares a trace."""
    donor_mx = mjx.put_model(bank.donor_model)
    stacked = {f: jnp.asarray(v) for f, v in bank.swapped.items()}
    traces = {"count": 0}

    @jax.jit
    def run(index):
        traces["count"] += 1
        mx = donor_mx.tree_replace({f: v[index] for f, v in stacked.items()})
        data = mjx.make_data(mx)
        data = jax.lax.fori_loop(0, 5, lambda _, d: mjx.step(mx, d), data)
        return data.qpos[2]

    for index in range(len(bank)):
        run(index)
    assert traces["count"] == 1, "terrain index must not be a compile-time constant"


# --------------------------------------------------------------------------
# Environment integration: per-episode resampling
# --------------------------------------------------------------------------


def _mixed_config(**overrides):
    from holo.sim.mjx_velocity_env import MJXVelocityConfig

    return MJXVelocityConfig(
        robot="go2",
        terrain_profile="mixed",
        terrain_bank_members=tuple((n, 0) for n in MIXED_TERRAIN_MEMBER_PROFILES),
        **overrides,
    )


@pytest.fixture(scope="module")
def mixed_env():
    from holo.sim.mjx_velocity_env import MJXVelocityTrackingEnv

    return MJXVelocityTrackingEnv(_mixed_config())


def test_single_terrain_runs_do_not_resample_and_keep_the_compiled_system():
    """Single-terrain runs must be unaffected by the mixed-terrain code path."""
    from holo.sim.mjx_velocity_env import MJXVelocityConfig, MJXVelocityTrackingEnv

    env = MJXVelocityTrackingEnv(MJXVelocityConfig(robot="go2"))
    assert env.terrain_bank is None
    for seed in range(5):
        index = env._sample_terrain_index(jax.random.PRNGKey(seed))
        assert int(index) == 0
    assert env._terrain_sys(jnp.asarray(0)) is env.sys


def test_mixed_reset_draws_every_bank_member(mixed_env):
    reset = jax.jit(mixed_env.reset)
    drawn = [
        int(reset(jax.random.PRNGKey(seed)).info["terrain_index"]) for seed in range(40)
    ]
    assert set(drawn) == set(range(len(mixed_env.terrain_bank))), (
        f"some terrain was never sampled: {sorted(set(drawn))}"
    )


def test_mixed_terrain_sampling_is_reproducible_for_a_given_key(mixed_env):
    reset = jax.jit(mixed_env.reset)
    first = int(reset(jax.random.PRNGKey(3)).info["terrain_index"])
    second = int(reset(jax.random.PRNGKey(3)).info["terrain_index"])
    assert first == second


def test_mixed_terrain_index_is_constant_within_an_episode(mixed_env):
    """Terrain may only change at a reset boundary, never mid-episode."""
    reset, step = jax.jit(mixed_env.reset), jax.jit(mixed_env.step)
    state = reset(jax.random.PRNGKey(0))
    start = int(state.info["terrain_index"])
    for _ in range(12):
        state = step(state, jnp.zeros(mixed_env.action_size))
        assert int(state.info["terrain_index"]) == start


def test_each_bank_member_produces_distinct_physics_in_the_env(mixed_env):
    """If the swap were ignored, every member would settle identically."""
    reset, step = jax.jit(mixed_env.reset), jax.jit(mixed_env.step)
    heights = {}
    for seed in range(40):
        state = reset(jax.random.PRNGKey(seed))
        index = int(state.info["terrain_index"])
        if index in heights:
            continue
        for _ in range(10):
            state = step(state, jnp.zeros(mixed_env.action_size))
        heights[index] = round(float(state.pipeline_state.qpos[2]), 6)
    assert len(set(heights.values())) == len(heights), (
        f"bank members share physics; swap is not reaching collision: {heights}"
    )


def test_mixed_terrain_exposure_is_balanced_across_members(mixed_env):
    """No member may be systematically starved of training exposure."""
    reset = jax.jit(mixed_env.reset)
    drawn = [
        int(reset(jax.random.PRNGKey(seed)).info["terrain_index"]) for seed in range(400)
    ]
    counts = np.bincount(drawn, minlength=len(mixed_env.terrain_bank))
    expected = len(drawn) / len(mixed_env.terrain_bank)
    assert counts.min() > 0.6 * expected, f"unbalanced terrain exposure: {counts}"
    assert counts.max() < 1.4 * expected, f"unbalanced terrain exposure: {counts}"


def test_analytic_terrain_height_uses_the_shared_elevation_scale():
    """Normalized heights are relative to the shared scale, not the relief.

    Multiplying by ``maximum_relief_m`` under the uniform representation would
    under-report every C5 terrain height (hills by 28 %, 0.18 vs 0.25), which
    corrupts fall detection, clearance rewards, and the sighted ray fan on every
    C5 arm, single-terrain and mixed.
    """
    from holo.sim.mjx_velocity_env import MJXVelocityTrackingEnv

    env = MJXVelocityTrackingEnv(_mixed_config())
    scale = float(env._terrain_elevation_scale)
    for index, entry in enumerate(env.terrain_bank.entries):
        surface = np.asarray(env._terrain_bank_height_data[index]) * scale
        assert surface.max() == pytest.approx(
            entry.terrain.profile.maximum_relief_m, abs=1e-6
        ), f"{entry.profile_name} surface does not span its declared relief"


def test_analytic_terrain_query_follows_the_swapped_member():
    """The height query must describe the terrain the physics is running."""
    from holo.sim.mjx_velocity_env import MJXVelocityTrackingEnv

    env = MJXVelocityTrackingEnv(_mixed_config())
    point = jnp.array([1.0, 0.3, 0.0])
    heights = [
        float(-env._terrain_clearance(point, jnp.asarray(index)))
        for index in range(len(env.terrain_bank))
    ]
    assert len(set(np.round(heights, 6))) > 1, (
        f"analytic terrain height ignores the bank member: {heights}"
    )


def test_analytic_terrain_query_fails_closed_without_a_member():
    """Silently querying the donor terrain is the dangerous failure mode."""
    from holo.sim.mjx_velocity_env import MJXVelocityTrackingEnv

    env = MJXVelocityTrackingEnv(_mixed_config())
    with pytest.raises(ValueError, match="must pass terrain_index"):
        env._terrain_clearance(jnp.array([1.0, 0.3, 0.0]))


def test_mixed_configuration_fails_closed_on_incoherent_requests():
    from holo.sim.mjx_velocity_env import MJXVelocityConfig, MJXVelocityTrackingEnv

    with pytest.raises(ValueError, match="explicit terrain_bank_members"):
        MJXVelocityTrackingEnv(MJXVelocityConfig(robot="go2", terrain_profile="mixed"))
    with pytest.raises(ValueError, match="only meaningful for the mixed"):
        MJXVelocityTrackingEnv(
            MJXVelocityConfig(
                robot="go2", terrain_profile="hills", terrain_bank_members=(("hills", 0),)
            )
        )
    with pytest.raises(ValueError, match="requires the mixed terrain arm"):
        MJXVelocityTrackingEnv(
            MJXVelocityConfig(robot="go2", terrain_bank_use_training_layouts=True)
        )


def test_vmap_places_parallel_environments_on_different_terrain(bank):
    """Training runs thousands of envs at once; they must not share one terrain."""
    donor_mx = mjx.put_model(bank.donor_model)
    stacked = {f: jnp.asarray(v) for f, v in bank.swapped.items()}

    def run(index):
        mx = donor_mx.tree_replace({f: v[index] for f, v in stacked.items()})
        data = mjx.make_data(mx)
        data = jax.lax.fori_loop(0, 5, lambda _, d: mjx.step(mx, d), data)
        return data.qpos[2]

    heights = np.asarray(jax.jit(jax.vmap(run))(jnp.arange(len(bank))))
    assert np.unique(np.round(heights, 6)).size > 1
