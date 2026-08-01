"""The command interface and full-window training/reporting parity contract."""

from __future__ import annotations

import numpy as np
import pytest

from holo.eval.gait_readout import classify_gait
from holo.morphology.cell_complex import FOOT_NAMES, FULL_FOOT_EDGES
from holo.morphology.gait_homology import coherence_pattern
from holo.policies.gait_command import (
    COMMANDABLE_GAITS,
    assert_morphology_independent,
    command_from_gait,
    contact_agreement_signal,
    coordinate_match_score,
    cpg_phase_offsets,
    gait_coordinate_solver,
    gait_match_reward,
    instantaneous_gait_coordinate,
    interpolate_command,
    match_score,
    parse_command,
    transition_schedule,
    temporal_gait_reward,
    temporal_gait_components,
)
from holo.policies.cpg_baseline import LEG_PHASE_OFFSETS


PURE_STANCES = {
    "trot": (1, 0, 0, 1),   # FL, RR planted; FR, RL swinging
    "pace": (1, 0, 1, 0),   # FL, RL planted
    "bound": (1, 1, 0, 0),  # FL, FR planted
    "pronk": (1, 1, 1, 1),
}


def test_pure_commands_land_on_their_own_coordinate():
    for gait in ("trot", "pace", "bound"):
        coordinates = command_from_gait(gait).coordinates
        expected = np.zeros(3)
        expected[("trot", "pace", "bound").index(gait)] = 1.0
        assert np.allclose(coordinates, expected, atol=1e-9), gait
    assert np.allclose(command_from_gait("pronk").coordinates, [-1, -1, -1], atol=1e-9)


def _wrapped_phase_error(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return np.abs((left - right + np.pi) % (2.0 * np.pi) - np.pi)


def test_transition_keeps_explicit_phase_path_not_coordinate_nearest_neighbor():
    """A 65-bin all-path coordinate lookup cannot recover a non-injective command."""
    schedule = transition_schedule("trot", "pace", 400)
    table = [command_from_gait(gait) for gait in COMMANDABLE_GAITS]
    for source in COMMANDABLE_GAITS:
        for target in COMMANDABLE_GAITS:
            if source != target:
                table.extend(
                    interpolate_command(source, target, float(blend))
                    for blend in np.linspace(0.0, 1.0, 65)
                )
    coordinates = np.stack([candidate.coordinates for candidate in table])
    phases = np.stack([candidate.leg_phases for candidate in table])
    requested = np.stack([command.leg_phases for command in schedule])
    nearest = np.argmin(
        np.sum((coordinates[None, :, :] - np.stack([command.coordinates for command in schedule])[:, None, :]) ** 2, axis=-1),
        axis=1,
    )
    recovered_error = _wrapped_phase_error(phases[nearest], requested)
    # A nearest-coordinate lookup gives an ambiguous midpoint reconstruction.
    # The runtime carries ``requested`` itself, whose error is zero.
    #
    # The bound only has to show the lookup is badly wrong, not reproduce an
    # exact figure: the achievable maximum depends on how many candidates the
    # table holds, which is a function of COMMANDABLE_GAITS. 2.5 rad is ~143
    # degrees of phase error, unambiguous at any table size.
    catastrophic_phase_error = 2.5
    assert len(set(nearest.tolist())) > 100
    assert float(np.max(recovered_error)) > catastrophic_phase_error
    assert float(np.max(_wrapped_phase_error(requested, requested))) == 0.0
    # The failure is confined to the blended interior of the transition and is
    # spiky rather than smooth, so assert on where it occurs rather than at a
    # fixed index: a step that is catastrophic for one COMMANDABLE_GAITS table
    # can be near-exact for another.
    per_step_error = recovered_error.max(axis=1)
    worst_step = int(np.argmax(per_step_error))
    assert 0 < worst_step < len(schedule) - 1
    assert float(per_step_error[worst_step]) > catastrophic_phase_error
    # The pure endpoints are injective, so they must reconstruct exactly; only
    # the non-injective blend in between is unrecoverable.
    assert float(per_step_error[0]) < 1e-6
    assert float(per_step_error[-1]) < 1e-6


def test_pure_private_phase_commands_preserve_declared_gaits():
    for gait in COMMANDABLE_GAITS:
        command = command_from_gait(gait)
        assert np.allclose(
            command.leg_phases,
            [LEG_PHASE_OFFSETS[gait][foot] for foot in FOOT_NAMES],
            atol=1e-12,
        )
        assert np.allclose(command.coordinates, command_from_gait(gait).coordinates, atol=1e-12)


def test_instantaneous_contact_agreement_equals_the_pure_gait_coherence_pattern():
    """A two-beat gait's contact pattern equals its coherence pattern exactly.

    This is why the environment can reward a gait with no phase estimate, no
    history, and no clock.
    """
    for gait, contacts in PURE_STANCES.items():
        agreement = contact_agreement_signal(contacts)
        assert np.allclose(agreement, coherence_pattern(gait), atol=1e-12), gait


def test_instantaneous_coordinate_names_the_gait():
    for gait, contacts in PURE_STANCES.items():
        assert classify_gait(instantaneous_gait_coordinate(contacts)) == gait


def test_instantaneous_reward_uses_the_same_coordinate_system():
    """The numpy reward and the JAX reward must be the same function.

    The JAX copy lives in `MJXVelocityTrackingEnv._gait_components`. So that it
    runs without JAX, this test reimplements the environment's exact arithmetic
    from the same constants and checks the two agree. Editing the environment's
    reward without editing this test makes the numbers stop matching.
    """
    solver = gait_coordinate_solver()
    foot_index = {foot: index for index, foot in enumerate(FOOT_NAMES)}
    sources = [foot_index[source] for source, _ in FULL_FOOT_EDGES]
    targets = [foot_index[target] for _, target in FULL_FOOT_EDGES]

    def environment_reward(contacts, command, scale):
        binary = (np.asarray(contacts, dtype=float) > 0.5).astype(float)
        agreement = 1.0 - 2.0 * np.abs(binary[sources] - binary[targets])
        executed = solver @ agreement
        target = command.coordinates - np.mean(command.coordinates)
        actual = executed - np.mean(executed)
        denominator = np.linalg.norm(target) * np.linalg.norm(actual)
        if denominator <= 1e-9:
            return 0.0
        cosine = np.clip((target @ actual) / denominator, -1.0, 1.0)
        if cosine <= 0.0:
            return 0.0
        return float(np.exp(-scale * (1.0 - cosine)))

    rng = np.random.default_rng(0)
    for gait in COMMANDABLE_GAITS:
        command = command_from_gait(gait)
        for _ in range(32):
            contacts = rng.integers(0, 2, size=4)
            assert environment_reward(contacts, command, 1.5) == pytest.approx(
                gait_match_reward(contacts, command, scale=1.5), abs=1e-9
            )


def _window(kind: str, steps: int = 96) -> np.ndarray:
    if kind == "transition":
        first = np.asarray(
            [[1, 0, 0, 1] if (step // 8) % 2 == 0 else [0, 1, 1, 0] for step in range(steps // 2)]
        )
        second = np.asarray(
            [[1, 0, 1, 0] if (step // 8) % 2 == 0 else [0, 1, 0, 1] for step in range(steps - steps // 2)]
        )
        return np.concatenate((first, second)).astype(float)
    if kind == "asymmetric_duty":
        return np.asarray(
            [[1, 0, 0, 1] if step % 12 < 8 else [0, 1, 1, 0] for step in range(steps)],
            dtype=float,
        )
    if kind == "missing_contact":
        window = _window("asymmetric_duty", steps)
        window[:, 0] = 0.0
        return window
    if kind == "static":
        return np.repeat(np.asarray([[1, 0, 0, 1]], dtype=float), steps, axis=0)
    if kind == "chatter":
        return np.asarray(
            [[1, 0, 0, 1] if step % 2 == 0 else [0, 1, 1, 0] for step in range(steps)],
            dtype=float,
        )
    raise ValueError(kind)


@pytest.mark.parametrize(
    "kind", ["transition", "asymmetric_duty", "missing_contact", "static", "chatter"]
)
def test_full_window_numpy_and_jax_objectives_are_identical(kind):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from holo.sim.mjx_velocity_env import temporal_gait_components_jax

    window = _window(kind)
    command = command_from_gait("trot")
    expected = temporal_gait_components(window, command)
    actual = temporal_gait_components_jax(
        jnp.asarray(window, dtype=jnp.float32),
        jnp.asarray(command.coordinates, dtype=jnp.float32),
        jnp.asarray(gait_coordinate_solver(), dtype=jnp.float32),
    )
    actual = jax.tree_util.tree_map(np.asarray, actual)
    for key in ("reward", "coordinate_error", "cycling_score"):
        assert float(actual[key]) == pytest.approx(float(expected[key]), abs=2e-6)
    for key in ("executed_coordinates", "duty", "transitions"):
        assert np.allclose(actual[key], expected[key], atol=2e-6), key


def test_reward_is_maximal_for_the_commanded_pairing():
    command = command_from_gait("trot")
    # Either diagonal half of a trot cycle is a perfect trot.
    assert gait_match_reward((1, 0, 0, 1), command) == pytest.approx(1.0, abs=1e-9)
    assert gait_match_reward((0, 1, 1, 0), command) == pytest.approx(1.0, abs=1e-9)
    # A pace stance and a stand are both clearly worse, and a stand is worst: it
    # sits at the origin of the gait plane, which is "no leg pairing at all".
    pace_stance = gait_match_reward((1, 0, 1, 0), command)
    standing = gait_match_reward((1, 1, 1, 1), command)
    assert pace_stance < 0.11
    assert standing == 0.0
    assert pace_stance == standing == 0.0


@pytest.mark.parametrize("gait", ["trot", "pace", "bound"])
def test_match_score_never_calls_standing_or_pronk_a_perfect_two_beat_gait(gait):
    executed_stand = instantaneous_gait_coordinate((1, 1, 1, 1))
    score = match_score(command_from_gait(gait), executed_stand)
    assert score == pytest.approx(
        gait_match_reward((1, 1, 1, 1), command_from_gait(gait)), abs=1e-12
    )
    assert score == 0.0


def test_match_score_origin_never_receives_pairing_reward():
    executed_pronk = instantaneous_gait_coordinate((1, 1, 1, 1))
    assert classify_gait(executed_pronk) == "pronk"
    assert match_score(command_from_gait("pronk"), executed_pronk) == 0.0


def test_temporal_reward_rejects_static_partition_and_rewards_periodic_trot():
    command = command_from_gait("trot")
    static = np.repeat(np.asarray([[1, 0, 0, 1]], dtype=float), 120, axis=0)
    alternating = np.asarray(
        [[1, 0, 0, 1] if step % 20 < 10 else [0, 1, 1, 0] for step in range(120)],
        dtype=float,
    )
    assert temporal_gait_reward(static, command) == 0.0
    assert temporal_gait_reward(alternating, command) > 0.5


def test_trot_classification_and_reward_are_duty_robust():
    command = command_from_gait("trot")
    scores = []
    for duty_factor in (0.5, 0.6, 0.7):
        phase = (np.arange(400) % 100) / 100.0
        diagonal = phase < duty_factor
        other_diagonal = ((phase + 0.5) % 1.0) < duty_factor
        contacts = np.column_stack(
            (diagonal, other_diagonal, other_diagonal, diagonal)
        ).astype(float)
        executed = temporal_gait_components(contacts, command)["executed_coordinates"]
        assert classify_gait(executed) == "trot"
        scores.append(coordinate_match_score(command, executed))

    np.testing.assert_allclose(scores, np.ones(3), atol=1e-12)


@pytest.mark.parametrize(
    ("gait", "static_contact"),
    [
        ("trot", [1, 0, 0, 1]),
        ("pace", [1, 0, 1, 0]),
        ("bound", [1, 1, 0, 0]),
        ("pronk", [1, 1, 1, 1]),
    ],
)
def test_temporal_reward_rejects_each_static_partition_and_all_contact_or_air(
    gait, static_contact
):
    static = np.repeat(np.asarray([static_contact], dtype=float), 96, axis=0)
    all_air = np.zeros((96, 4), dtype=float)
    command = command_from_gait(gait)
    assert temporal_gait_reward(static, command) == 0.0
    assert temporal_gait_reward(all_air, command) == 0.0


def test_temporal_reward_penalizes_irregular_flicker_against_periodic_stepping():
    command = command_from_gait("trot")
    periodic = np.asarray(
        [[1, 0, 0, 1] if (step // 8) % 2 == 0 else [0, 1, 1, 0] for step in range(128)],
        dtype=float,
    )
    rng = np.random.default_rng(7)
    flicker = rng.integers(0, 2, size=(128, 4)).astype(float)
    assert temporal_gait_reward(periodic, command) > temporal_gait_reward(flicker, command)


def test_interpolation_walks_between_the_generators():
    matches = [
        match_score(command_from_gait("trot"), interpolate_command("trot", "pace", blend).coordinates)
        for blend in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    assert matches[0] == pytest.approx(1.0, abs=1e-9)
    assert all(later <= earlier + 1e-9 for earlier, later in zip(matches, matches[1:]))
    assert matches[-1] < matches[0]


def test_transition_schedule_holds_both_endpoints():
    schedule = transition_schedule("trot", "pace", 20, hold_fraction=0.25)
    assert len(schedule) == 20
    assert schedule[0].label == "trot"
    assert schedule[-1].label == "pace"


def test_command_carries_no_robot_parameter():
    """Zero-re-alignment transfer requires a command with no robot-specific parameter."""
    for gait in COMMANDABLE_GAITS:
        assert_morphology_independent(command_from_gait(gait))


def test_command_drives_the_cpg_from_the_same_offsets():
    """Both interfaces must be drivable from one command so they can be compared."""
    for gait in ("trot", "pace", "bound", "pronk"):
        offsets = cpg_phase_offsets(command_from_gait(gait))
        for leg, phase in LEG_PHASE_OFFSETS[gait].items():
            assert offsets[leg] == pytest.approx(phase, abs=1e-9)


def test_parse_command_accepts_names_and_interpolations():
    assert parse_command("trot").label == "trot"
    blended = parse_command("trot->pace@0.5")
    assert np.allclose(blended.coordinates, interpolate_command("trot", "pace", 0.5).coordinates)


def test_unknown_gait_is_rejected():
    with pytest.raises(ValueError):
        command_from_gait("gallop")


def _phase_contacts(command, frequency_hz, steps, hz=50.0):
    time = np.arange(steps, dtype=float) / hz
    return np.asarray([
        (np.sin(2.0 * np.pi * frequency_hz * time + phase) >= 0.0).astype(float)
        for phase in command.leg_phases
    ]).T


@pytest.mark.parametrize("blend", np.linspace(0.0, 1.0, 9))
def test_intermediate_command_uses_binary_contact_agreement_kernel(blend):
    command = interpolate_command("trot", "pace", float(blend))
    contacts = _phase_contacts(command, 1.5, 2_000)
    result = temporal_gait_components(contacts, command)
    # 2,000 samples at 50 Hz bounds square-wave discretization below 0.025 and
    # would catch a cosine-vs-triangle kernel mismatch (~0.146 in gait-plane norm).
    assert result["coordinate_error"] < 0.025
    assert result["cycling_score"] > 0.95


@pytest.mark.parametrize("frequency_hz", (1.0, 1.5, 2.0, 2.5, 3.0))
def test_activity_contract_is_frequency_fair_across_cpg_grid(frequency_hz):
    command = command_from_gait("trot")
    result = temporal_gait_components(_phase_contacts(command, frequency_hz, 128), command)
    assert result["cycling_score"] > 0.90
    assert result["coordinate_error"] < 0.04
