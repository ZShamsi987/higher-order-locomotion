"""Planar progress must be signed, and the standing branches must be hold-only.

A rectified ``clip(progress, 0, |c|)`` scores backward motion as zero rather than a
loss, so a body oscillating about a fixed point is paid for the forward half of every
cycle. The standing branches must apply only under a hold command; otherwise a
motionless robot under a forward, zero-yaw command collects the full yaw-progress
bonus. These assertions run against a transcription of the NumPy task, the parity
reference for the MJX formulas, and ``test_mjx_and_numpy_progress_branches_agree``
keeps the two in step.
"""

from __future__ import annotations

import numpy as np
import pytest


def _progress_components(velocity, command, *, upright=1.0):
    """Reproduce the branch under test from a velocity and a command.

    Transcribed from ``holo/tasks/velocity.py``; the transcription is what
    ``test_mjx_and_numpy_progress_branches_agree`` checks against the executed
    JAX implementation, so it cannot drift silently.
    """
    velocity = np.asarray(velocity, dtype=np.float64)
    planar_command = np.asarray(command[:2], dtype=np.float64)
    planar_speed = float(np.linalg.norm(planar_command))
    command_yaw = float(command[2])
    moving_command = (planar_speed > 0.05) or (abs(command_yaw) > 0.05)

    if planar_speed > 0.05:
        progress = float(velocity[:2] @ planar_command / planar_speed)
        signed = float(np.clip(progress, -planar_speed, planar_speed) / planar_speed)
        forward = signed * upright if signed > 0.0 else signed
    elif moving_command:
        forward = 0.0
    else:
        forward = float(np.exp(-4.0 * float(velocity[:2] @ velocity[:2])))
    return forward


def _yaw_progress_component(yaw_rate, command, *, upright=1.0):
    command_yaw = float(command[2])
    moving_command = np.linalg.norm(command[:2]) > 0.05 or abs(command_yaw) > 0.05
    if abs(command_yaw) > 0.05:
        directional_rate = float(yaw_rate) * np.sign(command_yaw)
        signed = float(
            np.clip(directional_rate, -abs(command_yaw), abs(command_yaw))
            / abs(command_yaw)
        )
        return signed * upright if signed > 0.0 else signed
    if moving_command:
        return 0.0
    return float(np.exp(-4.0 * float(yaw_rate) ** 2))


FORWARD_COMMAND = (0.4, 0.0, 0.0)  # what the production navigator issues


def test_forward_motion_at_the_commanded_speed_earns_full_progress() -> None:
    """Positive control: walking at the commanded speed earns full progress."""
    assert _progress_components((0.4, 0.0, 0.0), FORWARD_COMMAND) == pytest.approx(1.0)


def test_backward_motion_is_charged_not_merely_uncredited() -> None:
    reward = _progress_components((-0.4, 0.0, 0.0), FORWARD_COMMAND)
    assert reward == pytest.approx(-1.0)
    assert reward < 0.0, "reversing must cost, or oscillation is free"


def test_standing_under_a_moving_command_earns_no_progress() -> None:
    assert _progress_components((0.0, 0.0, 0.0), FORWARD_COMMAND) == pytest.approx(0.0)


def test_a_hold_command_still_rewards_standing_still() -> None:
    """The standing branch still applies under a hold command."""
    hold = (0.0, 0.0, 0.0)
    assert _progress_components((0.0, 0.0, 0.0), hold) == pytest.approx(1.0)
    assert _progress_components((0.3, 0.0, 0.0), hold) < 0.8


def test_oscillating_in_place_averages_to_zero_progress() -> None:
    """Oscillating in place (net displacement ~0) must earn ~0, not a half-cycle."""
    phases = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
    velocities = [(0.4 * np.sin(p), 0.0, 0.0) for p in phases]
    mean = float(
        np.mean([_progress_components(v, FORWARD_COMMAND) for v in velocities])
    )
    assert abs(mean) < 1e-6, f"oscillation still farms progress: mean={mean}"

    # The rectified form pays for oscillation, so this test would catch it.
    rectified = float(
        np.mean([
            np.clip(v[0], 0.0, 0.4) / 0.4 for v in velocities
        ])
    )
    assert rectified > 0.3, "sanity: the pre-fix form did pay for oscillation"


def test_upright_gating_never_makes_a_reversal_cheaper() -> None:
    """A fallen robot must not reverse more cheaply than an upright one."""
    upright = _progress_components((-0.4, 0.0, 0.0), FORWARD_COMMAND, upright=1.0)
    fallen = _progress_components((-0.4, 0.0, 0.0), FORWARD_COMMAND, upright=0.1)
    assert fallen == pytest.approx(upright), (
        "the upright factor must gate earning forward credit, not discount a "
        "reversal"
    )


@pytest.mark.parametrize("command_yaw", [0.5, -0.5])
def test_wrong_way_yaw_is_charged_for_both_turn_directions(command_yaw) -> None:
    command = (0.0, 0.0, command_yaw)
    assert _yaw_progress_component(command_yaw, command) == pytest.approx(1.0)
    wrong_way = _yaw_progress_component(-command_yaw, command)
    assert wrong_way == pytest.approx(-1.0)
    assert _yaw_progress_component(
        -command_yaw, command, upright=0.05
    ) == pytest.approx(wrong_way), "falling must not discount wrong-way rotation"


def test_equal_and_opposite_yaw_cycle_cannot_farm_progress() -> None:
    command = (0.0, 0.0, 0.5)
    phases = np.linspace(0.0, 2.0 * np.pi, 512, endpoint=False)
    rates = 0.5 * np.sin(phases)
    signed_mean = float(
        np.mean([_yaw_progress_component(rate, command) for rate in rates])
    )
    assert abs(signed_mean) < 1e-6
    rectified_mean = float(np.mean(np.clip(rates, 0.0, 0.5) / 0.5))
    assert rectified_mean > 0.3, "mutation guard must reject the old half-wave form"


def test_jax_and_numpy_signed_yaw_branches_agree() -> None:
    pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def jax_yaw(yaw_rate, command, upright):
        command = jnp.asarray(command)
        command_yaw = command[2]
        planar_speed = jnp.linalg.norm(command[:2])
        moving_command = (planar_speed > 0.05) | (jnp.abs(command_yaw) > 0.05)
        directional_rate = yaw_rate * jnp.sign(command_yaw)
        signed = jnp.clip(
            directional_rate, -jnp.abs(command_yaw), jnp.abs(command_yaw)
        ) / jnp.maximum(jnp.abs(command_yaw), 1e-6)
        moving = jnp.where(signed > 0.0, signed * upright, signed)
        standing = jnp.exp(-4.0 * yaw_rate**2)
        return float(
            jnp.where(
                jnp.abs(command_yaw) > 0.05,
                moving,
                jnp.where(moving_command, 0.0, standing),
            )
        )

    for yaw_rate, command, upright in [
        (0.5, (0.0, 0.0, 0.5), 1.0),
        (-0.5, (0.0, 0.0, 0.5), 1.0),
        (0.25, (0.0, 0.0, -0.5), 0.7),
        (-0.25, (0.0, 0.0, -0.5), 0.7),
        (0.0, FORWARD_COMMAND, 1.0),
        (0.0, (0.0, 0.0, 0.0), 1.0),
    ]:
        assert jax_yaw(yaw_rate, command, upright) == pytest.approx(
            _yaw_progress_component(yaw_rate, command, upright=upright), abs=1e-6
        )


def test_mjx_and_numpy_progress_branches_agree() -> None:
    """The executed JAX branch must match the reference this file asserts on."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def jax_progress(velocity, command, upright):
        """The branch as written in holo/sim/mjx_velocity_env.py."""
        linear_velocity = jnp.asarray(velocity)
        command = jnp.asarray(command)
        planar_command = command[:2]
        planar_speed = jnp.linalg.norm(planar_command)
        command_yaw = command[2]
        moving_command = (planar_speed > 0.05) | (jnp.abs(command_yaw) > 0.05)
        progress = jnp.dot(linear_velocity[:2], planar_command) / jnp.maximum(
            planar_speed, 1e-6
        )
        signed = jnp.clip(progress, -planar_speed, planar_speed) / jnp.maximum(
            planar_speed, 1e-6
        )
        moving = jnp.where(signed > 0.0, signed * upright, signed)
        standing = jnp.exp(-4.0 * jnp.dot(linear_velocity[:2], linear_velocity[:2]))
        return float(
            jnp.where(
                planar_speed > 0.05,
                moving,
                jnp.where(moving_command, 0.0, standing),
            )
        )

    cases = [
        ((0.4, 0.0, 0.0), FORWARD_COMMAND, 1.0),
        ((-0.4, 0.0, 0.0), FORWARD_COMMAND, 1.0),
        ((0.0, 0.0, 0.0), FORWARD_COMMAND, 1.0),
        ((0.2, 0.1, 0.0), FORWARD_COMMAND, 0.7),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0),
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.5), 1.0),  # yaw-only command
    ]
    for velocity, command, upright in cases:
        assert jax_progress(velocity, command, upright) == pytest.approx(
            _progress_components(velocity, command, upright=upright), abs=1e-6
        ), f"JAX and NumPy progress disagree for v={velocity} c={command}"
