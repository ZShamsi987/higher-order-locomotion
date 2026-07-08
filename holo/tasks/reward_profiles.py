"""Versioned velocity-task reward profiles and their content-addressed specs.

``baseline_simple_v1`` is a four-term reward used as a simple comparison against
the full reward, which remains the default. Its older name ``legacy_simple_v1``
(:data:`LEGACY_SIMPLE_REWARD_PROFILE`) is still accepted when reading existing
artifacts, because it is part of their hashed provenance. Use
:func:`canonical_reward_profile` when comparing a profile string read from an
artifact.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
from typing import Mapping


FULL_REWARD_PROFILE = "full_v1"
SIMPLE_REWARD_PROFILE = "baseline_simple_v1"
CHALLENGE_REWARD_PROFILE = "challenge_locomotion_v2"

# Older spelling of SIMPLE_REWARD_PROFILE found in existing artifacts. Accepted
# on input, never emitted on output.
LEGACY_SIMPLE_REWARD_PROFILE = "legacy_simple_v1"

CHALLENGE_REWARD_FORMULA_VERSION = (
    "holo-challenge-locomotion-reward-v2-signed-progress-r10"
)

# Profiles a caller may select. The legacy alias is excluded so new runs cannot
# use it.
SUPPORTED_REWARD_PROFILES = (
    FULL_REWARD_PROFILE,
    SIMPLE_REWARD_PROFILE,
    CHALLENGE_REWARD_PROFILE,
)

# Profiles that may be read from an existing artifact, including the legacy
# spelling.
READABLE_REWARD_PROFILES = SUPPORTED_REWARD_PROFILES + (LEGACY_SIMPLE_REWARD_PROFILE,)


def canonical_reward_profile(profile: str) -> str:
    """Map a profile name read from an artifact onto its canonical spelling.

    Historical artifacts record ``legacy_simple_v1``; current code refers to
    ``baseline_simple_v1``. Comparing a raw artifact string against the current
    constant would classify those runs as an unknown profile, so such
    comparisons should go through this function.

    Unknown names are returned unchanged rather than raising, so that a caller
    inspecting a foreign artifact gets the original string back to report,
    instead of an exception from deep inside an aggregation routine.
    """
    if profile == LEGACY_SIMPLE_REWARD_PROFILE:
        return SIMPLE_REWARD_PROFILE
    return profile

# Weights for the challenge (obstacle-course) profile. They override fields of the
# velocity reward dataclass and leave the other profiles and checkpoint semantics
# unchanged; ChallengeRewardSpec in holo/course/contract.py mirrors them.
#
# forward_progress (3.0) is signed and clipped at the commanded speed, so moving
# faster than commanded earns nothing extra. ChallengeRewardSpec.validate requires
# progress + heading weights to exceed 5x the survival weights (upright, height,
# alive). Progress uses body-frame velocity, so on its own it does not penalize a
# robot that walks in circles; heading hold comes from the yaw-tracking term.
#
# yaw_tracking_scale (12.0) sharpens the penalty on uncommanded yaw: at 0.4 rad/s
# of drift the term drops to 0.147 (0.527 at scale 4.0), while an exactly executed
# commanded turn still scores 1.0. The absolute yaw-rate penalty stays at its
# default of 0.0 because it would also penalize the commanded turns that the C2
# tier measures.
#
# The gait-shaping terms are small or off. foot_slip and support_quality are 0.0:
# the full_v1 profile produces walkers with low stance slip without them, and
# support_quality (a stance-foot count that targets three feet below 0.45 m/s) can
# be farmed by a stationary oscillator under a slow command. synchronized_contact
# (0.30) and vertical_velocity (0.20) stay small but nonzero as a flight penalty.
#
# The weights were chosen so that controllers that do not walk (standing still,
# oscillating in place) earn less than 25% of the per-step reward ceiling.
CHALLENGE_REWARD_OVERRIDES = {
    "linear_tracking_weight": 1.0,
    "forward_progress_weight": 3.0,
    "yaw_tracking_weight": 2.0,
    "yaw_tracking_scale": 12.0,
    "yaw_progress_weight": 1.5,
    "upright_weight": 0.25,
    "height_weight": 0.15,
    "air_time_weight": 0.50,
    "alive_weight": 0.0,
    "torque_penalty_weight": 0.00020,
    "action_rate_penalty_weight": 0.015,
    "joint_velocity_penalty_weight": 0.001,
    "vertical_velocity_penalty_weight": 0.20,
    "foot_slip_penalty_weight": 0.0,
    "actuator_saturation_penalty_weight": 0.15,
    "support_quality_weight": 0.0,
    "synchronized_contact_penalty_weight": 0.30,
    "body_angular_velocity_penalty_weight": 0.15,
    "posture_penalty_weight": 0.08,
    "obstacle_contact_penalty_weight": 1.0,
    "fall_penalty": 12.0,
}

SIMPLE_TWIST_ERROR_SCALES = (0.8, 0.25, 0.6)
SIMPLE_REWARD_COEFFICIENTS = {
    "twist_tracking": 1.0,
    "upright": 0.5,
    "normalized_torque": -0.5,
    "normalized_action_rate": -0.5,
}


def simple_reward_from_components(components: Mapping[str, object]):
    """Backend-neutral exact four-term formula used by NumPy and JAX envs."""

    return (
        components["simple_twist_tracking_reward"]
        + 0.5 * components["simple_upright_reward"]
        - 0.5 * components["normalized_torque_cost"]
        - 0.5 * components["normalized_action_rate_cost"]
    )


def challenge_reward_from_components(
    components: Mapping[str, object],
    config: object,
):
    """Clock-free v2 course objective, shared by NumPy tests and MJX."""
    return (
        config.linear_tracking_weight * components["linear_tracking_reward"]
        + config.forward_progress_weight * components["forward_progress_reward"]
        + config.yaw_tracking_weight * components["yaw_tracking_reward"]
        + config.yaw_progress_weight * components["yaw_progress_reward"]
        + config.upright_weight * components["upright_reward"]
        + config.height_weight * components["height_reward"]
        + config.air_time_weight * components["air_time_reward"]
        + config.alive_weight * components["upright_reward"]
        - config.torque_penalty_weight * components["torque_cost"]
        - config.action_rate_penalty_weight * components["action_rate_cost"]
        - config.joint_velocity_penalty_weight * components["joint_velocity_cost"]
        - config.vertical_velocity_penalty_weight
        * components["vertical_velocity_cost"]
        - config.yaw_rate_penalty_weight * components["yaw_rate_cost"]
        - config.foot_slip_penalty_weight * components["foot_slip_speed"]
        - config.actuator_saturation_penalty_weight
        * components["actuator_saturation_fraction"]
        + config.support_quality_weight * components["support_quality_reward"]
        - config.synchronized_contact_penalty_weight
        * (
            components["synchronized_contact_transition_cost"]
            + components["flight_indicator"]
        )
        - config.body_angular_velocity_penalty_weight
        * components["body_angular_velocity_cost"]
        - config.posture_penalty_weight * components["posture_cost"]
        - config.obstacle_contact_penalty_weight
        * components["obstacle_contact_cost"]
    )


def canonical_reward_digest(payload: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def reward_spec_payload(config: object) -> dict[str, object]:
    """Return the complete reward contract consumed by a new experiment."""

    if not is_dataclass(config):
        raise TypeError("reward config must be a dataclass instance")
    values = asdict(config)
    profile = values.get("reward_profile")
    if profile not in SUPPORTED_REWARD_PROFILES:
        raise ValueError(
            f"unsupported reward profile {profile!r}; "
            f"available={SUPPORTED_REWARD_PROFILES}"
        )
    if profile in {FULL_REWARD_PROFILE, CHALLENGE_REWARD_PROFILE}:
        formula = {
            "version": (
                "holo-full-reward-v1-preserved"
                if profile == FULL_REWARD_PROFILE
                else CHALLENGE_REWARD_FORMULA_VERSION
            ),
            "active_terms": [
                "linear_tracking",
                "planar_progress",
                "yaw_tracking",
                "yaw_progress",
                "upright",
                "height",
                "air_time",
                "alive_upright",
                "torque",
                "action_rate",
                "joint_velocity",
                "vertical_velocity",
                "yaw_rate",
                "foot_slip",
                "actuator_saturation",
                "speed_adaptive_support_quality",
                "synchronized_contact_transition",
                "body_roll_pitch_rate",
                "home_posture_deviation",
                "obstacle_contact",
            ],
            "fall_termination_penalty_uses_config": True,
        }
        if profile == CHALLENGE_REWARD_PROFILE:
            formula.update(
                {
                    "frozen_coefficients": dict(CHALLENGE_REWARD_OVERRIDES),
                    "design_constraint": (
                        "commanded-heading progress and signed heading tracking "
                        "dominate survival in place"
                    ),
                    "frozen_with": "holo-challenge-contract-v13-unconstrained-gait",
                    "progress_semantics": {
                        "planar": "signed_clipped_command_normalized",
                        "yaw": "signed_clipped_command_normalized",
                        "positive_credit_upright_gated": True,
                        "wrong_way_credit_upright_gated": False,
                    },
                }
            )
    else:
        formula = {
            # Provenance string kept under the old name. It is hashed into
            # ``reward_spec_sha256``, so changing it would change the digest of
            # every simple-profile run.
            "version": "simple-four-term-v1",
            "active_terms": list(SIMPLE_REWARD_COEFFICIENTS),
            "coefficients": dict(SIMPLE_REWARD_COEFFICIENTS),
            "twist_error_scales": list(SIMPLE_TWIST_ERROR_SCALES),
            "twist_tracking": "exp(-mean((twist_error / scale)^2))",
            "upright": "clip(-projected_gravity_z, 0, 1)",
            "normalized_torque": "mean((joint_torque / hardware_torque_limit)^2)",
            "normalized_action_rate": "mean(((action - previous_action) / 2)^2)",
            "fall_termination_penalty_uses_config": False,
        }
    return {
        "schema_version": 1,
        "profile": profile,
        "formula": formula,
        "complete_velocity_reward_config": values,
    }


def reward_spec_and_digest(config: object) -> tuple[dict[str, object], str]:
    payload = reward_spec_payload(config)
    return payload, canonical_reward_digest(payload)


def validate_reward_binding(
    summary: Mapping[str, object],
    *,
    expected_profile: str | None = None,
) -> dict[str, object]:
    """Validate a new summary's content-addressed reward contract."""

    profile = summary.get("reward_profile")
    payload = summary.get("reward_spec")
    digest = summary.get("reward_spec_sha256")
    # Existing summaries may use the legacy profile spelling, so validate
    # against the readable set rather than the selectable set.
    if profile not in READABLE_REWARD_PROFILES:
        raise ValueError("summary lacks a supported explicit reward profile")
    if expected_profile is not None and canonical_reward_profile(
        profile
    ) != canonical_reward_profile(expected_profile):
        raise ValueError(
            f"reward profile mismatch: expected {expected_profile!r}, got {profile!r}"
        )
    if not isinstance(payload, Mapping) or payload.get("profile") != profile:
        raise ValueError("summary reward specification does not bind its profile")
    if digest != canonical_reward_digest(payload):
        raise ValueError("summary reward specification hash mismatch")
    if profile == CHALLENGE_REWARD_PROFILE:
        formula = payload.get("formula")
        if (
            not isinstance(formula, Mapping)
            or formula.get("version") != CHALLENGE_REWARD_FORMULA_VERSION
        ):
            raise ValueError(
                "challenge reward formula revision is stale; rectified-yaw and "
                "signed-yaw artifacts cannot be mixed"
            )
    return dict(payload)


__all__ = [
    "CHALLENGE_REWARD_OVERRIDES",
    "CHALLENGE_REWARD_FORMULA_VERSION",
    "CHALLENGE_REWARD_PROFILE",
    "FULL_REWARD_PROFILE",
    "SIMPLE_REWARD_COEFFICIENTS",
    "SIMPLE_REWARD_PROFILE",
    "SIMPLE_TWIST_ERROR_SCALES",
    "LEGACY_SIMPLE_REWARD_PROFILE",
    "READABLE_REWARD_PROFILES",
    "SUPPORTED_REWARD_PROFILES",
    "canonical_reward_profile",
    "canonical_reward_digest",
    "challenge_reward_from_components",
    "reward_spec_and_digest",
    "reward_spec_payload",
    "simple_reward_from_components",
    "validate_reward_binding",
]
