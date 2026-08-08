"""Immutable source-environment bindings for the gait-command and cross-body evaluations.

The trainer is the only producer of the source payload. Both evaluations consume it
through :func:`materialize_mjx_config`; evaluator scripts must not reconstruct
policy-facing settings from local defaults.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
import hashlib
import json
import math
from typing import Mapping

from holo.tasks.reward_profiles import (
    canonical_reward_digest,
    reward_spec_and_digest,
    validate_reward_binding,
)


GAIT_PROTOCOL_VERSION = "gait-control-v9-bound-network-actuator-command-scope"
GAIT_EVALUATION_CONTRACT_VERSION = "gait-source-evaluation-v4-network-actuator"
APPLIED_ENVIRONMENT_VERSION = "gait-applied-mjx-environment-v4-materialized-actuator-domain"
POLICY_NETWORK_CONTRACT_VERSION = "holo-policy-network-v1"
CROSS_BODY_ACTUATOR_MODES = frozenset({
    "gain_force_matched_control", "native_actuator_bundle_descriptive",
})
NATIVE_ACTUATOR_CLAIM_SCOPE = "implementation_bundle_descriptive"
ACTUATOR_DOMAIN_MATCH_VERSION = "body-actuator-domain-match-v1"
_ACTUATOR_FIELDS = (
    "kp_nm_per_rad", "kd_nm_s_per_rad", "forcerange_nm", "action_scale",
    "controller_limits",
)


def _actuator_vector(value: object, name: str, *, pairs: bool = False) -> list[object]:
    if not isinstance(value, list) or len(value) != 12:
        raise ValueError(f"actuator-domain {name} must contain twelve joints")
    result: list[object] = []
    for index, item in enumerate(value):
        values = item if pairs else [item]
        if pairs and (not isinstance(item, list) or len(item) != 2):
            raise ValueError(f"actuator-domain {name}[{index}] must be a lower/upper pair")
        if any(isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(float(number)) for number in values):
            raise ValueError(f"actuator-domain {name}[{index}] must be finite")
        if pairs and float(item[0]) > float(item[1]):
            raise ValueError(f"actuator-domain {name}[{index}] has reversed limits")
        result.append(item)
    return result


def validate_actuator_domain_match(
    payload: Mapping[str, object], *, source_robot: str, target_robot: str
) -> dict[str, object]:
    """Validate an approved per-joint actuator envelope shared by two bodies.

    A mode label alone is not accepted. The payload names both native bodies, a
    common envelope, and the per-joint transformations that produced it. Its
    sha256 covers the rest of the payload, so it can be copied into each rollout
    and re-verified.
    """
    required = {
        "version", "source_robot", "target_robot", "source_native",
        "target_native", "common_envelope", "per_joint_transformations",
        "units", "approved_protocol_id", "review_status", "sha256",
    }
    if set(payload) != required or payload.get("version") != ACTUATOR_DOMAIN_MATCH_VERSION:
        raise ValueError("actuator-domain match has an unsupported schema")
    if payload.get("source_robot") != source_robot or payload.get("target_robot") != target_robot:
        raise ValueError("actuator-domain match is for a different robot pair")
    if payload.get("review_status") != "APPROVED" or not str(payload.get("approved_protocol_id", "")).strip():
        raise ValueError("actuator-domain match lacks an approved protocol decision")
    unsigned = dict(payload)
    digest = unsigned.pop("sha256")
    if not isinstance(digest, str) or digest != canonical_digest(unsigned):
        raise ValueError("actuator-domain match digest mismatch")
    for domain_name in ("source_native", "target_native", "common_envelope"):
        domain = payload.get(domain_name)
        if not isinstance(domain, Mapping) or set(domain) != set(_ACTUATOR_FIELDS):
            raise ValueError(f"actuator-domain {domain_name} is incomplete")
        _actuator_vector(domain["kp_nm_per_rad"], f"{domain_name}.kp_nm_per_rad")
        _actuator_vector(domain["kd_nm_s_per_rad"], f"{domain_name}.kd_nm_s_per_rad")
        _actuator_vector(domain["forcerange_nm"], f"{domain_name}.forcerange_nm", pairs=True)
        _actuator_vector(domain["action_scale"], f"{domain_name}.action_scale")
        if not isinstance(domain["controller_limits"], Mapping):
            raise ValueError(f"actuator-domain {domain_name}.controller_limits must be serialized")
    transforms = payload.get("per_joint_transformations")
    if not isinstance(transforms, list) or len(transforms) != 12:
        raise ValueError("actuator-domain match requires twelve per-joint transformations")
    for index, transform in enumerate(transforms):
        if not isinstance(transform, Mapping) or set(transform) != {"joint_index", "source", "target", "common"}:
            raise ValueError("actuator-domain transformation schema is invalid")
        if transform["joint_index"] != index:
            raise ValueError("actuator-domain transformations must be ordered by joint index")
        for body in ("source", "target", "common"):
            values = transform[body]
            if not isinstance(values, Mapping) or set(values) != {"kp_nm_per_rad", "kd_nm_s_per_rad", "forcerange_nm", "action_scale"}:
                raise ValueError("actuator-domain transformation omits a physical field")
    if not isinstance(payload.get("units"), Mapping) or not payload["units"]:
        raise ValueError("actuator-domain match omits units")
    return dict(payload)

# Complete policy/physics-facing MJXVelocityConfig surface, with nested command
# and reward dataclasses expanded into content-addressable JSON.
ENVIRONMENT_FIELDS = frozenset({
    "forward_min", "forward_max", "lateral_max", "yaw_rate_max",
    "zero_command_probability", "command_mode_weights", "control_decimation", "episode_seconds",
    "randomize_initial_state", "use_gait_prior", "use_phase_clock",
    "phase_clock_observed",
    "include_angular_velocity", "include_linear_acceleration", "include_contacts",
    "observation_history_steps", "gait_prior_thigh_amplitude",
    "gait_prior_calf_amplitude", "gait_prior_frequency_hz",
    "gait_prior_amplitude_scale", "terminate_on_fall", "observation_clip",
    "cost_clip", "reward_clip_min", "reward_clip_max", "backend",
    "number_of_primitives", "primitive_intensity_min", "primitive_intensity_max",
    "observation_mode", "observation_noise_std", "action_latency_steps",
    "action_latency_min_steps", "action_latency_max_steps", "motor_strength_scale",
    "disabled_joint_index", "disabled_leg", "policy_action_scale",
    "deployment_controller_enabled", "deployment_action_magnitude_limit",
    "deployment_action_slew_limit", "observation_noise_std_min",
    "observation_noise_std_max", "contact_dropout_probability",
    "actuator_gain_scale", "friction_scale", "mass_scale", "added_payload_kg",
    "payload_placement",
    # Terrain fields. The defaults (flat, 0 degrees) reproduce the flat-ground
    # environment.
    "slope_degrees", "terrain_profile", "terrain_seed",
    # C5 mixed-terrain bank. Defaults (None/False) reproduce the single-terrain
    # environment exactly; a mixed-terrain run is identifiable from these fields
    # rather than only from its terrain hash.
    "terrain_bank_members", "terrain_bank_use_training_layouts",
    "uniform_heightfield",
    "heading_locked_corridor", "obstacle_height_m",
    "exteroception_mode", "exteroception_range_noise_std_m",
    "exteroception_dropout_probability", "challenge_layout",
    "randomized_waypoint_training", "randomized_waypoint_min_range_m",
    "randomized_waypoint_max_range_m", "randomized_waypoint_bearing_limit_rad",
    "fixed_waypoint_training", "fixed_waypoint_range_m",
    "contact_time_constant", "contact_damping_ratio",
    "gait_match_weight", "gait_match_scale", "gait_history_steps", "gait_commands",
    "gait_transition_probability", "gait_intermediate_probability",
    "gait_transition_start_fraction", "gait_transition_duration_fraction",
    "gait_transition_bins", "gait_max_transitions_per_window",
    "reward_profile", "reward_spec", "reward_spec_sha256", "reward_config",
    "deployment_controller", "deployment_controller_hash", "contact_estimator",
    "contact_estimator_hash", "domain_randomization",
})

_BOOLEAN_FIELDS = {
    "randomize_initial_state", "use_gait_prior", "use_phase_clock",
    "phase_clock_observed",
    "terminate_on_fall", "include_angular_velocity", "include_linear_acceleration",
    "include_contacts", "deployment_controller_enabled", "heading_locked_corridor",
    "randomized_waypoint_training",
    "fixed_waypoint_training",
    "uniform_heightfield", "terrain_bank_use_training_layouts",
}
_NON_NUMERIC_FIELDS = {
    "backend", "observation_mode", "disabled_leg", "payload_placement", "gait_commands",
    "terrain_profile", "terrain_bank_members",
    "command_mode_weights", "exteroception_mode", "challenge_layout",
    "reward_profile", "reward_spec", "reward_spec_sha256", "reward_config",
    "deployment_controller", "deployment_controller_hash", "contact_estimator",
    "contact_estimator_hash", "domain_randomization",
}


def canonical_digest(value: Mapping[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def policy_network_contract(summary: Mapping[str, object]) -> dict[str, object]:
    """Return the checkpoint-bound architecture rather than evaluator defaults."""
    training = summary.get("training_config")
    observation = summary.get("observation_contract")
    required = ("baseline", "action_size", "trainable_parameter_count")
    if not isinstance(training, Mapping) or not isinstance(observation, Mapping):
        raise ValueError("policy network contract requires training and observation payloads")
    missing = [name for name in required if name not in summary]
    missing += [name for name in ("policy_hidden_layers", "value_hidden_layers", "init_noise_std") if name not in training]
    missing += [name for name in ("frame_dimension", "history_steps") if name not in observation]
    if missing:
        raise ValueError(f"policy network contract lacks fields: {sorted(set(missing))}")
    policy_layers = list(training["policy_hidden_layers"])
    value_layers = list(training["value_hidden_layers"])
    if not policy_layers or not value_layers or any(not isinstance(v, int) or v <= 0 for v in policy_layers + value_layers):
        raise ValueError("policy network contract has invalid hidden layouts")
    frame_width, history, actions = (int(observation["frame_dimension"]), int(observation["history_steps"]), int(summary["action_size"]))
    if min(frame_width, history, actions, int(summary["trainable_parameter_count"])) <= 0:
        raise ValueError("policy network contract has nonpositive dimensions")
    baseline = str(summary["baseline"])
    structured = baseline != "monolithic_mlp"
    return {
        "schema_version": POLICY_NETWORK_CONTRACT_VERSION,
        "baseline": baseline,
        "family": "structured" if structured else "monolithic",
        "observation_size": frame_width * history * actions,
        "per_frame_observation_width": frame_width,
        "observation_history_steps": history,
        "action_size": actions,
        "policy_hidden_layers": policy_layers,
        "value_hidden_layers": value_layers,
        "embedding_width": policy_layers[0] if structured else None,
        "layer_count": len(policy_layers),
        "init_noise_std": float(training["init_noise_std"]),
        "normalization_preprocessing": "brax_running_statistics_normalize_v1",
        "structured_encoder_options": {
            "baseline": baseline if structured else None,
            "eq_hodge_normalizer": summary.get("eq_hodge_normalizer", "not_applicable"),
        },
        "trainable_parameter_count": int(summary["trainable_parameter_count"]),
    }


def validate_policy_network_binding(summary: Mapping[str, object]) -> dict[str, object]:
    contract = summary.get("policy_network_contract")
    if not isinstance(contract, Mapping):
        raise ValueError("source summary lacks checkpoint-bound policy network contract")
    expected = policy_network_contract(summary)
    if dict(contract) != expected or summary.get("policy_network_contract_sha256") != canonical_digest(expected):
        raise ValueError("policy network contract/digest mismatch")
    if contract.get("schema_version") != POLICY_NETWORK_CONTRACT_VERSION:
        raise ValueError("unsupported policy network contract")
    return expected


def policy_observation_contract(environment: Mapping[str, object]) -> dict[str, object]:
    """Describe the learned-policy observation, including the clock values.

    This is smaller than an environment contract: the CPG may have an internal
    oscillator and a nominal action, but the learned residual must receive the
    same feedback tensor as the source policy.
    """
    task = environment.get("task")
    if task not in {"velocity", "gait"}:
        raise ValueError("gait policy observation contract requires velocity or gait task")
    feature_order = [
        "joint_position", "joint_velocity", "previous_action",
        "command_vx", "command_vy", "command_yaw_rate",
        "base_linear_vx", "base_linear_vy", "base_linear_vz",
    ]
    if environment.get("include_angular_velocity"):
        feature_order.extend(("base_angular_vx", "base_angular_vy", "base_angular_vz"))
    if environment.get("include_linear_acceleration"):
        feature_order.extend(("imu_specific_force_x", "imu_specific_force_y", "imu_specific_force_z"))
    feature_order.extend(("projected_gravity_x", "projected_gravity_y", "projected_gravity_z"))
    if environment.get("include_contacts"):
        feature_order.append("estimated_foot_contact")
    # These two columns are kept in every variant for checkpoint layout
    # compatibility. The gait-command study requires them to be all zero.
    feature_order.extend(("phase_sin", "phase_cos"))
    if task == "gait":
        feature_order.extend(("gait_command_trot", "gait_command_pace", "gait_command_bound"))
    exteroception_mode = environment.get("exteroception_mode", "blind")
    if exteroception_mode in {"planar", "planar_height"}:
        feature_order.extend(f"range_ray_{index}" for index in range(11))
    if exteroception_mode == "planar_height":
        feature_order.extend(
            f"height_scan_{row}_{column}"
            for row in range(5)
            for column in range(3)
        )
    if exteroception_mode not in {"blind", "planar", "planar_height"}:
        raise ValueError("unsupported course exteroception mode")
    phase_values: list[object]
    if environment.get("phase_clock_observed") is True:
        phase_values = ["sin(gait_phase)", "cos(gait_phase)"]
    else:
        phase_values = [0.0, 0.0]
    return {
        "version": "gait-policy-observation-v1",
        "feature_order": feature_order,
        "per_joint_feature_count": len(feature_order),
        "observation_history_steps": int(environment["observation_history_steps"]),
        "policy_observation_dimensions": 12 * len(feature_order) * int(environment["observation_history_steps"]),
        "phase_channel_names": ["phase_sin", "phase_cos"],
        "phase_channel_values": phase_values,
        "phase_clock_observed": environment.get("phase_clock_observed") is True,
        "phase_channel_mask": [0.0, 0.0] if phase_values == [0.0, 0.0] else [1.0, 1.0],
    }


def bind_policy_observation_identity(
    environment: Mapping[str, object], *, task: object, robot: object
) -> dict[str, object]:
    """Join checkpoint identity to a serialized executable environment.

    The trainer stores task and robot outside
    ``mjx_evaluation_environment``. Observation-contract consumers require the
    joined view and must reject an identity conflict instead of guessing.
    """
    if task not in {"velocity", "gait"}:
        raise ValueError("policy observation identity requires velocity or gait task")
    if not isinstance(robot, str) or not robot:
        raise ValueError("policy observation identity requires a robot")
    result = dict(environment)
    for field, expected in (("task", task), ("robot", robot)):
        if field in result and result[field] != expected:
            raise ValueError(f"policy observation environment conflicts on {field}")
        result[field] = expected
    return result


def matched_policy_observation_contract(
    source_environment: Mapping[str, object], cpg_environment: Mapping[str, object]
) -> dict[str, object]:
    """Content-addressed record that the source and CPG policies see identical feedback."""
    source = policy_observation_contract(source_environment)
    cpg = policy_observation_contract(cpg_environment)
    source_digest, cpg_digest = canonical_digest(source), canonical_digest(cpg)
    matched = source == cpg and source["phase_channel_values"] == [0.0, 0.0]
    return {
        "version": "gait-observation-match-v1",
        "source_policy_observation_contract": source,
        "source_policy_observation_contract_sha256": source_digest,
        "cpg_policy_observation_contract": cpg,
        "cpg_policy_observation_contract_sha256": cpg_digest,
        "source_environment": dict(source_environment),
        "cpg_environment": dict(cpg_environment),
        "source_environment_sha256": canonical_digest(source_environment),
        "cpg_environment_sha256": canonical_digest(cpg_environment),
        "matched": matched,
        "comparison_sha256": canonical_digest({"source": source, "cpg": cpg}),
    }


def validate_matched_policy_observation_contract(contract: Mapping[str, object]) -> None:
    """Reject unverified ``matched`` flags, altered digests, and phase-visible residuals."""
    required = {
        "version", "source_policy_observation_contract",
        "source_policy_observation_contract_sha256",
        "cpg_policy_observation_contract",
        "cpg_policy_observation_contract_sha256", "source_environment_sha256",
        "cpg_environment_sha256", "source_environment", "cpg_environment",
        "matched", "comparison_sha256",
    }
    if set(contract) != required or contract.get("version") != "gait-observation-match-v1":
        raise ValueError("invalid gait observation-match contract")
    source, cpg = (
        contract["source_policy_observation_contract"],
        contract["cpg_policy_observation_contract"],
    )
    source_environment, cpg_environment = (
        contract["source_environment"], contract["cpg_environment"]
    )
    if not all(isinstance(value, Mapping) for value in (source, cpg, source_environment, cpg_environment)):
        raise ValueError("gait observation contracts must be mappings")
    if (
        contract["source_policy_observation_contract_sha256"] != canonical_digest(source)
        or contract["cpg_policy_observation_contract_sha256"] != canonical_digest(cpg)
        or contract["comparison_sha256"] != canonical_digest({"source": source, "cpg": cpg})
        or contract["source_environment_sha256"] != canonical_digest(source_environment)
        or contract["cpg_environment_sha256"] != canonical_digest(cpg_environment)
        or source != policy_observation_contract(source_environment)
        or cpg != policy_observation_contract(cpg_environment)
    ):
        raise ValueError("gait observation contract digest mismatch")
    if (
        contract.get("matched") is not True
        or source != cpg
        or source.get("phase_clock_observed") is not False
        or cpg.get("phase_clock_observed") is not False
        or source.get("phase_channel_values") != [0.0, 0.0]
        or cpg.get("phase_channel_values") != [0.0, 0.0]
        or source.get("phase_channel_mask") != [0.0, 0.0]
        or cpg.get("phase_channel_mask") != [0.0, 0.0]
    ):
        raise ValueError("gait CPG residual observes a nonzero or mismatched phase channel")


def _finite(value: object, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"gait environment {name} must be finite numeric")


def mjx_evaluation_environment(
    config: object,
    domain_randomization: object,
    deployment_controller: object,
) -> dict[str, object]:
    """Serialize the actual trainer environment without evaluator defaults."""

    if not is_dataclass(config) or not is_dataclass(deployment_controller):
        raise TypeError("MJX config and deployment controller must be dataclasses")
    values = asdict(config)
    command = values.pop("command_range")
    reward_config = values.pop("reward_config")
    values.pop("task")
    values.pop("robot")
    contact_estimator = values.pop("contact_estimator")
    values["gait_commands"] = list(values["gait_commands"])
    values.update(command)
    reward_spec, reward_spec_sha256 = reward_spec_and_digest(config.reward_config)
    controller_payload = asdict(deployment_controller)
    controller_hash = deployment_controller.digest()
    contact_hash = config.contact_estimator.digest()
    if isinstance(domain_randomization, Mapping):
        randomization_payload = dict(domain_randomization)
    elif hasattr(domain_randomization, "to_dict"):
        randomization_payload = domain_randomization.to_dict()
    elif is_dataclass(domain_randomization):
        randomization_payload = asdict(domain_randomization)
    else:
        raise TypeError("domain randomization must be serialized or a dataclass")
    values.update({
        "reward_profile": config.reward_config.reward_profile,
        "reward_spec": reward_spec,
        "reward_spec_sha256": reward_spec_sha256,
        "reward_config": reward_config,
        "deployment_controller": controller_payload,
        "deployment_controller_hash": controller_hash,
        "contact_estimator": contact_estimator,
        "contact_estimator_hash": contact_hash,
        "domain_randomization": randomization_payload,
    })
    if set(values) != ENVIRONMENT_FIELDS:
        raise ValueError(
            "trainer MJX environment surface changed without an gait contract update: "
            f"unknown={sorted(set(values) - ENVIRONMENT_FIELDS)}, "
            f"missing={sorted(ENVIRONMENT_FIELDS - set(values))}"
        )
    return values


def _environment(summary: Mapping[str, object]) -> dict[str, object]:
    environment = summary.get("mjx_evaluation_environment")
    if not isinstance(environment, Mapping):
        raise ValueError("source summary lacks complete mjx_evaluation_environment")
    unknown = set(environment).difference(ENVIRONMENT_FIELDS)
    missing = ENVIRONMENT_FIELDS.difference(environment)
    if unknown or missing:
        raise ValueError(
            "unsupported/incomplete gait environment fields: "
            f"unknown={sorted(unknown)}, missing={sorted(missing)}"
        )
    result = dict(environment)
    for name in _BOOLEAN_FIELDS:
        if not isinstance(result[name], bool):
            raise ValueError(f"gait environment {name} must be boolean")
    for name in ENVIRONMENT_FIELDS - _BOOLEAN_FIELDS - _NON_NUMERIC_FIELDS:
        value = result[name]
        if value is not None:
            _finite(value, name)
    if not isinstance(result["gait_commands"], list) or not result["gait_commands"]:
        raise ValueError("gait_commands must be a nonempty list")
    for name in (
        "reward_spec", "reward_config", "deployment_controller",
        "contact_estimator", "domain_randomization",
    ):
        if not isinstance(result[name], Mapping):
            raise ValueError(f"gait environment requires serialized {name}")
    if result["observation_mode"] not in {"full", "real"}:
        raise ValueError("gait environment observation_mode is unsupported")
    validate_reward_binding({
        "reward_profile": result["reward_profile"],
        "reward_spec": result["reward_spec"],
        "reward_spec_sha256": result["reward_spec_sha256"],
    })
    if result["reward_config"].get("reward_profile") != result["reward_profile"]:
        raise ValueError("gait reward config/profile mismatch")
    if canonical_reward_digest(result["reward_spec"]) != result["reward_spec_sha256"]:
        raise ValueError("gait reward specification digest mismatch")
    return result


def source_evaluation_contract(summary: Mapping[str, object]) -> dict[str, object]:
    fields = (
        "task", "robot", "control_interface", "use_gait_prior", "use_phase_clock",
        "phase_clock_observed",
        "checkpoint_sha256", "observation_contract", "contact_measurement_source",
        "policy_network_contract", "policy_network_contract_sha256",
    )
    missing = [field for field in fields if field not in summary]
    if missing:
        raise ValueError(f"source summary lacks immutable gait fields: {missing}")
    if summary["task"] != "gait" or summary["control_interface"] != "gait_coherence_feedback":
        raise ValueError("gait source must be a gait/coherence-feedback checkpoint")
    if summary["use_gait_prior"] is not False or summary["use_phase_clock"] is not False:
        raise ValueError("gait source evaluation requires an explicitly no-prior, no-clock source")
    if summary.get("phase_clock_observed") is not False:
        raise ValueError("gait source evaluation requires zero policy-facing phase channels")
    if not isinstance(summary["observation_contract"], Mapping):
        raise ValueError("gait source requires a serialized observation contract")
    if (
        not isinstance(summary["contact_measurement_source"], Mapping)
        or summary["contact_measurement_source"].get("version")
        not in {
            # v1: older flat-ground checkpoints. v2: course summaries, which
            # also report support on low bars.
            "mjx_penetration_proxy_v1",
            "mjx_penetration_support_proxy_v2",
        }
    ):
        raise ValueError("gait requires explicit MJX contact-measurement provenance")
    environment = _environment(summary)
    network = validate_policy_network_binding(summary)
    if environment["phase_clock_observed"] is not False:
        raise ValueError("gait source environment exposes a phase clock")
    return {
        "version": GAIT_EVALUATION_CONTRACT_VERSION,
        "source": {field: summary[field] for field in fields},
        "policy_network_contract": network,
        "policy_network_contract_sha256": canonical_digest(network),
        "environment": environment,
    }


def bound_mjx_environment(summary: Mapping[str, object]) -> dict[str, object]:
    """Validate and return a trainer-emitted, complete MJX environment."""
    return _environment(summary)


def validate_contract(contract: Mapping[str, object]) -> None:
    if contract.get("version") != GAIT_EVALUATION_CONTRACT_VERSION:
        raise ValueError("unsupported gait source-evaluation contract")
    source = contract.get("source")
    environment = contract.get("environment")
    network = contract.get("policy_network_contract")
    if not isinstance(source, Mapping) or not isinstance(environment, Mapping) or not isinstance(network, Mapping):
        raise ValueError("gait source-evaluation contract lacks source/environment binding")
    if (
        source.get("task") != "gait"
        or source.get("control_interface") != "gait_coherence_feedback"
        or source.get("use_gait_prior") is not False
        or source.get("use_phase_clock") is not False
        or source.get("phase_clock_observed") is not False
        or contract.get("policy_network_contract_sha256") != canonical_digest(network)
        or network.get("schema_version") != POLICY_NETWORK_CONTRACT_VERSION
    ):
        raise ValueError("gait policy network contract digest mismatch")


def applied_environment(
    contract: Mapping[str, object],
    *,
    robot: str,
    cpg: Mapping[str, float] | None = None,
    disabled_leg: str | None = None,
    cross_body_actuator_mode: str = "native_actuator_bundle_descriptive",
    claim_scope: str = NATIVE_ACTUATOR_CLAIM_SCOPE,
    actuator_domain_match: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Create the exact JSON configuration consumed by the gait or cross-body MJX env."""
    validate_contract(contract)
    if cross_body_actuator_mode not in CROSS_BODY_ACTUATOR_MODES:
        raise ValueError("unsupported cross-body actuator mode")
    if (
        cross_body_actuator_mode == "native_actuator_bundle_descriptive"
        and claim_scope != NATIVE_ACTUATOR_CLAIM_SCOPE
    ):
        raise ValueError("native actuator bundles cannot carry a topology-only claim scope")
    if (
        cross_body_actuator_mode == "gain_force_matched_control"
        and claim_scope not in {"topology_only", "morphology_only"}
    ):
        raise ValueError("matched actuator control requires a causal claim scope")
    source = dict(contract["source"])
    if cross_body_actuator_mode == "gain_force_matched_control":
        if actuator_domain_match is None:
            raise ValueError("gain_force_matched_control requires an approved actuator_domain_match payload before launch")
        match = validate_actuator_domain_match(
            actuator_domain_match, source_robot=str(source["robot"]),
            target_robot=str(actuator_domain_match.get("target_robot", "")),
        )
        if robot not in {str(match["source_robot"]), str(match["target_robot"])}:
            raise ValueError("actuator-domain match does not cover the applied robot")
    elif actuator_domain_match is not None:
        raise ValueError("native descriptive actuator bundles must not carry a causal match payload")
    else:
        match = None
    environment = dict(contract["environment"])
    if robot not in {source["robot"], "anymal_c"}:
        raise ValueError("gait/cross-body supports only the source body or declared ANYmal-C target")
    differences: dict[str, object] = {}
    if robot != source["robot"]:
        differences["robot"] = {
            "source": source["robot"], "applied": robot,
            "reason": "cross_body_morphology",
        }
    if disabled_leg is not None:
        if robot == source["robot"]:
            raise ValueError("disabled-leg intervention is only valid on the target body")
        differences["disabled_leg"] = {
            "applied": disabled_leg, "reason": "declared_physics_intervention",
        }
    environment.update({
        "task": "gait", "robot": robot, "use_gait_prior": False,
        "use_phase_clock": False, "disabled_leg": disabled_leg,
        "disabled_joint_index": None,
    })
    if cpg is not None:
        if set(cpg) != {"frequency_hz", "amplitude_scale"}:
            raise ValueError("CPG treatment must contain only frozen frequency/amplitude")
        environment.update({
            "use_gait_prior": True,
            "use_phase_clock": True,
            "phase_clock_observed": False,
            "gait_prior_frequency_hz": float(cpg["frequency_hz"]),
            "gait_prior_amplitude_scale": float(cpg["amplitude_scale"]),
        })
        differences["generator"] = {
            "reason": "registered_cpg_treatment", **dict(cpg),
        }
    result = {
        "version": APPLIED_ENVIRONMENT_VERSION,
        "source_contract_sha256": canonical_digest(contract),
        "configuration": environment,
        "permitted_differences": differences,
        "cross_body_actuator_mode": cross_body_actuator_mode,
        "claim_scope": claim_scope,
        "actuator_domain_contract": {
            "version": "holo-realized-actuator-domain-v2-materialized-match",
            "required_rollout_fields": [
                "kp_nm_per_rad", "kd_nm_s_per_rad", "forcerange_nm",
                "action_scale", "controller_limits", "saturation_fraction",
            ],
            "realized_payload_required": True,
        },
    }
    if match is not None:
        result["actuator_domain_match"] = match
        result["actuator_domain_match_sha256"] = str(match["sha256"])
    return result


def materialize_mjx_config(applied: Mapping[str, object]):
    """Rebuild one MJXVelocityConfig and validate every serialized binding."""

    if applied.get("version") != APPLIED_ENVIRONMENT_VERSION:
        raise ValueError("unsupported applied MJX environment version")
    mode = applied.get("cross_body_actuator_mode")
    raw = applied.get("configuration")
    if not isinstance(raw, Mapping):
        raise ValueError("applied environment lacks configuration")
    config = dict(raw)
    if set(config) != ENVIRONMENT_FIELDS | {"task", "robot"}:
        raise ValueError("applied environment has incomplete or unknown configuration")

    from holo.deployment.contact_estimator import ContactEstimatorSpec
    from holo.deployment.controller import DeploymentControllerSpec
    from holo.sim.domain_randomization import DomainRandomizationConfig
    from holo.sim.mjx_velocity_env import MJXVelocityConfig
    from holo.tasks.velocity import VelocityCommandRange, VelocityRewardConfig

    reward_profile = config.pop("reward_profile")
    reward_spec = config.pop("reward_spec")
    reward_digest = config.pop("reward_spec_sha256")
    reward_values = config.pop("reward_config")
    reward = VelocityRewardConfig(**reward_values)
    regenerated_spec, regenerated_digest = reward_spec_and_digest(reward)
    if (
        reward.reward_profile != reward_profile
        or reward_spec != regenerated_spec
        or reward_digest != regenerated_digest
    ):
        raise ValueError("applied environment reward binding is not executable")

    controller_values = dict(config.pop("deployment_controller"))
    controller_hash = config.pop("deployment_controller_hash")
    for name in (
        "home_pose", "joint_half_ranges", "joint_signs", "position_lower",
        "position_upper",
    ):
        controller_values[name] = tuple(controller_values[name])
    controller = DeploymentControllerSpec(**controller_values)
    if controller.digest() != controller_hash:
        raise ValueError("applied environment controller payload/hash mismatch")

    contact_values = dict(config.pop("contact_estimator"))
    contact_hash = config.pop("contact_estimator_hash")
    contact_values["foot_order"] = tuple(contact_values["foot_order"])
    contact = ContactEstimatorSpec(**contact_values)
    if contact.digest() != contact_hash:
        raise ValueError("applied environment contact-estimator payload/hash mismatch")

    if mode == "gain_force_matched_control":
        source_robot = str(applied.get("permitted_differences", {}).get("robot", {}).get("source", config["robot"]))
        match = validate_actuator_domain_match(
            applied.get("actuator_domain_match", {}), source_robot=source_robot,
            target_robot=str(applied.get("actuator_domain_match", {}).get("target_robot", "")),
        )
        if applied.get("actuator_domain_match_sha256") != match["sha256"]:
            raise ValueError("applied actuator-domain match digest mismatch")
        common = match["common_envelope"]
        action_scale = _actuator_vector(common["action_scale"], "common.action_scale")
        if len({float(value) for value in action_scale}) != 1:
            raise ValueError("MJX policy_action_scale is scalar; approved match must declare one common action scale")
        config["policy_action_scale"] = float(action_scale[0])
        if not math.isclose(controller.policy_action_scale, float(action_scale[0]), rel_tol=0.0, abs_tol=1e-12):
            controller = replace(controller, policy_action_scale=float(action_scale[0]))
    elif mode != "native_actuator_bundle_descriptive":
        raise ValueError("applied environment has an unsupported actuator mode")
    randomization = DomainRandomizationConfig(**config.pop("domain_randomization"))
    randomization.validate()
    command = VelocityCommandRange(
        forward_min=float(config.pop("forward_min")),
        forward_max=float(config.pop("forward_max")),
        lateral_max=float(config.pop("lateral_max")),
        yaw_rate_max=float(config.pop("yaw_rate_max")),
        zero_command_probability=float(config.pop("zero_command_probability")),
        command_mode_weights=tuple(config.pop("command_mode_weights")),
    )
    challenge_layout_payload = config.get("challenge_layout")
    if challenge_layout_payload is not None:
        from holo.course.layouts import layout_from_payload

        config["challenge_layout"] = layout_from_payload(challenge_layout_payload)
    config["gait_commands"] = tuple(config["gait_commands"])
    config["command_range"] = command
    config["reward_config"] = reward
    config["contact_estimator"] = contact
    return MJXVelocityConfig(**config), randomization, controller


def build_mjx_environment(applied: Mapping[str, object]):
    """Materialize the shared gait-command / cross-body MJX environment."""

    config, randomization, controller = materialize_mjx_config(applied)
    if randomization.enabled:
        raise ValueError(
            "fixed gait/cross-body evaluation cannot faithfully sample source randomization"
        )
    from holo.sim.mjx_velocity_env import MJXVelocityTrackingEnv

    env = MJXVelocityTrackingEnv(config)
    if applied.get("cross_body_actuator_mode") == "gain_force_matched_control":
        # Overwrite the per-joint physical fields after the robot XML and its
        # default hardware-envelope setup. Force range, stiffness, damping, and
        # control range are written per actuator, not as a scalar gain.
        import jax.numpy as jnp

        common = applied["actuator_domain_match"]["common_envelope"]
        ids = jnp.asarray(env._actuator_ids)
        force = jnp.asarray(common["forcerange_nm"], dtype=env.sys.actuator_forcerange.dtype)
        gain = jnp.asarray(common["kp_nm_per_rad"], dtype=env.sys.actuator_gainprm.dtype)
        damping = jnp.asarray(common["kd_nm_s_per_rad"], dtype=env.sys.actuator_biasprm.dtype)
        control = jnp.asarray(common["controller_limits"].get("ctrl_range", common["forcerange_nm"]), dtype=env.sys.actuator.ctrl_range.dtype)
        if tuple(control.shape) != (12, 2):
            raise ValueError("approved actuator-domain controller_limits.ctrl_range must be 12x2")
        env.sys = env.sys.tree_replace({
            "actuator_forcerange": env.sys.actuator_forcerange.at[ids].set(force),
            "actuator_gainprm": env.sys.actuator_gainprm.at[ids, 0].set(gain),
            "actuator_biasprm": env.sys.actuator_biasprm.at[ids, 2].set(-damping),
            "actuator.ctrl_range": env.sys.actuator.ctrl_range.at[ids].set(control),
        })
    # The serialized controller is morphology-specific. It is authoritative on
    # the source body and whenever the filter is active; an inactive target-body
    # controller is reconstructed from that body's declared actuator limits.
    source_robot = applied.get("permitted_differences", {}).get("robot") is None
    if (source_robot or config.deployment_controller_enabled) and (
        env._deployment_controller.digest() != controller.digest()
    ):
        raise ValueError("materialized MJX controller differs from source binding")
    return env


__all__ = [
    "APPLIED_ENVIRONMENT_VERSION", "ENVIRONMENT_FIELDS",
    "GAIT_EVALUATION_CONTRACT_VERSION", "GAIT_PROTOCOL_VERSION",
    "POLICY_NETWORK_CONTRACT_VERSION", "policy_network_contract", "validate_policy_network_binding",
    "CROSS_BODY_ACTUATOR_MODES", "NATIVE_ACTUATOR_CLAIM_SCOPE",
    "applied_environment", "bind_policy_observation_identity",
    "bound_mjx_environment", "build_mjx_environment", "canonical_digest",
    "matched_policy_observation_contract", "policy_observation_contract",
    "materialize_mjx_config", "mjx_evaluation_environment",
    "source_evaluation_contract", "validate_contract",
    "validate_matched_policy_observation_contract",
]
