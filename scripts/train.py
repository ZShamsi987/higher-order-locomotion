#!/usr/bin/env python3
"""Train or evaluate velocity and primitive locomotion policies in MJX.

This is the shared GPU entry point for Go1 experiments, cold-start Go2 training,
fixed-checkpoint evaluations, transfer checks, and primitive rendering. All modes
share one environment and configuration path so policy, observation, and actuator
contracts are recorded explicitly in every summary.
"""

# Every baseline, cold run, continuation, fixed evaluation, and GIF uses this entry
# point, so comparisons share environment and rollout code.
# Direct cold-start runs require random weights, a structured graph policy, no gait
# prior, and no phase clock; continuations must prove a cold parent.
# Cold runs default to a reward clip ceiling of 20 because a ceiling of 10 clips away
# the lower-priority height and safety gradients once walking earns a large reward.

from __future__ import annotations

from collections.abc import Mapping
import argparse
from dataclasses import replace
from dataclasses import asdict
import hashlib
from importlib import metadata
import json
import math
import os
import pickle
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from holo.eval.primitive_acceptance import evaluate_primitive_sweep
from holo.eval.gait_contract import (
    canonical_digest,
    mjx_evaluation_environment,
    policy_network_contract,
)
from holo.eval.scenario_environment import (
    SCENARIO_PATCHES,
    bind_scenario_environment,
    materialize_scenario_mjx_config,
)
from holo.encoders.rhmp_contract import (
    RHMP_COCHAIN_FRAME_CONTRACT,
    RHMP_EPSILON,
    RHMP_METRIC_CONTRACT,
)
from holo.deployment.controller import DeploymentControllerSpec
from holo.deployment.observation_contract import digest as observation_contract_digest, observation_contract
from holo.provenance import require_content_addressed_promotable, require_not_quarantined
from holo.policies.gait_command import (
    COMMANDABLE_GAITS,
    CONTROLLED_GAITS,
    GAIT_MATCH_SCALE,
    command_from_gait,
)
from holo.course.contract import (
    EXTEROCEPTION_CONTRACT_VERSION,
    challenge_contract,
)
from holo.course.metrics import aligned_post_step_trace
from holo.policies.joint_type_policy import JOINT_NAMES
from holo.paths import robot_asset_tree_sha256
from holo.sim.domain_randomization import (
    DomainRandomizationConfig,
    make_domain_randomization_fn,
)
from holo.sim.mjx_velocity_env import (
    MJXVelocityConfig,
    MJXVelocityTrackingEnv,
    course_collision_contact_mask,
)
from holo.sim.imu import SPECIFIC_FORCE_CONTRACT
from holo.sim.terrain import (
    MIXED_TERRAIN_MEMBER_PROFILES,
    MIXED_TERRAIN_PROFILE,
    TERRAIN_PROFILES,
)
from holo.sim.payload import PAYLOAD_PLACEMENTS
from holo.tasks.primitive_velocity import PRIMITIVE_NAMES, primitive_command
from holo.tasks.velocity import (
    DEFAULT_REWARD_CONFIG,
    GAIT_FREQUENCY_HZ,
    VelocityCommandRange,
)
from holo.tasks.reward_profiles import (
    CHALLENGE_REWARD_OVERRIDES,
    CHALLENGE_REWARD_PROFILE,
    FULL_REWARD_PROFILE,
    SIMPLE_REWARD_PROFILE,
    SUPPORTED_REWARD_PROFILES,
    reward_spec_and_digest,
    validate_reward_binding,
)
from holo.rl.training_utils import (
    full_state_training_wrap,
    plan_exact_brax_curriculum,
)


BASE_STRUCTURED_BASELINES = (
    "joint_mlp",
    "joint_mlp_unshared",
    "gnn_shared",
    "gnn_unshared",
    "attention_shared",
    "attention_unshared",
    "body_transformer_shared",
    "body_transformer_unshared",
    "hodge_shared",
    "hodge_unshared",
    "hodge_filled_shared",
    "hodge_no_faces_shared",
    "hodge_zero_b2_shared",
    # Symmetry ablation: the same signed physical group action is crossed with
    # four encoder families. The wrong-group arms hold orbit size and constraint
    # density fixed but substitute a non-physical cyclic leg action.
    "eq_joint_mlp_shared",
    "eq_gnn_shared",
    "eq_attention_shared",
    "eq_hodge_shared",
    "wrong_group_joint_mlp_shared",
    "wrong_group_gnn_shared",
    "wrong_group_attention_shared",
    "wrong_group_hodge_shared",
    # Head-sharing factor for the C2 turning tier. Group projection is identical;
    # only the pre-projection actor heads are shared or unshared.
    "eq_joint_mlp_unshared",
    "eq_gnn_unshared",
    "eq_hodge_unshared",
    "wrong_group_joint_mlp_unshared",
    "wrong_group_gnn_unshared",
    "wrong_group_hodge_unshared",
)
EXTENDED_STRUCTURED_BASELINES = (
    # Paper arms with a learned SPD cell metric (diagonal or rank-8) in the Hodge
    # message passing.
    "rhmp_diag_shared",
    "rhmp_rank8_shared",
    "eq_rhmp_diag_shared",
    "wrong_group_rhmp_diag_shared",
)
STRUCTURED_BASELINES = BASE_STRUCTURED_BASELINES + EXTENDED_STRUCTURED_BASELINES

JOINT_TYPE_GROUPS = {
    "HAA": (0, 3, 6, 9),
    "HFE": (1, 4, 7, 10),
    "KFE": (2, 5, 8, 11),
}


def ensure_brax_jax_compatibility() -> None:
    """Patch small JAX API removals that Brax 0.14 still calls.

    Brax 0.14.2 still uses ``jax.device_put_replicated``. JAX 0.10 removed that
    helper, but Brax only needs a leading device axis for the single-RTX-3070
    case here. This shim keeps the environment reproducible with current JAX
    wheels while preserving the old shape contract that Brax's ``_unpmap``
    expects.
    """

    import jax
    import jax.numpy as jnp

    if hasattr(jax, "device_put_replicated"):
        return

    def device_put_replicated(tree, devices):
        number_of_devices = len(devices)

        def replicate_leaf(leaf):
            array = jnp.asarray(leaf)
            replicated = jnp.broadcast_to(array, (number_of_devices,) + array.shape)
            return jax.device_put(replicated, devices[0])

        return jax.tree_util.tree_map(replicate_leaf, tree)

    jax.device_put_replicated = device_put_replicated  # type: ignore[attr-defined]


def _as_float(value: Any) -> float | None:
    try:
        array = np.asarray(value)
        if array.shape == ():
            number = float(array)
            return number if np.isfinite(number) else None
    except Exception:
        return None
    return None


def _jsonable_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in metrics.items():
        converted = _as_float(value)
        if converted is not None:
            out[key] = converted
    return out


def _strict_json(payload: Any, *, indent: int | None = None, sort_keys: bool = False) -> str:
    """Serialize numerical evidence as standards-compliant JSON.

    Failed rollouts can produce non-finite simulator diagnostics. JSON has no
    NaN/Infinity literals, so preserve those unavailable measurements as null
    instead of writing files that strict readers reject.
    """

    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {str(key): sanitize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [sanitize(item) for item in value]
        if isinstance(value, np.ndarray) or hasattr(value, "__array__"):
            array = np.asarray(value)
            return sanitize(array.item() if array.ndim == 0 else array.tolist())
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    return json.dumps(sanitize(payload), indent=indent, sort_keys=sort_keys, allow_nan=False)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Publish one complete artifact or leave the previous artifact intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass


def _atomic_write_text(path: Path, payload: str) -> None:
    _atomic_write_bytes(path, payload.encode("utf-8"))


def _atomic_pickle_dump(path: Path, payload: object) -> None:
    _atomic_write_bytes(path, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def contact_measurement_source() -> dict[str, object]:
    """Return the immutable provenance for policy-facing contact estimates."""
    return {
        "version": "mjx_penetration_support_proxy_v2",
        "normal_stiffness_n_per_m": 10000.0,
        "support_geometry_classes": [
            "terrain_or_floor",
            "designated_rigid_low_step_over_bar",
        ],
        "semantics": (
            "foot-versus-designated-support penetration proxy; non-foot or "
            "non-support obstacle contact is collision, not support; not measured force"
        ),
    }


def sha256_file(path: Path) -> str:
    """Hash an exact checkpoint file for continuation lineage checks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_CHECKPOINT_TRAINING_FIELDS = (
    "task", "robot", "baseline", "seed", "num_timesteps",
    "observed_num_timesteps", "num_envs",
    "episode_seconds", "forward_min", "forward_max", "lateral_max",
    "yaw_rate_max", "zero_command_probability", "training_config",
    "domain_randomization", "yaw_tracking_weight", "yaw_progress_weight",
    "yaw_rate_penalty_weight", "foot_slip_penalty_weight",
    "foot_clearance_weight", "target_foot_clearance_m",
    "clearance_minimum_support_feet",
    "support_quality_weight", "synchronized_contact_penalty_weight",
    "upright_weight", "body_angular_velocity_penalty_weight",
    "actuator_saturation_penalty_weight", "height_weight",
    "linear_tracking_weight", "forward_progress_weight",
    "vertical_velocity_penalty_weight", "use_gait_prior", "use_phase_clock",
    "phase_clock_observed",
    "gait_prior_thigh_amplitude", "gait_prior_calf_amplitude",
    "gait_prior_frequency_hz",
    "gait_prior_amplitude_scale",
    "include_angular_velocity", "include_linear_acceleration",
    "include_contacts", "observation_history_steps", "policy_action_scale",
    "command_mode_weights", "exteroception_mode",
    "exteroception_range_noise_std_m", "exteroception_dropout_probability",
    "specific_force_contract",
    "deployment_controller_enabled", "deployment_controller",
    "deployment_controller_hash",
    "contact_estimator", "contact_estimator_hash",
    "observation_noise_std", "observation_noise_std_range",
    "contact_dropout_probability", "action_latency_steps",
    "action_latency_range_steps", "motor_strength_scale",
    "actuator_gain_scale", "friction_scale", "mass_scale",
    "added_payload_kg", "payload_placement", "slope_degrees", "contact_time_constant",
    "contact_damping_ratio", "terrain_height_contract",
    "terrain_profile", "terrain_seed", "terrain_profile_contract",
    "terrain_profile_payload", "terrain_profile_sha256",
    "rhmp_metric_parameterization", "rhmp_metric_rank",
    "rhmp_metric_contract", "rhmp_cochain_frame_contract",
    "rhmp_metric_epsilon",
    "reward_clip_max",
    "eq_hodge_normalizer",
    "hardware_torque_limits_nm",
    "reward_profile", "reward_spec", "reward_spec_sha256",
    "contract_sha256", "challenge_layout_sha256", "training_curriculum",
    "policy_observation_contract_sha256",
    "capacity_map_sha256", "expected_policy_parameter_count",
    "policy_parameter_count",
    "course_attempt_id", "course_budget_sha256", "course_wave_plan",
    "course_wave_plan_sha256", "course_wave_index", "slurm_job_id",
    "slurm_array_job_id", "slurm_array_task_id", "scheduled_gpu_constraint",
    "reviewed_gpu_model", "runtime_gpu_name",
    "runtime_environment_sha256",
)

_OPTIONAL_LEGACY_TRAINING_FIELDS = {
    "eq_hodge_normalizer", "hardware_torque_limits_nm",
    "reward_profile", "reward_spec", "reward_spec_sha256",
    # Recovery-objective overrides are absent from older hardware checkpoints.
    # New summaries always record every value.
    "support_quality_weight", "synchronized_contact_penalty_weight",
    "upright_weight", "body_angular_velocity_penalty_weight",
    # These fields are absent from checkpoints that predate terrain support.
    # Their absence is treated as legacy metadata; every new run records them.
    "terrain_profile", "terrain_seed", "terrain_profile_contract",
    "terrain_profile_payload", "terrain_profile_sha256",
    "rhmp_metric_parameterization", "rhmp_metric_rank",
    "rhmp_metric_contract", "rhmp_cochain_frame_contract",
    "rhmp_metric_epsilon",
    "command_mode_weights", "exteroception_mode",
    "exteroception_range_noise_std_m", "exteroception_dropout_probability",
    "observed_num_timesteps", "contract_sha256", "challenge_layout_sha256",
    "training_curriculum", "policy_observation_contract_sha256",
    "capacity_map_sha256", "expected_policy_parameter_count",
    "policy_parameter_count",
    "course_attempt_id", "course_budget_sha256", "course_wave_plan",
    "course_wave_plan_sha256", "course_wave_index", "slurm_job_id",
    "slurm_array_job_id", "slurm_array_task_id", "scheduled_gpu_constraint",
    "reviewed_gpu_model", "runtime_gpu_name",
    "runtime_environment_sha256",
    "payload_placement",
}


def terrain_evidence(env: MJXVelocityTrackingEnv) -> dict[str, object]:
    """Content-address the exact procedural terrain compiled into MJX."""
    evidence = {
        "terrain_height_contract": env._terrain_height_contract,
        "terrain_profile": env._applied_terrain.profile.name,
        "terrain_seed": env._applied_terrain.seed,
        "terrain_profile_contract": env._applied_terrain.payload()["contract"],
        "terrain_profile_payload": env._applied_terrain.payload(),
        "terrain_profile_sha256": env._applied_terrain.digest,
    }
    bank = env.terrain_bank
    if bank is not None:
        # A mixed run resamples terrain every episode, so the single compiled
        # profile above is only the bank's structure donor and must never be
        # read as the treatment.  Overwrite the scalar profile fields with the
        # bank identity and bind every member's terrain hash.
        evidence.update(
            {
                "terrain_profile": MIXED_TERRAIN_PROFILE,
                "terrain_profile_contract": bank.payload()["contract"],
                "terrain_profile_sha256": bank.digest,
                "terrain_bank_payload": bank.payload(),
                "terrain_bank_sha256": bank.digest,
                "terrain_bank_members": list(bank.profile_names),
            }
        )
    return evidence


def rhmp_evidence(baseline: str) -> dict[str, object]:
    """Bind the paper-specific architectural choices into every summary."""
    if baseline in {
        "rhmp_diag_shared",
        "eq_rhmp_diag_shared",
        "wrong_group_rhmp_diag_shared",
    }:
        rank: int | None = 0
        parameterization = "diagonal"
    elif baseline == "rhmp_rank8_shared":
        rank = 8
        parameterization = "diagonal_plus_low_rank_basis"
    else:
        rank = None
        parameterization = "not_applicable"
    return {
        "rhmp_metric_parameterization": parameterization,
        "rhmp_metric_rank": rank,
        "rhmp_metric_contract": (
            RHMP_METRIC_CONTRACT if rank is not None else "not_applicable"
        ),
        "rhmp_cochain_frame_contract": (
            RHMP_COCHAIN_FRAME_CONTRACT if rank is not None else "not_applicable"
        ),
        "rhmp_metric_epsilon": RHMP_EPSILON if rank is not None else None,
    }


def checkpoint_training_contract(summary: Mapping[str, object]) -> dict[str, object]:
    """Build the matched-policy contract used by the C4 observability test.

    Observation mode is excluded because C4 changes only whether body velocity
    is privileged or masked. Every other training choice remains
    hash-bound, so an apparent observability gap cannot be a budget/config gap.
    """
    missing = [
        field for field in _CHECKPOINT_TRAINING_FIELDS
        if field not in summary and field not in _OPTIONAL_LEGACY_TRAINING_FIELDS
    ]
    if missing:
        raise ValueError(f"checkpoint summary lacks training-contract fields: {missing}")
    contract = {
        field: summary.get(
            field,
            "legacy_unrecorded"
            if field in _OPTIONAL_LEGACY_TRAINING_FIELDS
            else None,
        )
        for field in _CHECKPOINT_TRAINING_FIELDS
    }
    training = dict(contract["training_config"])
    training.pop("save_checkpoint", None)
    contract["training_config"] = training
    return contract


# Fixed world-view camera framing for the three-panel render. Closer than the
# whole-course fit so the robot is large enough to judge gait, and tilted toward
# top-down so lateral drift off the commanded heading is visible.
WORLD_CAMERA_ZOOM = 0.62
WORLD_CAMERA_ELEVATION_DEG = -42.0


def validate_render_only_evaluation_contract(
    evaluation_source: Mapping[str, object], args: argparse.Namespace
) -> None:
    """Reject evaluation settings that change a checkpoint-bound input contract."""
    expected_contract = {
        "observation_mode": args.observation_mode,
        "include_angular_velocity": args.include_angular_velocity,
        "include_linear_acceleration": args.include_linear_acceleration,
        "include_contacts": args.include_contacts,
        "observation_history_steps": args.observation_history_steps,
        "use_gait_prior": not args.no_gait_prior,
        "use_phase_clock": not args.no_phase_clock,
        "phase_clock_observed": not (
            args.no_phase_clock or args.hide_phase_clock_from_policy
        ),
        "policy_action_scale": args.policy_action_scale,
        "deployment_controller_enabled": args.deployment_controller,
    }
    if hasattr(args, "exteroception_mode"):
        expected_contract.update(
            {
                "exteroception_mode": args.exteroception_mode,
                "exteroception_range_noise_std_m": args.exteroception_range_noise_std,
                "exteroception_dropout_probability": args.exteroception_dropout_probability,
            }
        )
    legacy_defaults = {
        "exteroception_mode": "blind",
        "exteroception_range_noise_std_m": 0.015,
        "exteroception_dropout_probability": 0.05,
    }
    for field, value in expected_contract.items():
        if (
            field == "observation_mode"
            and args.allow_privileged_observation_evaluation
            and evaluation_source.get(field) == "real"
            and value == "full"
        ):
            continue
        if evaluation_source.get(field, legacy_defaults.get(field)) != value:
            raise ValueError(f"evaluation changed checkpoint contract field {field}")


def contract_digest(contract: Mapping[str, object]) -> str:
    return hashlib.sha256(_strict_json(contract, sort_keys=True).encode()).hexdigest()


def trainable_parameter_count(params: object) -> int:
    """Count policy/value leaves while excluding running-normalization state."""
    import jax

    trainable = params[1:] if isinstance(params, tuple) and len(params) == 3 else params
    return int(
        sum(np.prod(np.asarray(leaf).shape) for leaf in jax.tree_util.tree_leaves(trainable))
    )


def policy_parameter_count(params: object) -> int:
    """Count policy leaves only, for crossed-arm capacity matching."""
    import jax

    policy = params[1] if isinstance(params, tuple) and len(params) == 3 else params
    return int(
        sum(np.prod(np.asarray(leaf).shape) for leaf in jax.tree_util.tree_leaves(policy))
    )


def validate_finite_training_outputs(
    params: object, metrics: Mapping[str, object]
) -> None:
    """Fail before publishing a checkpoint if PPO numerically diverged."""
    import jax

    invalid_parameters = []
    for index, leaf in enumerate(jax.tree_util.tree_leaves(params)):
        array = np.asarray(leaf)
        if array.size == 0 or not np.issubdtype(array.dtype, np.number):
            invalid_parameters.append(index)
        elif not np.isfinite(array).all():
            invalid_parameters.append(index)
    invalid_metrics = []
    for name, value in metrics.items():
        try:
            array = np.asarray(value)
            finite = array.size > 0 and np.issubdtype(array.dtype, np.number) and np.isfinite(array).all()
        except (TypeError, ValueError):
            finite = False
        if not finite:
            invalid_metrics.append(str(name))
    if invalid_parameters or invalid_metrics:
        raise FloatingPointError(
            "PPO training produced non-finite/invalid outputs; refusing to publish "
            f"checkpoint (parameter leaves={invalid_parameters}, "
            f"metrics={invalid_metrics})"
        )


def _is_generated_artifact_path(relative: str) -> bool:
    """Keep numerical outputs out of clean-source lineage decisions."""
    normalized = relative.replace("\\", "/")
    return (
        "/outputs/" in normalized
        or normalized.startswith(
            ("runs/", "outputs/", "logs/", "tmp/", ".venv/", "third_party/", "docs/", "paper/")
        )
    )


def code_provenance() -> dict[str, object]:
    """Record the exact repository state without treating mtime as lineage."""
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status_rows = subprocess.run(
            ["git", "status", "--porcelain=v1", "--untracked-files=all"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        dirty = any(
            not _is_generated_artifact_path(
                row[3:].split(" -> ", 1)[-1].strip('"')
            )
            for row in status_rows
        )
        tracked = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard", "-z"],
            cwd=root,
            check=True,
            capture_output=True,
        ).stdout.split(b"\0")
        tree_digest = hashlib.sha256()
        for encoded in sorted(path for path in tracked if path):
            relative = encoded.decode()
            if _is_generated_artifact_path(relative):
                continue
            path = root / relative
            if path.is_file():
                tree_digest.update(encoded + b"\0" + hashlib.sha256(path.read_bytes()).digest())
        source_tree_sha256 = tree_digest.hexdigest()
    except (OSError, subprocess.CalledProcessError):
        commit, dirty, source_tree_sha256 = "UNKNOWN", True, "UNKNOWN"
    return {
        "code_commit": commit,
        "code_dirty": dirty,
        "source_tree_sha256": source_tree_sha256,
    }


def course_scheduler_provenance() -> dict[str, object]:
    """Bind a course artifact to its attempt id and scheduler allocation."""
    attempt = os.environ.get("COURSE_ATTEMPT_ID")
    fields = {
        "course_attempt_id": attempt,
        "course_budget_sha256": os.environ.get("COURSE_BUDGET_SHA256"),
        "course_wave_plan": os.environ.get("COURSE_WAVE_PLAN"),
        "course_wave_plan_sha256": os.environ.get("COURSE_WAVE_PLAN_SHA256"),
        "course_wave_index": os.environ.get("COURSE_WAVE_INDEX"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "scheduled_gpu_constraint": os.environ.get("COURSE_GPU_CONSTRAINT"),
        "reviewed_gpu_model": os.environ.get("COURSE_GPU_MODEL"),
        "runtime_gpu_name": os.environ.get("COURSE_RUNTIME_GPU_NAME"),
        "runtime_environment_sha256": os.environ.get(
            "COURSE_RUNTIME_ENVIRONMENT_SHA256"
        ),
    }
    if attempt is None:
        return fields
    missing = [key for key, value in fields.items() if value in (None, "")]
    if missing:
        raise RuntimeError(f"course scheduler provenance is incomplete: {missing}")
    for key in ("course_wave_index", "slurm_array_task_id"):
        value = str(fields[key])
        if not value.isdigit():
            raise RuntimeError(f"course scheduler provenance {key} is not integral")
        fields[key] = int(value)
    return fields


def save_history_plot(history: list[dict[str, float]], path: Path) -> None:
    if not history:
        return
    steps = [row["step"] for row in history]
    preferred = [
        "eval/episode_reward",
        "eval/episode_forward_velocity",
        "eval/episode_linear_tracking_error",
        "eval/episode_terminated_by_fall",
    ]
    keys = [key for key in preferred if key in history[-1]]
    if not keys:
        keys = [
            key
            for key in history[-1]
            if key != "step" and key.startswith(("eval/", "training/"))
        ][:4]
    if not keys:
        return
    figure, axes = plt.subplots(len(keys), 1, figsize=(10, 3.0 * len(keys)), sharex=True)
    if len(keys) == 1:
        axes = [axes]
    for axis, key in zip(axes, keys):
        axis.plot(steps, [row.get(key, np.nan) for row in history], marker="o")
        axis.set_ylabel(key)
        axis.grid(alpha=0.25)
    axes[-1].set_xlabel("environment steps")
    figure.suptitle("MJX PPO training")
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _pairwise_adjacency_numpy() -> np.ndarray:
    from holo.morphology.morphology_graph import (
        MorphologyGraph,
        MorphologyGraphConfig,
    )
    node_names = ("trunk", *JOINT_NAMES)
    node_name_to_index = {name: index for index, name in enumerate(node_names)}
    graph = MorphologyGraph(
        MorphologyGraphConfig(
            include_links=False,
            include_feet=False,
            include_fore_aft_symmetry=False,
        )
    )
    adjacency = np.zeros((len(node_names), len(node_names)), dtype=np.float32)
    for source, target in graph.actuated_joint_subgraph().edges:
        source_index = node_name_to_index[source]
        target_index = node_name_to_index[target]
        adjacency[source_index, target_index] = 1.0
        adjacency[target_index, source_index] = 1.0
    degrees = adjacency.sum(axis=1)
    if np.any(degrees == 0):
        raise ValueError("pairwise adjacency contains isolated nodes")
    inverse_sqrt_degrees = 1.0 / np.sqrt(degrees)
    return inverse_sqrt_degrees[:, None] * adjacency * inverse_sqrt_degrees[None, :]


def _hodge_complex_numpy(*, fill_gait_cycle: bool = False) -> dict[str, np.ndarray]:
    from holo.morphology.policy_complex import (
        build_policy_morphology_complex,
        foot_node_indices,
        joint_node_indices,
    )
    from holo.policies.joint_type_policy import JOINT_TYPES

    complex_ = build_policy_morphology_complex(
        homology_aware=True,
        fill_gait_cycle=fill_gait_cycle,
    )
    node_type_ids = np.zeros((complex_.incidence_b1().shape[0],), dtype=np.int32)
    joint_type_to_id = {"HAA": 1, "HFE": 2, "KFE": 3}
    for policy_index, joint_type in enumerate(JOINT_TYPES):
        node_type_ids[joint_node_indices()[policy_index]] = joint_type_to_id[
            joint_type
        ]
    for foot_index in foot_node_indices():
        node_type_ids[foot_index] = 4
    return {
        "b1": np.asarray(complex_.incidence_b1(), dtype=np.float32),
        "b2": np.asarray(complex_.incidence_b2(), dtype=np.float32),
        "joint_indices": np.asarray(joint_node_indices(), dtype=np.int32),
        "foot_indices": np.asarray(foot_node_indices(), dtype=np.int32),
        "node_type_ids": node_type_ids,
    }


def _rhmp_cell_invariants_numpy(
    b1: np.ndarray, b2: np.ndarray
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Build O(C)-safe neighbor aggregators and combinatorial geometry."""
    unsigned_b1 = np.abs(np.asarray(b1, dtype=np.float32))
    unsigned_b2 = np.abs(np.asarray(b2, dtype=np.float32))
    candidates = (
        unsigned_b1 @ unsigned_b1.T,
        unsigned_b1.T @ unsigned_b1 + unsigned_b2 @ unsigned_b2.T,
        unsigned_b2.T @ unsigned_b2,
    )
    boundary_sizes = (
        unsigned_b1.sum(1),
        unsigned_b1.sum(0) + unsigned_b2.sum(1),
        unsigned_b2.sum(0),
    )
    adjacencies: list[np.ndarray] = []
    geometries: list[np.ndarray] = []
    for rank, (candidate, boundary_size) in enumerate(
        zip(candidates, boundary_sizes, strict=True)
    ):
        adjacency = (candidate > 0).astype(np.float32)
        np.fill_diagonal(adjacency, 0.0)
        neighbor_count = adjacency.sum(1)
        adjacency = adjacency / np.maximum(neighbor_count[:, None], 1.0)
        normalized_degree = neighbor_count / max(float(neighbor_count.max()), 1.0)
        normalized_boundary = boundary_size / max(float(boundary_size.max()), 1.0)
        geometry = np.column_stack(
            (
                normalized_degree,
                normalized_boundary,
                np.full_like(normalized_degree, float(rank) / 2.0),
            )
        ).astype(np.float32)
        adjacencies.append(adjacency)
        geometries.append(geometry)
    return tuple(adjacencies), tuple(geometries)


def make_structured_ppo_networks(
    observation_size: int | Sequence[int],
    action_size: int,
    preprocess_observations_fn: Callable,
    *,
    baseline: str,
    hidden_dimension: int,
    embedding_dimension: int,
    number_of_layers: int,
    value_hidden_layers: Sequence[int],
    init_noise_std: float,
    frame_observation_dimension: int | None = None,
):
    import jax
    import jax.numpy as jnp
    from flax import linen as nn

    from brax.training import distribution
    from brax.training import networks as brax_networks
    from brax.training.agents.ppo import networks as ppo_networks

    flat_observation_size = (
        int(np.prod(observation_size))
        if isinstance(observation_size, Sequence)
        else int(observation_size)
    )
    observation_dimension = flat_observation_size // action_size
    if observation_dimension * action_size != flat_observation_size:
        raise ValueError(
            "structured baselines expect joint-major observations, "
            f"got {observation_size}"
        )
    exteroception_per_frame = (
        frame_observation_dimension - 21
        if frame_observation_dimension in {32, 47}
        else 0
    )
    if exteroception_per_frame and observation_dimension % int(frame_observation_dimension) != 0:
        raise ValueError("sighted observations must contain complete course frames")
    if exteroception_per_frame:
        history_steps_for_routing = observation_dimension // int(frame_observation_dimension)
        exteroception_feature_indices = np.asarray(
            [
                frame * int(frame_observation_dimension) + column
                for frame in range(history_steps_for_routing)
                for column in range(21, int(frame_observation_dimension))
            ],
            dtype=np.int32,
        )
        core_feature_indices = np.asarray(
            [
                frame * int(frame_observation_dimension) + column
                for frame in range(history_steps_for_routing)
                for column in range(21)
            ],
            dtype=np.int32,
        )
    else:
        exteroception_feature_indices = np.empty((0,), dtype=np.int32)
        core_feature_indices = np.arange(observation_dimension, dtype=np.int32)

    adjacency = jnp.asarray(_pairwise_adjacency_numpy(), dtype=jnp.float32)
    complex_data = _hodge_complex_numpy(
        fill_gait_cycle=baseline == "hodge_filled_shared"
    )
    b1 = jnp.asarray(complex_data["b1"], dtype=jnp.float32)
    b2 = jnp.asarray(complex_data["b2"], dtype=jnp.float32)
    if baseline == "hodge_zero_b2_shared":
        # Face-incidence ablation: keep the same face modules and parameters but
        # remove only the edge-face incidence pathway.
        b2 = jnp.zeros_like(b2)
    joint_indices = jnp.asarray(complex_data["joint_indices"], dtype=jnp.int32)
    foot_indices = jnp.asarray(complex_data["foot_indices"], dtype=jnp.int32)
    node_type_ids = jnp.asarray(complex_data["node_type_ids"], dtype=jnp.int32)
    rhmp_adjacency_numpy, rhmp_geometry_numpy = _rhmp_cell_invariants_numpy(
        complex_data["b1"], complex_data["b2"]
    )
    rhmp_adjacency = tuple(
        jnp.asarray(value, dtype=jnp.float32) for value in rhmp_adjacency_numpy
    )
    rhmp_geometry = tuple(
        jnp.asarray(value, dtype=jnp.float32) for value in rhmp_geometry_numpy
    )
    type_groups = {
        name: jnp.asarray(indices, dtype=jnp.int32)
        for name, indices in JOINT_TYPE_GROUPS.items()
    }
    inverse_softplus_std = float(np.log(np.expm1(max(init_noise_std - 0.001, 1e-4))))
    physically_equivariant = baseline.startswith("eq_")
    wrong_group_control = baseline.startswith("wrong_group_")
    group_constrained = physically_equivariant or wrong_group_control
    if baseline.startswith(("joint_mlp", "eq_joint_mlp", "wrong_group_joint_mlp")):
        encoder_kind = "joint_mlp"
    elif baseline.startswith(("gnn", "eq_gnn", "wrong_group_gnn")):
        encoder_kind = "gnn"
    elif baseline.startswith(("attention", "body_transformer", "eq_attention", "wrong_group_attention")):
        encoder_kind = "attention"
    elif baseline.startswith(("rhmp", "eq_rhmp", "wrong_group_rhmp")):
        encoder_kind = "rhmp"
    elif baseline.startswith(("hodge", "eq_hodge", "wrong_group_hodge")):
        encoder_kind = "hodge"
    else:
        raise ValueError(f"unsupported structured baseline: {baseline}")
    use_hodge = encoder_kind in {"hodge", "rhmp"}
    use_rhmp = encoder_kind == "rhmp"
    rhmp_basis_rank = 8 if baseline == "rhmp_rank8_shared" else 0
    use_faces = use_hodge and baseline != "hodge_no_faces_shared"
    shared_actors = not baseline.endswith("_unshared")

    from holo.morphology.symmetry import QUADRUPED_SYMMETRIES, WRONG_CYCLIC_GROUP
    from holo.course.sensing import symmetry_exteroception_permutation
    from holo.policies.joint_type_policy import JOINT_TYPES, LEGS

    leg_index = {leg: index for index, leg in enumerate(LEGS)}
    symmetry_permutations: list[
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    ] = []
    symmetry_action = challenge_contract(
        height_scan=exteroception_per_frame == 26
    ).symmetry_action
    signed_shared_feature_indices = dict(
        symmetry_action.signed_shared_feature_indices
    )
    flipped_joint_types = {
        name: frozenset(joint_types)
        for name, joint_types in symmetry_action.flipped_joint_types
    }
    if group_constrained:
        if frame_observation_dimension not in {21, 32, 47}:
            raise ValueError(
                "signed physical eq_hodge requires the 21-column velocity frame "
                "or its 32/47-column course sighted extension; "
                "the same requirement applies to every symmetry physical-action arm; "
                "legacy permutation-only layouts cannot support symmetry"
            )
        if observation_dimension % frame_observation_dimension != 0:
            raise ValueError("observation history does not contain complete physical frames")
        history_steps = observation_dimension // frame_observation_dimension
    symmetry_group = WRONG_CYCLIC_GROUP if wrong_group_control else QUADRUPED_SYMMETRIES
    bound_leg_target_to_source = dict(
        symmetry_action.wrong_group_leg_target_to_source
        if wrong_group_control
        else symmetry_action.physical_leg_target_to_source
    )
    for operation in symmetry_group:
        runtime_source_to_target = np.asarray(
            [leg_index[operation.apply_foot(leg)] for leg in LEGS], dtype=np.int32
        )
        runtime_target_to_source = np.argsort(runtime_source_to_target).astype(np.int32)
        target_to_source = np.asarray(
            bound_leg_target_to_source[operation.name], dtype=np.int32
        )
        if not np.array_equal(target_to_source, runtime_target_to_source):
            raise ValueError(
                f"frozen symmetry action for {operation.name} differs from the "
                "runtime morphology action"
            )
        source_to_target = np.argsort(target_to_source).astype(np.int32)
        joint_source_to_target = np.concatenate(
            [np.arange(target * 3, target * 3 + 3) for target in source_to_target]
        ).astype(np.int32)
        joint_target_to_source = np.concatenate(
            [np.arange(source * 3, source * 3 + 3) for source in target_to_source]
        ).astype(np.int32)
        feature_signs = np.ones((action_size, observation_dimension), dtype=np.float32)
        feature_permutation = np.arange(observation_dimension, dtype=np.int32)
        action_signs = np.ones(action_size, dtype=np.float32)
        if physically_equivariant:
            frame_signs = np.ones(frame_observation_dimension, dtype=np.float32)
            frame_signs[list(signed_shared_feature_indices[operation.name])] = -1.0
            feature_signs *= np.tile(frame_signs, history_steps)[None, :]
            joint_coordinate_signs = np.asarray(
                [
                    -1.0 if joint_type in flipped_joint_types[operation.name] else 1.0
                    for joint_type in JOINT_TYPES
                ],
                dtype=np.float32,
            )
            proprioceptive_columns = np.asarray(
                [
                    frame_offset + column
                    for frame_offset in range(0, observation_dimension, frame_observation_dimension)
                    for column in (0, 1, 2)
                ],
                dtype=np.int32,
            )
            feature_signs[:, proprioceptive_columns] *= joint_coordinate_signs[:, None]
            action_signs = joint_coordinate_signs
        if group_constrained and exteroception_per_frame:
            sensor_permutation = symmetry_exteroception_permutation(
                operation.name,
                height_grid_enabled=exteroception_per_frame == 26,
                spec=challenge_contract(
                    height_scan=exteroception_per_frame == 26
                ).exteroception,
                wrong_group=wrong_group_control,
            )
            for frame in range(history_steps):
                offset = frame * int(frame_observation_dimension) + 21
                feature_permutation[
                    offset : offset + exteroception_per_frame
                ] = offset + sensor_permutation
        symmetry_permutations.append(
            (
                jnp.asarray(joint_target_to_source),
                jnp.asarray(joint_source_to_target),
                jnp.asarray(feature_signs),
                jnp.asarray(action_signs),
                jnp.asarray(feature_permutation),
            )
        )

    def symmetrize_group_normalizer(parameters):
        """Project running statistics onto the signed quadruped group action.

        The Reynolds actor is exact only if its affine observation normalizer
        commutes with the same action.  Means transform as signed features;
        standard deviations transform as magnitudes.  This function changes
        only the statistics passed to the equivariant policy, never their
        online state.
        """
        # Network-only callers, including the GPU smoke test, have no running
        # normalizer, so there are no affine statistics to project. Training and
        # evaluated checkpoints always supply them.
        if parameters is None:
            return None
        mean = jnp.asarray(parameters.mean)
        std = jnp.asarray(parameters.std)
        if mean.size != flat_observation_size or std.size != flat_observation_size:
            raise ValueError("group-constrained normalizer does not match the joint-major observation")
        mean_rows = mean.reshape((action_size, observation_dimension))
        std_rows = std.reshape((action_size, observation_dimension))
        transformed_means = []
        transformed_stds = []
        for target_to_source, _source_to_target, feature_signs, _action_signs, feature_permutation in symmetry_permutations:
            transformed_means.append(
                jnp.take(
                    jnp.take(mean_rows, target_to_source, axis=0),
                    feature_permutation,
                    axis=1,
                ) * feature_signs
            )
            transformed_stds.append(
                jnp.take(
                    jnp.take(std_rows, target_to_source, axis=0),
                    feature_permutation,
                    axis=1,
                )
            )
        symmetric_mean = jnp.mean(jnp.stack(transformed_means), axis=0).reshape(mean.shape)
        symmetric_std = jnp.mean(jnp.stack(transformed_stds), axis=0).reshape(std.shape)
        if hasattr(parameters, "replace"):
            return parameters.replace(mean=symmetric_mean, std=symmetric_std)
        if isinstance(parameters, Mapping):
            return {**parameters, "mean": symmetric_mean, "std": symmetric_std}
        raise TypeError("group-constrained normalizer parameters must expose mean and std")

    def apply_operator(operator, features):
        return jnp.einsum("ij,...jh->...ih", operator, features)

    class StructuredEncoder(nn.Module):
        @nn.compact
        def __call__(self, obs):
            joint_obs = jnp.reshape(obs, (*obs.shape[:-1], action_size, observation_dimension))
            routed_joint_obs = jnp.take(
                joint_obs,
                jnp.asarray(core_feature_indices),
                axis=-1,
            )
            exteroception = (
                jnp.take(
                    joint_obs[..., 0, :],
                    jnp.asarray(exteroception_feature_indices),
                    axis=-1,
                )
                if exteroception_per_frame
                else None
            )
            joint_features = nn.Dense(
                hidden_dimension,
                name="joint_input_projection",
            )(joint_obs if encoder_kind == "joint_mlp" else routed_joint_obs)
            joint_features = nn.silu(joint_features)
            if encoder_kind == "joint_mlp":
                features = joint_features
                for layer in range(max(1, number_of_layers)):
                    update = nn.Dense(
                        hidden_dimension,
                        name=f"joint_mlp_{layer}",
                    )(features)
                    features = nn.LayerNorm(name=f"joint_mlp_norm_{layer}")(
                        features + nn.silu(update)
                    )
                return nn.Dense(embedding_dimension, name="joint_output")(features)

            if encoder_kind == "gnn":
                trunk_token = self.param(
                    "trunk_token",
                    nn.initializers.normal(0.02),
                    (hidden_dimension,),
                )
                node_type_embedding = self.param(
                    "gnn_node_type_embedding",
                    nn.initializers.normal(0.02),
                    (4, hidden_dimension),
                )
                trunk_shape = (*joint_features.shape[:-2], 1, hidden_dimension)
                trunk_features = jnp.broadcast_to(trunk_token, trunk_shape)
                if exteroception is not None:
                    trunk_features = trunk_features + nn.Dense(
                        hidden_dimension, name="gnn_exteroception_trunk"
                    )(exteroception)[..., None, :]
                node_features = jnp.concatenate((trunk_features, joint_features), axis=-2)
                gnn_type_ids = jnp.asarray(
                    [0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3],
                    dtype=jnp.int32,
                )
                node_features = node_features + node_type_embedding[gnn_type_ids]
                for layer in range(max(1, number_of_layers)):
                    neighbor_features = apply_operator(adjacency, node_features)
                    update = nn.Dense(
                        hidden_dimension,
                        name=f"gnn_self_{layer}",
                    )(node_features) + nn.Dense(
                        hidden_dimension,
                        use_bias=False,
                        name=f"gnn_neighbor_{layer}",
                    )(neighbor_features)
                    node_features = nn.LayerNorm(name=f"gnn_norm_{layer}")(
                        node_features + nn.silu(update)
                    )
                return nn.Dense(embedding_dimension, name="gnn_output")(
                    node_features[..., 1:, :]
                )

            if encoder_kind == "attention":
                leg_embedding = self.param(
                    "attention_leg_embedding",
                    nn.initializers.normal(0.02),
                    (4, hidden_dimension),
                )
                type_embedding = self.param(
                    "attention_type_embedding",
                    nn.initializers.normal(0.02),
                    (3, hidden_dimension),
                )
                leg_ids = jnp.repeat(jnp.arange(4, dtype=jnp.int32), 3)
                type_ids = jnp.tile(jnp.arange(3, dtype=jnp.int32), 4)
                features = joint_features
                if not baseline.startswith("body_transformer"):
                    features = features + leg_embedding[leg_ids] + type_embedding[type_ids]
                joint_token_count = features.shape[-2]
                if exteroception is not None:
                    exteroception_tokens = nn.Dense(
                        hidden_dimension,
                        name="attention_exteroception_tokens",
                    )(exteroception[..., :, None])
                    features = jnp.concatenate((features, exteroception_tokens), axis=-2)
                number_of_heads = max(1, min(4, hidden_dimension // 16))
                for layer in range(max(1, number_of_layers)):
                    normalized = nn.LayerNorm(
                        name=f"attention_norm_{layer}"
                    )(features)
                    attended = nn.SelfAttention(
                        num_heads=number_of_heads,
                        qkv_features=hidden_dimension,
                        out_features=hidden_dimension,
                        dropout_rate=0.0,
                        name=f"attention_{layer}",
                    )(normalized)
                    features = features + attended
                    normalized = nn.LayerNorm(
                        name=f"attention_ffn_norm_{layer}"
                    )(features)
                    feed_forward = nn.Dense(
                        2 * hidden_dimension,
                        name=f"attention_ffn_in_{layer}",
                    )(normalized)
                    feed_forward = nn.gelu(feed_forward)
                    feed_forward = nn.Dense(
                        hidden_dimension,
                        name=f"attention_ffn_out_{layer}",
                    )(feed_forward)
                    features = features + feed_forward
                return nn.Dense(
                    embedding_dimension, name="attention_output"
                )(features[..., :joint_token_count, :])

            if not use_hodge:
                raise ValueError(f"unsupported structured baseline: {baseline}")

            trunk_token = self.param(
                "hodge_trunk_token",
                nn.initializers.normal(0.02),
                (hidden_dimension,),
            )
            foot_tokens = self.param(
                "hodge_foot_tokens",
                nn.initializers.normal(0.02),
                (len(JOINT_TYPE_GROUPS) + 1, hidden_dimension),
            )
            node_type_embedding = self.param(
                "hodge_node_type_embedding",
                nn.initializers.normal(0.02),
                (5, hidden_dimension),
            )
            node_shape = (*joint_features.shape[:-2], b1.shape[0], hidden_dimension)
            node_features = jnp.zeros(node_shape, dtype=joint_features.dtype)
            node_features = node_features.at[..., 0, :].set(trunk_token)
            node_features = node_features.at[..., joint_indices, :].set(joint_features)
            node_features = node_features.at[..., foot_indices, :].set(foot_tokens)
            if exteroception is not None:
                foot_exteroception = nn.Dense(
                    4 * hidden_dimension,
                    name="hodge_exteroception_foot_cells",
                )(exteroception).reshape(
                    (*exteroception.shape[:-1], 4, hidden_dimension)
                )
                node_features = node_features.at[..., foot_indices, :].add(
                    foot_exteroception
                )
            node_features = node_features + node_type_embedding[node_type_ids]
            edge_features = apply_operator(b1.T, node_features)
            face_features = apply_operator(b2.T, edge_features) if use_faces else None
            if face_features is not None and exteroception is not None:
                face_exteroception = nn.Dense(
                    int(b2.shape[1]) * hidden_dimension,
                    name="hodge_exteroception_limb_cells",
                )(exteroception).reshape(
                    (*exteroception.shape[:-1], int(b2.shape[1]), hidden_dimension)
                )
                face_features = face_features + face_exteroception
            if use_rhmp:
                if face_features is None:
                    raise ValueError("RHMP requires the full fixed policy complex")

                def apply_spd_metric(diagonal, basis, values):
                    result = diagonal[..., :, None] * values
                    if basis is not None:
                        projected = jnp.einsum(
                            "...nr,...nc->...rc", basis, values
                        )
                        result = result + jnp.einsum(
                            "...nr,...rc->...nc", basis, projected
                        )
                    return result

                features_by_degree = (node_features, edge_features, face_features)
                for layer in range(max(1, number_of_layers)):
                    metric_sets = {}
                    for metric_use in ("down", "up", "cross"):
                        # Match the paper's omitted boundary terms instead of
                        # allocating unused degree-2 down/degree-0 up metrics.
                        degrees = (
                            (0, 1)
                            if metric_use == "down"
                            else (1, 2)
                            if metric_use == "up"
                            else (0, 1, 2)
                        )
                        degree_metrics = {}
                        for degree in degrees:
                            values = features_by_degree[degree]
                            cell_geometry = jnp.broadcast_to(
                                rhmp_geometry[degree],
                                (*values.shape[:-2], *rhmp_geometry[degree].shape),
                            )
                            neighbor_values = apply_operator(
                                rhmp_adjacency[degree], values
                            )
                            channel_scale = max(int(values.shape[-1]), 1)
                            invariant_statistics = jnp.concatenate(
                                (
                                    jnp.sum(values * values, axis=-1, keepdims=True)
                                    / channel_scale,
                                    jnp.sum(
                                        values * neighbor_values,
                                        axis=-1,
                                        keepdims=True,
                                    )
                                    / channel_scale,
                                    cell_geometry,
                                ),
                                axis=-1,
                            )
                            predictor_hidden = nn.Dense(
                                16,
                                name=(
                                    f"rhmp_{metric_use}_metric_{degree}_in_{layer}"
                                ),
                            )(invariant_statistics)
                            prediction = nn.Dense(
                                1 + rhmp_basis_rank,
                                name=(
                                    f"rhmp_{metric_use}_metric_{degree}_out_{layer}"
                                ),
                            )(nn.silu(predictor_hidden))
                            diagonal = (
                                jax.nn.softplus(prediction[..., 0]) + RHMP_EPSILON
                            )
                            basis = None
                            if rhmp_basis_rank:
                                basis = prediction[..., 1:] / np.sqrt(
                                    max(int(values.shape[-2]), 1)
                                )
                            degree_metrics[degree] = (diagonal, basis)
                        metric_sets[metric_use] = degree_metrics

                    x0, x1, x2 = features_by_degree
                    down = metric_sets["down"]
                    up = metric_sets["up"]
                    cross = metric_sets["cross"]
                    self_messages = (
                        apply_operator(
                            b1,
                            apply_spd_metric(
                                *up[1], apply_operator(b1.T, x0)
                            ),
                        ),
                        apply_operator(
                            b1.T,
                            apply_spd_metric(
                                *down[0], apply_operator(b1, x1)
                            ),
                        )
                        + apply_operator(
                            b2,
                            apply_spd_metric(
                                *up[2], apply_operator(b2.T, x1)
                            ),
                        ),
                        apply_operator(
                            b2.T,
                            apply_spd_metric(
                                *down[1], apply_operator(b2, x2)
                            ),
                        ),
                    )
                    cross_messages = (
                        apply_operator(b1, apply_spd_metric(*cross[1], x1)),
                        apply_operator(b1.T, apply_spd_metric(*cross[0], x0))
                        + apply_operator(b2, apply_spd_metric(*cross[2], x2)),
                        apply_operator(b2.T, apply_spd_metric(*cross[1], x1)),
                    )
                    alpha_logits = self.param(
                        f"rhmp_self_mix_logits_{layer}",
                        nn.initializers.zeros,
                        (3,),
                    )
                    updated = []
                    for degree, (values, self_message, cross_message) in enumerate(
                        zip(
                            features_by_degree,
                            self_messages,
                            cross_messages,
                            strict=True,
                        )
                    ):
                        alpha = jax.nn.sigmoid(alpha_logits[degree])
                        message = alpha * self_message + (1.0 - alpha) * cross_message
                        message_norm = jnp.sqrt(
                            jnp.mean(message * message, axis=-1, keepdims=True)
                            + 1e-12
                        )
                        gate_hidden = nn.Dense(
                            16, name=f"rhmp_norm_gate_{degree}_in_{layer}"
                        )(message_norm)
                        gate = jax.nn.sigmoid(
                            nn.Dense(
                                1,
                                name=f"rhmp_norm_gate_{degree}_out_{layer}",
                            )(nn.silu(gate_hidden))
                        )
                        gated = gate * message
                        normalized = gated * jax.lax.rsqrt(
                            jnp.mean(gated * gated, axis=-1, keepdims=True)
                            + RHMP_EPSILON
                        )
                        updated.append(values + normalized)
                    features_by_degree = tuple(updated)
                node_features, edge_features, face_features = features_by_degree
                return nn.Dense(embedding_dimension, name="rhmp_output")(
                    node_features[..., joint_indices, :]
                )

            for layer in range(max(1, number_of_layers)):
                if use_faces and face_features is not None:
                    face_message = apply_operator(b2.T, edge_features)
                    face_update = nn.Dense(
                        hidden_dimension,
                        name=f"hodge_face_self_{layer}",
                    )(face_features) + nn.Dense(
                        hidden_dimension,
                        use_bias=False,
                        name=f"hodge_face_from_edge_{layer}",
                    )(face_message)
                    face_features = nn.LayerNorm(name=f"hodge_face_norm_{layer}")(
                        face_features + nn.silu(face_update)
                    )

                node_message = apply_operator(b1.T, node_features)
                edge_update = nn.Dense(
                    hidden_dimension,
                    name=f"hodge_edge_self_{layer}",
                )(edge_features) + nn.Dense(
                    hidden_dimension,
                    use_bias=False,
                    name=f"hodge_edge_from_node_{layer}",
                )(node_message)
                if use_faces and face_features is not None:
                    face_to_edge = apply_operator(b2, face_features)
                    edge_update = edge_update + nn.Dense(
                        hidden_dimension,
                        use_bias=False,
                        name=f"hodge_edge_from_face_{layer}",
                    )(face_to_edge)
                edge_features = nn.LayerNorm(name=f"hodge_edge_norm_{layer}")(
                    edge_features + nn.silu(edge_update)
                )

                edge_to_node = apply_operator(b1, edge_features)
                node_update = nn.Dense(
                    hidden_dimension,
                    name=f"hodge_node_self_{layer}",
                )(node_features) + nn.Dense(
                    hidden_dimension,
                    use_bias=False,
                    name=f"hodge_node_from_edge_{layer}",
                )(edge_to_node)
                node_features = nn.LayerNorm(name=f"hodge_node_norm_{layer}")(
                    node_features + nn.silu(node_update)
                )
            return nn.Dense(embedding_dimension, name="hodge_output")(
                node_features[..., joint_indices, :]
            )

    class SignedEquivariantActor(nn.Module):
        """Base actor evaluated inside the Reynolds average for symmetry.

        Sharing is itself a C2 factor. Reynolds projection enforces the requested
        group action around either a joint-type-shared or a per-joint base actor;
        using the shared base for both would collapse the crossed sharing arm.
        """

        @nn.compact
        def __call__(self, embeddings):
            means = jnp.zeros(
                (*embeddings.shape[:-2], action_size), dtype=embeddings.dtype
            )
            if shared_actors:
                for joint_type, indices in type_groups.items():
                    type_embeddings = jnp.take(embeddings, indices, axis=-2)
                    hidden = nn.Dense(
                        hidden_dimension,
                        name=f"actor_{joint_type}_hidden",
                    )(type_embeddings)
                    hidden = nn.tanh(hidden)
                    type_means = nn.Dense(
                        1,
                        kernel_init=nn.initializers.normal(0.01),
                        bias_init=nn.initializers.zeros,
                        name=f"actor_{joint_type}_mean",
                    )(hidden).squeeze(-1)
                    means = means.at[..., indices].set(type_means)
            else:
                for joint_index in range(action_size):
                    joint_embedding = embeddings[..., joint_index, :]
                    hidden = nn.Dense(
                        hidden_dimension,
                        name=f"actor_joint_{joint_index}_hidden",
                    )(joint_embedding)
                    hidden = nn.tanh(hidden)
                    joint_mean = nn.Dense(
                        1,
                        kernel_init=nn.initializers.normal(0.01),
                        bias_init=nn.initializers.zeros,
                        name=f"actor_joint_{joint_index}_mean",
                    )(hidden).squeeze(-1)
                    means = means.at[..., joint_index].set(joint_mean)
            return means

    class StructuredPolicyModule(nn.Module):
        @nn.compact
        def __call__(self, obs):
            encoder = StructuredEncoder(name="encoder")
            if group_constrained:
                actor = SignedEquivariantActor(name="signed_equivariant_actor")
                joint_obs = jnp.reshape(
                    obs,
                    (*obs.shape[:-1], action_size, observation_dimension),
                )
                equivariant_terms = []
                for (
                    target_to_source,
                    source_to_target,
                    feature_signs,
                    action_signs,
                    feature_permutation,
                ) in symmetry_permutations:
                    permuted_obs = jnp.take(
                        jnp.take(joint_obs, target_to_source, axis=-2),
                        feature_permutation,
                        axis=-1,
                    ) * feature_signs
                    permuted_obs = permuted_obs.reshape(obs.shape)
                    permuted_embeddings = encoder(permuted_obs)
                    permuted_means = actor(permuted_embeddings)
                    equivariant_terms.append(
                        jnp.take(
                            permuted_means,
                            source_to_target,
                            axis=-1,
                        ) * action_signs
                    )
                means = jnp.mean(jnp.stack(equivariant_terms), axis=0)
            else:
                embeddings = encoder(obs)
                means = jnp.zeros(
                    (*embeddings.shape[:-2], action_size), dtype=embeddings.dtype
                )
                if shared_actors:
                    for joint_type, indices in type_groups.items():
                        type_embeddings = jnp.take(embeddings, indices, axis=-2)
                        hidden = nn.Dense(
                            hidden_dimension,
                            name=f"actor_{joint_type}_hidden",
                        )(type_embeddings)
                        hidden = nn.tanh(hidden)
                        type_means = nn.Dense(
                            1,
                            kernel_init=nn.initializers.normal(0.01),
                            bias_init=nn.initializers.zeros,
                            name=f"actor_{joint_type}_mean",
                        )(hidden).squeeze(-1)
                        means = means.at[..., indices].set(type_means)
                else:
                    for joint_index in range(action_size):
                        joint_embedding = embeddings[..., joint_index, :]
                        hidden = nn.Dense(
                            hidden_dimension,
                            name=f"actor_joint_{joint_index}_hidden",
                        )(joint_embedding)
                        hidden = nn.tanh(hidden)
                        joint_mean = nn.Dense(
                            1,
                            kernel_init=nn.initializers.normal(0.01),
                            bias_init=nn.initializers.zeros,
                            name=f"actor_joint_{joint_index}_mean",
                        )(hidden).squeeze(-1)
                        means = means.at[..., joint_index].set(joint_mean)
            scale_logits = self.param(
                "scale_logits",
                lambda _key, shape: jnp.full(
                    shape,
                    inverse_softplus_std,
                    dtype=means.dtype,
                ),
                (action_size,),
            )
            if group_constrained:
                # A diagonal Gaussian is equivariant only when both its mean
                # and covariance commute with the declared joint action.  The
                # exploration scale is observation-independent, so project it
                # onto the permutation-invariant subspace of the same group.
                # (Action signs vanish after squaring and therefore do not act
                # on standard deviations.)
                scale_logits = jnp.mean(
                    jnp.stack(
                        [
                            jnp.take(scale_logits, source_to_target, axis=-1)
                            for (
                                _target_to_source,
                                source_to_target,
                                _feature_signs,
                                _action_signs,
                                _feature_permutation,
                            ) in symmetry_permutations
                        ]
                    ),
                    axis=0,
                )
            scale_logits = jnp.broadcast_to(scale_logits, means.shape)
            return jnp.concatenate((means, scale_logits), axis=-1)

    class StructuredValueModule(nn.Module):
        @nn.compact
        def __call__(self, obs):
            x = obs
            for layer, width in enumerate(value_hidden_layers):
                x = nn.Dense(width, name=f"value_dense_{layer}")(x)
                x = nn.silu(x)
            return nn.Dense(1, name="value_output")(x).squeeze(-1)

    action_distribution = distribution.NormalTanhDistribution(event_size=action_size)
    policy_module = StructuredPolicyModule()
    value_module = StructuredValueModule()
    dummy_obs = jnp.zeros((1, flat_observation_size), dtype=jnp.float32)

    def preprocess(processor_params, obs, key: str = "state"):
        if isinstance(obs, Mapping):
            from brax.training import networks as preprocess_networks
            selected_params = preprocess_networks.normalizer_select(processor_params, key)
            if group_constrained:
                selected_params = symmetrize_group_normalizer(selected_params)
            return preprocess_observations_fn(obs[key], selected_params)
        if group_constrained:
            processor_params = symmetrize_group_normalizer(processor_params)
        return preprocess_observations_fn(obs, processor_params)

    def policy_apply(processor_params, policy_params, obs):
        return policy_module.apply(policy_params, preprocess(processor_params, obs))

    def value_apply(processor_params, value_params, obs):
        return value_module.apply(value_params, preprocess(processor_params, obs))

    return ppo_networks.PPONetworks(
        policy_network=brax_networks.FeedForwardNetwork(
            init=lambda key: policy_module.init(key, dummy_obs),
            apply=policy_apply,
        ),
        value_network=brax_networks.FeedForwardNetwork(
            init=lambda key: value_module.init(key, dummy_obs),
            apply=value_apply,
        ),
        parametric_action_distribution=action_distribution,
    )


def _root_rpy_from_wxyz(quaternion: Sequence[float]) -> tuple[float, float, float]:
    """Convert the free-joint MuJoCo quaternion to roll, pitch, and yaw."""
    w, x, y, z = (float(value) for value in quaternion)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return float(roll), float(pitch), float(yaw)


def rollout_and_render(
    env: MJXVelocityTrackingEnv,
    make_inference_fn,
    params,
    output_dir: Path,
    tag: str,
    *,
    seed: int,
    steps: int,
    render_stride: int,
    primitive_id: int | None = None,
    primitive_intensity: float = 0.8,
    fixed_command: Sequence[float] | None = (0.4, 0.0, 0.0),
    gait_command: Sequence[float] | None = None,
    gait_leg_phases: Sequence[float] | None = None,
    render_video: bool = True,
    render_plot: bool = True,
    three_panel_render: bool = False,
    navigate_waypoints: bool = False,
    scenario_contract: Mapping[str, object] | None = None,
) -> dict[str, object]:
    import imageio.v2 as imageio
    import jax
    import jax.numpy as jnp
    from brax import math as brax_math

    rng = jax.random.PRNGKey(seed + 10_000)
    policy = make_inference_fn(params, deterministic=True)
    metric_names = (
        "reward",
        "forward_velocity",
        "lateral_velocity",
        "yaw_rate",
        "linear_tracking_error",
        "yaw_tracking_error",
        "trunk_height",
        "trunk_clearance",
        "tilt_rad",
        "terminated_by_fall",
        "numerical_divergence",
        "command_vx",
        "command_vy",
        "command_yaw_rate",
        "command_target_heading",
        "foot_slip_speed",
        "actuator_feasible",
        "actuator_saturation_fraction",
        "torque_headroom_fraction",
        "hardware_torque_headroom_fraction",
        "hardware_torque_feasible",
        "max_abs_torque",
        "max_abs_joint_velocity",
        "joint_range_violation_fraction",
        "disabled_actuators_quiet",
        "disabled_actuator_max_abs_force",
        "actual_actuator_force_limit_min",
        "hardware_torque_limit_min",
        "number_of_contacts",
        "contact_FL",
        "contact_FR",
        "contact_RL",
        "contact_RR",
        "gait_phase",
        "gait_match_reward",
        "gait_coordinate_error",
        "gait_executed_trot",
        "gait_executed_pace",
        "gait_executed_bound",
        "gait_command_trot",
        "gait_command_pace",
        "gait_command_bound",
        "simple_twist_tracking_reward",
        "simple_upright_reward",
        "normalized_torque_cost",
        "normalized_action_rate_cost",
        "support_quality_reward",
        "synchronized_contact_transition_cost",
        "body_angular_velocity_cost",
        "posture_cost",
        "flight_indicator",
        "obstacle_contact_cost",
    )

    @jax.jit
    def collect_rollout(rollout_rng):
        reset_rng, scan_rng = jax.random.split(rollout_rng)
        if primitive_id is not None:
            state = env.reset_with_primitive(
                reset_rng,
                jnp.asarray(primitive_id, dtype=jnp.int32),
                jnp.asarray(primitive_intensity, dtype=jnp.float32),
            )
        elif env.config.task == "gait":
            if gait_command is None or gait_leg_phases is None or fixed_command is None:
                raise ValueError(
                    "a gait rollout needs both a velocity command and a gait command"
                )
            state = env.reset_with_gait_command(
                reset_rng,
                jnp.asarray(fixed_command, dtype=jnp.float32),
                jnp.asarray(gait_command, dtype=jnp.float32),
                jnp.asarray(gait_leg_phases, dtype=jnp.float32),
            )
        elif env.config.task == "primitive" or fixed_command is None:
            state = env.reset(reset_rng)
        else:
            state = env.reset_with_command(
                reset_rng,
                jnp.asarray(fixed_command, dtype=jnp.float32),
            )

        if navigate_waypoints:
            from holo.course.metrics import MINIMUM_FORWARD_CAPTURE_STEP_M

            if env.config.challenge_layout is None:
                raise ValueError("waypoint navigation requires a bound challenge layout")
            waypoint_positions = jnp.asarray(
                [(waypoint.x_m, waypoint.y_m) for waypoint in env.config.challenge_layout.waypoints],
                dtype=jnp.float32,
            )
            waypoint_radii = jnp.asarray(
                [waypoint.capture_radius_m for waypoint in env.config.challenge_layout.waypoints],
                dtype=jnp.float32,
            )
            waypoint_anchors = jnp.asarray(
                [
                    env.config.challenge_layout.start_xy,
                    *[
                        (waypoint.x_m, waypoint.y_m)
                        for waypoint in env.config.challenge_layout.waypoints[:-1]
                    ],
                ],
                dtype=jnp.float32,
            )
        else:
            waypoint_positions = jnp.zeros((1, 2), dtype=jnp.float32)
            waypoint_radii = jnp.zeros((1,), dtype=jnp.float32)
            waypoint_anchors = jnp.zeros((1, 2), dtype=jnp.float32)

        def body(carry, _):
            state, carry_rng, reached_count, previous_position = carry
            carry_rng, action_rng = jax.random.split(carry_rng)
            command_target_heading = jnp.asarray(0.0, dtype=jnp.float32)
            position_before_step = state.pipeline_state.x.pos[
                env._trunk_link_index, :2
            ]
            if navigate_waypoints:
                target_index = jnp.minimum(reached_count, waypoint_positions.shape[0] - 1)
                target = waypoint_positions[target_index]
                delta = target - position_before_step
                target_heading = jnp.arctan2(delta[1], delta[0])
                command_target_heading = target_heading
                trunk_rotation = state.pipeline_state.x.rot[env._trunk_link_index]
                forward_world = brax_math.rotate(
                    jnp.asarray([1.0, 0.0, 0.0]), trunk_rotation
                )
                body_heading = jnp.arctan2(forward_world[1], forward_world[0])
                heading_error = jnp.arctan2(
                    jnp.sin(target_heading - body_heading),
                    jnp.cos(target_heading - body_heading),
                )
                complete = reached_count >= waypoint_positions.shape[0]
                command = jnp.asarray(
                    [
                        jnp.where(complete, 0.0, 0.4),
                        0.0,
                        jnp.where(complete, 0.0, jnp.clip(1.5 * heading_error, -0.6, 0.6)),
                    ],
                    dtype=jnp.float32,
                )
                state = env.set_velocity_command(state, command)
            action, _ = policy(state.obs, action_rng)
            state = env.step(state, action)
            position_after_step = state.pipeline_state.x.pos[
                env._trunk_link_index, :2
            ]
            if navigate_waypoints:
                # Capture is a property of the state emitted for this scan
                # sample.  Evaluating it after ``env.step`` keeps waypoint rows,
                # pipeline states, completion time, and path samples on the same
                # post-step index.
                distance = jnp.linalg.norm(target - position_after_step)
                incoming = target - waypoint_anchors[target_index]
                incoming_direction = incoming / jnp.maximum(
                    jnp.linalg.norm(incoming), 1e-6
                )
                forward_step = jnp.dot(
                    position_after_step - previous_position,
                    incoming_direction,
                )
                captured = (
                    (distance <= waypoint_radii[target_index])
                    & (forward_step >= MINIMUM_FORWARD_CAPTURE_STEP_M)
                    & (reached_count < waypoint_positions.shape[0])
                )
                reached_count = jnp.minimum(
                    reached_count + captured.astype(jnp.int32),
                    waypoint_positions.shape[0],
                )
            metrics = jnp.asarray(
                [
                    state.reward,
                    state.metrics["forward_velocity"],
                    state.metrics["lateral_velocity"],
                    state.metrics["yaw_rate"],
                    state.metrics["linear_tracking_error"],
                    state.metrics["yaw_tracking_error"],
                    state.metrics["trunk_height"],
                    state.metrics["trunk_clearance"],
                    state.metrics["tilt_rad"],
                    state.metrics["terminated_by_fall"],
                    state.metrics["numerical_divergence"],
                    state.metrics["command_vx"],
                    state.metrics["command_vy"],
                    state.metrics["command_yaw_rate"],
                    command_target_heading,
                    state.metrics["foot_slip_speed"],
                    state.metrics["actuator_feasible"],
                    state.metrics["actuator_saturation_fraction"],
                    state.metrics["torque_headroom_fraction"],
                    state.metrics["hardware_torque_headroom_fraction"],
                    state.metrics["hardware_torque_feasible"],
                    state.metrics["max_abs_torque"],
                    state.metrics["max_abs_joint_velocity"],
                    state.metrics["joint_range_violation_fraction"],
                    state.metrics["disabled_actuators_quiet"],
                    state.metrics["disabled_actuator_max_abs_force"],
                    state.metrics["actual_actuator_force_limit_min"],
                    state.metrics["hardware_torque_limit_min"],
                    state.metrics["number_of_contacts"],
                    state.info["previous_contacts"][0],
                    state.info["previous_contacts"][1],
                    state.info["previous_contacts"][2],
                    state.info["previous_contacts"][3],
                    state.info["gait_phase"],
                    state.metrics["gait_match_reward"],
                    state.metrics["gait_coordinate_error"],
                    state.metrics["gait_executed_trot"],
                    state.metrics["gait_executed_pace"],
                    state.metrics["gait_executed_bound"],
                    state.metrics["gait_command_trot"],
                    state.metrics["gait_command_pace"],
                    state.metrics["gait_command_bound"],
                    state.metrics["simple_twist_tracking_reward"],
                    state.metrics["simple_upright_reward"],
                    state.metrics["normalized_torque_cost"],
                    state.metrics["normalized_action_rate_cost"],
                    state.metrics["support_quality_reward"],
                    state.metrics["synchronized_contact_transition_cost"],
                    state.metrics["body_angular_velocity_cost"],
                    state.metrics["posture_cost"],
                    state.metrics["flight_indicator"],
                    state.metrics["obstacle_contact_cost"],
                ],
                dtype=jnp.float32,
            )
            if env.config.deployment_controller_enabled:
                controller_trace = jnp.stack(
                    [
                        state.info["raw_normalized_action"],
                        state.info["scaled_action"],
                        state.info["magnitude_clipped_action"],
                        state.info["slew_limited_action"],
                        state.info["previous_applied_action"],
                        state.info["final_joint_target"],
                    ]
                )
            else:
                controller_trace = jnp.zeros((6, len(JOINT_NAMES)), dtype=jnp.float32)
            return (state, carry_rng, reached_count, position_after_step), (
                state.pipeline_state,
                metrics,
                state.done,
                controller_trace,
                reached_count,
            )

        initial_position = state.pipeline_state.x.pos[env._trunk_link_index, :2]
        scan_rows = jax.lax.scan(
            body,
            (
                state,
                scan_rng,
                jnp.asarray(0, dtype=jnp.int32),
                initial_position,
            ),
            None,
            length=steps,
        )[1]
        return (*scan_rows, state.pipeline_state.q)

    (
        pipeline_states,
        metric_rows,
        done_rows,
        controller_rows,
        waypoint_rows,
        initial_root_qpos,
    ) = collect_rollout(rng)
    metric_rows = np.asarray(jax.device_get(metric_rows))
    done_rows = np.asarray(jax.device_get(done_rows))
    waypoint_rows = np.asarray(jax.device_get(waypoint_rows))
    first_done = np.flatnonzero(done_rows > 0.5)
    usable_steps = int(first_done[0] + 1) if first_done.size else int(metric_rows.shape[0])
    if navigate_waypoints:
        waypoint_count = len(env.config.challenge_layout.waypoints)
        completed = np.flatnonzero(waypoint_rows >= waypoint_count)
        if completed.size:
            # Quality and return are evaluated only while the course is live.
            # Continuing with a zero command after completion would dilute a
            # poor traverse with easy standing samples.
            usable_steps = min(usable_steps, int(completed[0] + 1))
    metric_rows = metric_rows[:usable_steps]
    controller_rows = np.asarray(jax.device_get(controller_rows))[:usable_steps]
    waypoint_rows = waypoint_rows[:usable_steps]
    logs = {
        name: metric_rows[:, index].astype(float).tolist()
        for index, name in enumerate(metric_names)
    }
    raw_root_qpos = np.asarray(jax.device_get(pipeline_states.q))[:usable_steps]
    raw_root_qvel = np.asarray(jax.device_get(pipeline_states.qd))[:usable_steps]
    finite_state_rows = (
        np.all(np.isfinite(raw_root_qpos), axis=1)
        & np.all(np.isfinite(raw_root_qvel), axis=1)
    )
    explicit_divergence_rows = np.asarray(
        logs["numerical_divergence"], dtype=float
    ) > 0.5
    divergent_rows = ~finite_state_rows | explicit_divergence_rows
    numerical_divergence = bool(np.any(divergent_rows))
    first_nonfinite = (
        int(np.flatnonzero(divergent_rows)[0])
        if numerical_divergence
        else raw_root_qpos.shape[0]
    )
    if fixed_command is not None:
        from holo.course.contract import command_mode_for

        # Label the command the robot actually executed, not the one requested
        # on the command line. In waypoint navigation the pure-pursuit controller
        # overwrites the fixed command every control step and adds a yaw rate of
        # up to +/-0.6 rad/s, so the rollout executes arcs even when the CLI value
        # says forward_only.
        logs["command_mode"] = command_mode_for(fixed_command).value
        if navigate_waypoints:
            logs["command_mode"] = [
                command_mode_for((vx, vy, yaw)).value
                for vx, vy, yaw in zip(
                    logs["command_vx"], logs["command_vy"], logs["command_yaw_rate"]
                )
            ]
            logs["requested_command_mode"] = command_mode_for(fixed_command).value
    if navigate_waypoints:
        logs["waypoints_reached"] = waypoint_rows.astype(int).tolist()
    if env.config.disabled_leg is not None:
        disabled_start = ("FL", "FR", "RL", "RR").index(env.config.disabled_leg) * 3
        actuator_ids = np.asarray(jax.device_get(env._actuator_ids))[disabled_start : disabled_start + 3]
        actuator_force = np.asarray(jax.device_get(pipeline_states.actuator_force))[:, actuator_ids]
        logs["disabled_actuator_force"] = actuator_force.astype(float).tolist()
    if env.config.deployment_controller_enabled:
        for index, name in enumerate(
            (
                "raw_normalized_action",
                "scaled_action",
                "magnitude_clipped_action",
                "slew_limited_action",
                "previous_applied_action",
                "final_joint_target",
            )
        ):
            logs[name] = controller_rows[:, index, :].astype(float).tolist()

    reward_spec, reward_spec_sha256 = reward_spec_and_digest(env.config.reward_config)
    logs["_artifact_provenance"] = {
        "schema_version": 1,
        "reward_profile": env.config.reward_config.reward_profile,
        "reward_spec": reward_spec,
        "reward_spec_sha256": reward_spec_sha256,
    }
    if scenario_contract is not None:
        contract = dict(scenario_contract)
        logs["evaluation_scenario_contract"] = contract
        logs["evaluation_scenario_contract_sha256"] = canonical_digest(contract)
        for field in (
            "action_latency_steps", "action_latency_min_steps",
            "action_latency_max_steps", "observation_noise_std",
            "observation_noise_std_min", "observation_noise_std_max",
            "contact_dropout_probability", "contact_estimator_force_noise_std_n",
        ):
            logs[f"scenario_realized_{field}"] = contract[field]
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        output_dir / f"{tag}_rollout.json",
        _strict_json(logs, indent=2),
    )

    if render_plot:
        time_axis = np.arange(len(logs["forward_velocity"])) * float(env.dt)
        figure, axes = plt.subplots(5, 1, figsize=(10, 12), sharex=True)
        axes[0].plot(time_axis, logs["forward_velocity"])
        axes[0].plot(
            time_axis,
            logs["command_vx"],
            linestyle="--",
            alpha=0.7,
            label="target",
        )
        axes[0].set_ylabel("forward velocity")
        axes[0].legend(frameon=False)
        axes[1].plot(time_axis, logs["lateral_velocity"])
        axes[1].plot(
            time_axis,
            logs["command_vy"],
            linestyle="--",
            alpha=0.7,
            label="target",
        )
        axes[1].set_ylabel("lateral velocity")
        axes[1].legend(frameon=False)
        axes[2].plot(time_axis, logs["yaw_rate"])
        axes[2].plot(
            time_axis,
            logs["command_yaw_rate"],
            linestyle="--",
            alpha=0.7,
            label="target",
        )
        axes[2].set_ylabel("yaw rate")
        axes[2].legend(frameon=False)
        axes[3].plot(time_axis, logs["linear_tracking_error"])
        axes[3].set_ylabel("linear tracking error")
        axes[4].plot(time_axis, logs["trunk_height"])
        if "trunk_clearance" in logs:
            axes[4].plot(time_axis, logs["trunk_clearance"], linestyle="--", alpha=0.7)
        axes[4].set_ylabel("trunk height")
        axes[4].set_xlabel("time (s)")
        for axis in axes:
            axis.grid(alpha=0.25)
        policy_label = (
            "Simple reward policy"
            if env.config.reward_config.reward_profile == SIMPLE_REWARD_PROFILE
            else "Full reward policy"
        )
        figure.suptitle(f"{policy_label}: {tag.replace('_', ' ')}", fontsize=11)
        figure.tight_layout(rect=(0, 0, 1, 0.97))
        figure.savefig(
            output_dir / f"{tag}_rollout_metrics.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(figure)

    # ``--three-panel-render`` is an explicit presentation request and must
    # still work when bulk evaluation used ``--no-video`` for the ordinary GIF.
    renderable_steps = min(usable_steps, first_nonfinite)
    if (render_video or three_panel_render) and renderable_steps == 0:
        _atomic_write_text(
            output_dir / f"{tag}_video_suppressed.json",
            _strict_json(
                {
                    "status": "SUPPRESSED_NUMERICAL_DIVERGENCE",
                    "reason": "no finite post-step simulator frame exists",
                },
                indent=2,
                sort_keys=True,
            ),
        )
    if (render_video or three_panel_render) and renderable_steps > 0:
        frame_indices = list(
            range(0, renderable_steps, max(1, render_stride))
        )
        trajectory = [
            jax.tree_util.tree_map(lambda array, i=index: array[i], pipeline_states)
            for index in frame_indices
        ]
        frames = env.render(
            trajectory,
            height=480,
            width=640,
            camera=env.render_camera,
        )
        # The camera follows the robot, which can make opposite turns look
        # similar. Signed command/measurement overlays show the requested and
        # achieved direction in every presentation GIF.
        from PIL import Image, ImageDraw, ImageFont

        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
        except OSError:  # pragma: no cover - depends on installed fonts.
            font = ImageFont.load_default()
        if primitive_id is not None:
            behavior = PRIMITIVE_NAMES[primitive_id].replace("_", " ").upper()
        else:
            behavior = (
                "SIMPLE REWARD POLICY"
                if env.config.reward_config.reward_profile == SIMPLE_REWARD_PROFILE
                else "VELOCITY COMMAND"
            )
        annotated_frames = []
        for frame, metric_index in zip(frames, frame_indices, strict=True):
            image = Image.fromarray(frame)
            draw = ImageDraw.Draw(image, "RGBA")
            draw.rounded_rectangle((10, 10, 630, 66), radius=7, fill=(15, 23, 42, 215))
            target_forward = logs["command_vx"][metric_index]
            target_lateral = logs["command_vy"][metric_index]
            target_yaw = logs["command_yaw_rate"][metric_index]
            measured_yaw = logs["yaw_rate"][metric_index]
            measured_forward = logs["forward_velocity"][metric_index]
            measured_lateral = logs["lateral_velocity"][metric_index]
            if primitive_id is None:
                from holo.course.contract import command_behavior_label

                behavior = command_behavior_label(
                    (
                        target_forward,
                        target_lateral,
                        target_yaw,
                    )
                )
                behavior += (
                    f" | {logs['number_of_contacts'][metric_index]:.0f} FEET IN SUPPORT"
                )
            draw.text((20, 17), behavior, font=font, fill=(255, 255, 255, 255))
            draw.text(
                (20, 39),
                f"vx {measured_forward:+.2f}/{target_forward:+.2f} m/s   "
                f"vy {measured_lateral:+.2f}/{target_lateral:+.2f} m/s   "
                f"yaw {measured_yaw:+.2f}/{target_yaw:+.2f} rad/s",
                fill=(226, 232, 240, 255),
            )
            annotated_frames.append(np.asarray(image))
        gif_path = output_dir / f"{tag}_rollout.gif"
        imageio.mimsave(
            gif_path,
            annotated_frames,
            fps=max(1, int(round(1.0 / float(env.dt) / render_stride))),
            loop=0,
        )
        if three_panel_render or (
            render_video
            and env.config.reward_config.reward_profile == CHALLENGE_REWARD_PROFILE
        ):
            import mujoco

            from holo.course.contract import command_mode_for
            from holo.course.layouts import c1_layout
            from holo.course.render import (
                RenderOverlay,
                course_camera_spec,
                compose_three_panel_frame,
                top_down_panel,
            )

            layout = env.config.challenge_layout or c1_layout(6.0, seed=seed)
            framing = course_camera_spec(layout)
            world_camera = mujoco.MjvCamera()
            world_camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            world_camera.lookat[:] = np.asarray(framing.lookat)
            # The framing distance is sized to fit an entire course in frame, which
            # leaves the robot a few pixels tall on a long layout. Pull in and tilt
            # further down so gait and foot placement are actually legible; the
            # course still reads because the top-down panel carries the layout.
            world_camera.distance = max(3.2, framing.distance * WORLD_CAMERA_ZOOM)
            world_camera.azimuth = 90.0
            world_camera.elevation = WORLD_CAMERA_ELEVATION_DEG
            world_frames = env.render(
                trajectory, height=480, width=640, camera=world_camera
            )
            chase_camera = mujoco.MjvCamera()
            chase_camera.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            chase_camera.trackbodyid = int(env._trunk_link_index) + 1
            chase_camera.distance = 2.4
            chase_camera.azimuth = 135.0
            chase_camera.elevation = -24.0
            chase_frames = env.render(
                trajectory, height=480, width=640, camera=chase_camera
            )
            root_qpos_render = np.asarray(jax.device_get(pipeline_states.q))[:usable_steps]
            root_xy = root_qpos_render[:, :2]
            composite = []
            for frame_position, (world_frame, chase_frame, metric_index) in enumerate(
                zip(world_frames, chase_frames, frame_indices, strict=True)
            ):
                trace = root_xy[: metric_index + 1]
                _roll, _pitch, measured_heading = _root_rpy_from_wxyz(
                    root_qpos_render[metric_index, 3:7]
                )
                if navigate_waypoints:
                    commanded_heading = float(
                        logs["command_target_heading"][metric_index]
                    )
                else:
                    command_direction = np.arctan2(
                        logs["command_vy"][metric_index],
                        logs["command_vx"][metric_index],
                    )
                    commanded_heading = float(measured_heading + command_direction)
                frame_command = (
                    logs["command_vx"][metric_index],
                    logs["command_vy"][metric_index],
                    logs["command_yaw_rate"][metric_index],
                )
                top_frame = top_down_panel(
                    layout,
                    trace,
                    size=(640, 480),
                    robot_xy=tuple(root_xy[metric_index]),
                    commanded_heading_rad=commanded_heading,
                    measured_heading_rad=measured_heading,
                )
                overlay = RenderOverlay(
                    command_mode=command_mode_for(frame_command),
                    command_vx=logs["command_vx"][metric_index],
                    command_vy=logs["command_vy"][metric_index],
                    command_yaw_rate=logs["command_yaw_rate"][metric_index],
                    measured_vx=logs["forward_velocity"][metric_index],
                    measured_vy=logs["lateral_velocity"][metric_index],
                    measured_yaw_rate=logs["yaw_rate"][metric_index],
                    contact_count=logs["number_of_contacts"][metric_index],
                )
                composite.append(
                    np.asarray(
                        compose_three_panel_frame(
                            world_frame,
                            chase_frame,
                            top_frame,
                            overlay,
                            panel_size=(640, 480),
                        )
                    )
                )
            imageio.mimsave(
                output_dir / f"{tag}_three_panel.gif",
                composite,
                fps=max(1, int(round(1.0 / float(env.dt) / render_stride))),
                loop=0,
            )

    rollout_summary = {
        "rollout_steps": float(len(logs["reward"])),
        "rollout_return": float(np.sum(logs["reward"])),
        "rollout_mean_forward_velocity": float(np.mean(logs["forward_velocity"])),
        "rollout_mean_lateral_velocity": float(np.mean(logs["lateral_velocity"])),
        "rollout_mean_yaw_rate": float(np.mean(logs["yaw_rate"])),
        "rollout_mean_tracking_error": float(np.mean(logs["linear_tracking_error"])),
        "rollout_mean_yaw_tracking_error": float(np.mean(logs["yaw_tracking_error"])),
        "rollout_fell": float(max(logs["terminated_by_fall"])),
        "rollout_actuator_feasible_fraction": float(np.mean(logs["actuator_feasible"])),
        "rollout_actuator_saturation_fraction": float(
            np.mean(logs["actuator_saturation_fraction"])
        ),
        "rollout_min_torque_headroom_fraction": float(np.min(logs["torque_headroom_fraction"])),
        "rollout_min_hardware_torque_headroom_fraction": float(
            np.min(logs["hardware_torque_headroom_fraction"])
        ),
        "rollout_hardware_torque_feasible_fraction": float(
            np.mean(logs["hardware_torque_feasible"])
        ),
        "rollout_max_abs_torque": float(np.max(logs["max_abs_torque"])),
        "rollout_max_abs_joint_velocity": float(np.max(logs["max_abs_joint_velocity"])),
        "rollout_joint_range_violation_fraction": float(
            np.mean(logs["joint_range_violation_fraction"])
        ),
        "rollout_disabled_actuators_quiet": float(
            np.min(logs["disabled_actuators_quiet"])
        ),
        "rollout_disabled_actuator_max_abs_force": float(
            np.max(logs["disabled_actuator_max_abs_force"])
        ),
        "rollout_min_actual_actuator_force_limit": float(
            np.min(logs["actual_actuator_force_limit_min"])
        ),
        "rollout_min_hardware_torque_limit": float(
            np.min(logs["hardware_torque_limit_min"])
        ),
        "rollout_hardware_torque_limits_nm": [
            float(value) for value in np.asarray(env.robot_spec.torque_limit_nm)
        ],
        "rollout_actuator_kp_nm_per_rad": [
            float(value)
            for value in np.asarray(env.sys.actuator_gainprm)[
                np.asarray(env._actuator_ids), 0
            ]
        ],
        "rollout_actuator_kd_nm_s_per_rad": [
            float(value)
            for value in -np.asarray(env.sys.actuator_biasprm)[
                np.asarray(env._actuator_ids), 2
            ]
        ],
        "rollout_actuator_forcerange_nm": [
            [float(bound) for bound in limits]
            for limits in np.asarray(env.sys.actuator_forcerange)[
                np.asarray(env._actuator_ids)
            ]
        ],
        "rollout_mean_foot_slip_speed": float(np.mean(logs["foot_slip_speed"])),
        "rollout_p95_tilt_rad": float(np.percentile(logs["tilt_rad"], 95)),
        "rollout_flight_fraction": float(np.mean(logs["flight_indicator"])),
        # Unfiltered counterpart. The estimator-based value above is biased low
        # (see mjx_velocity_env), so this is the number to check the motion gate
        # against; both are emitted so the bias stays measurable.
        "rollout_geometric_flight_fraction": float(
            np.mean(logs["geometric_flight_indicator"])
        )
        if "geometric_flight_indicator" in logs
        else None,
        "rollout_synchronized_contact_transition_fraction": float(
            np.mean(logs["synchronized_contact_transition_cost"])
        ),
        "rollout_mean_support_quality": float(
            np.mean(logs["support_quality_reward"])
        ),
        "rollout_mean_body_angular_velocity_cost": float(
            np.mean(logs["body_angular_velocity_cost"])
        ),
        "rollout_mean_posture_cost": float(np.mean(logs["posture_cost"])),
        "rollout_obstacle_contact_fraction": float(
            np.mean(logs["obstacle_contact_cost"])
        ),
    }
    contact_matrix = np.column_stack(
        [logs[f"contact_{leg}"] for leg in ("FL", "FR", "RL", "RR")]
    )
    moving = (
        np.hypot(logs["command_vx"], logs["command_vy"])
        + np.abs(logs["command_yaw_rate"])
    ) > 0.05
    moving_contacts = contact_matrix[moving]
    mean_contacts = (
        float(np.mean(np.sum(moving_contacts, axis=1)))
        if moving_contacts.size else 4.0
    )
    if rollout_summary["rollout_flight_fraction"] > 0.08 or rollout_summary[
        "rollout_synchronized_contact_transition_fraction"
    ] > 0.12:
        locomotion_style = "pronk_like_rejected"
    elif mean_contacts >= 2.5:
        locomotion_style = "walk_like"
    else:
        locomotion_style = "trot_or_dynamic_walk_like"
    rollout_summary.update(
        {
            "rollout_mean_moving_contacts": mean_contacts,
            "rollout_locomotion_style": locomotion_style,
        }
    )
    # Keep the divergent terminal event as a failed rollout, but do not feed its
    # NaN/Inf pose into path, aperture, heading, or render metrics.
    root_qpos = raw_root_qpos[:first_nonfinite]
    initial_root_qpos = np.asarray(jax.device_get(initial_root_qpos))
    root_positions, trajectory_waypoint_rows = aligned_post_step_trace(
        initial_root_qpos[:2],
        root_qpos[:, :2],
        waypoint_rows[:first_nonfinite],
    )
    challenge_collision_count = 0
    challenge_boundary_contact_count = 0
    if (
        env._challenge_obstacle_geom_ids.size
        or env._challenge_low_bar_geom_ids.size
        or env._challenge_boundary_geom_ids.size
    ) and usable_steps:
        contact = pipeline_states.contact
        geom1 = np.asarray(jax.device_get(contact.geom1))[:usable_steps]
        geom2 = np.asarray(jax.device_get(contact.geom2))[:usable_steps]
        distance = np.asarray(jax.device_get(contact.dist))[:usable_steps]
        obstacle_contact = course_collision_contact_mask(
            geom1,
            geom2,
            distance,
            robot_geom_ids=env._robot_geom_ids,
            foot_geom_ids=np.asarray(env._foot_geom_ids),
            obstacle_geom_ids=env._challenge_obstacle_geom_ids,
            boundary_geom_ids=np.asarray([], dtype=np.int32),
            low_bar_geom_ids=env._challenge_low_bar_geom_ids,
            array_module=np,
        )
        active = np.any(obstacle_contact, axis=-1)
        challenge_collision_count = int(
            np.sum(active & ~np.concatenate(([False], active[:-1])))
        )
        boundary_contact = (
            (
                np.isin(geom1, env._challenge_boundary_geom_ids)
                & np.isin(geom2, env._robot_geom_ids)
            )
            | (
                np.isin(geom2, env._challenge_boundary_geom_ids)
                & np.isin(geom1, env._robot_geom_ids)
            )
        ) & (distance < 0.0)
        boundary_active = np.any(boundary_contact, axis=-1)
        challenge_boundary_contact_count = int(
            np.sum(
                boundary_active
                & ~np.concatenate(([False], boundary_active[:-1]))
            )
        )
    if root_positions.shape[0]:
        displacement = root_positions[-1] - root_positions[0]
        rollout_summary.update(
            {
                "rollout_start_xy_m": root_positions[0].astype(float).tolist(),
                "rollout_final_xy_m": root_positions[-1].astype(float).tolist(),
                "rollout_displacement_m": float(np.linalg.norm(displacement)),
                # Challenge layouts currently reset with a declared world-frame
                # heading; C1 uses zero, and C2/C3 builders consume the full xy.
                "rollout_forward_displacement_m": float(displacement[0]),
            }
        )
    if fixed_command is not None:
        from holo.course.contract import challenge_contract, command_mode_for

        # See the note on ``logs["command_mode"]``: under waypoint navigation the
        # executed command is not the requested one, so report what ran and keep
        # the request alongside it rather than silently substituting.
        executed_modes = sorted(set(logs["command_mode"])) if isinstance(
            logs.get("command_mode"), list
        ) else [command_mode_for(fixed_command).value]
        rollout_summary["rollout_command_mode"] = (
            executed_modes[0] if len(executed_modes) == 1 else "mixed"
        )
        rollout_summary["rollout_executed_command_modes"] = executed_modes
        rollout_summary["rollout_requested_command_mode"] = command_mode_for(
            fixed_command
        ).value
        if env.config.reward_config.reward_profile == CHALLENGE_REWARD_PROFILE:
            rollout_summary.update(
                challenge_contract(
                    height_scan=env.config.exteroception_mode == "planar_height"
                ).binding()
            )
    if navigate_waypoints:
        from holo.course.layouts import geometric_plan
        from holo.course.metrics import (
            BACKTRACK_TOLERANCE_M,
            FailureClass,
            aperture_audit,
            completion_time_from_post_step_trace,
            path_length,
            reverse_progress_audit,
            signed_heading_error,
            terminal_segment_heading,
        )

        waypoint_count = len(env.config.challenge_layout.waypoints)
        reached = int(np.max(waypoint_rows)) if waypoint_rows.size else 0
        from holo.course.contract import challenge_contract

        runtime_contract = challenge_contract(
            height_scan=env.config.exteroception_mode == "planar_height"
        )
        motion_quality_passed = bool(
            not numerical_divergence
            and runtime_contract.motion_quality.accepts(rollout_summary)
        )
        completed_at = np.flatnonzero(waypoint_rows >= waypoint_count)
        completion_time_s = completion_time_from_post_step_trace(
            waypoint_rows,
            waypoint_count,
            env.dt,
        )
        from holo.morphology.robot_registry import get_robot

        robot_body_radius_m = get_robot(env.config.robot).navigation_body_radius_m
        shortest_path = geometric_plan(
            env.config.challenge_layout,
            body_radius_m=robot_body_radius_m,
        )
        shortest_path_m = path_length(shortest_path) if shortest_path is not None else None
        travelled_path_m = path_length(root_positions)
        aperture_result = aperture_audit(
            env.config.challenge_layout,
            root_positions,
            body_radius_m=robot_body_radius_m,
        )
        # Waypoint credit is monotone and ``reached`` is a high-water mark, so
        # without this check a rollout could bank a waypoint and then reverse
        # arbitrarily far to re-line-up for a gate with no metric recording it.
        reverse_result = reverse_progress_audit(
            env.config.challenge_layout,
            root_positions,
            trajectory_waypoint_rows,
            tolerance_m=BACKTRACK_TOLERANCE_M,
        )
        final_roll = final_pitch = final_heading = capture_heading = None
        target_heading = terminal_segment_heading(env.config.challenge_layout)
        signed_capture_heading_error = None
        terminal_heading_pass = False
        heading_locked_pass = False
        maximum_heading_error = None
        capture_index = None
        if root_qpos.shape[0]:
            final_roll, final_pitch, final_heading = _root_rpy_from_wxyz(
                root_qpos[-1, 3:7]
            )
            capture_index = (
                min(int(completed_at[0]), root_qpos.shape[0] - 1)
                if completed_at.size
                else root_qpos.shape[0] - 1
            )
            _roll, _pitch, capture_heading = _root_rpy_from_wxyz(
                root_qpos[capture_index, 3:7]
            )
            signed_capture_heading_error = signed_heading_error(
                float(target_heading), capture_heading
            )
            terminal_heading_pass = bool(
                abs(signed_capture_heading_error)
                <= runtime_contract.terminal_heading_tolerance_rad
            )
            heading_errors = [
                abs(
                    signed_heading_error(
                        float(target_heading),
                        _root_rpy_from_wxyz(row[3:7])[2],
                    )
                )
                for row in root_qpos
            ]
            maximum_heading_error = max(heading_errors)
            heading_locked_pass = bool(
                maximum_heading_error
                <= runtime_contract.terminal_heading_tolerance_rad
            )
        tier_value = env.config.challenge_layout.tier.value
        heading_success_pass = (
            heading_locked_pass
            if tier_value == "c1_waypoint"
            else terminal_heading_pass
            if tier_value == "c2_diagonal_waypoint"
            else True
        )
        challenge_success = bool(
            reached == waypoint_count
            and aperture_result.all_cleared_forward
            and not reverse_result.backtracked
            and heading_success_pass
            and not bool(max(logs["terminated_by_fall"]))
            and not numerical_divergence
        )
        challenge_success_motion_gated = bool(challenge_success and motion_quality_passed)
        # Only defined for a completed traverse.  "Lower is better, optimum 1.0"
        # makes an unfinished run look excellent: 0.2 m of a 9 m course scores
        # 0.02.  ``None`` matches how ``rollout_completion_time_s`` behaves.
        path_efficiency = (
            travelled_path_m / shortest_path_m
            if (
                challenge_success
                and shortest_path_m is not None
                and shortest_path_m > 0.0
                and math.isfinite(travelled_path_m)
            )
            else None
        )
        if challenge_success:
            failure = FailureClass.SUCCESS
        elif numerical_divergence:
            failure = FailureClass.NUMERICAL_DIVERGENCE
        elif bool(max(logs["terminated_by_fall"])) and final_roll is not None:
            failure = (
                FailureClass.TOPPLE_FORWARD
                if abs(final_pitch or 0.0) >= abs(final_roll or 0.0)
                else FailureClass.TOPPLE_SIDEWAYS
            )
        elif not aperture_result.all_cleared_forward:
            failure = FailureClass.APERTURE_NOT_CLEARED
        elif not heading_success_pass:
            failure = FailureClass.HEADING_NOT_ACHIEVED
        elif reverse_result.backtracked:
            # Ranked after the aperture check so a rollout that both backtracked
            # and missed a gate is still reported by its primary defect, and
            # before DID_NOT_REACH so a full-waypoint traverse that only
            # succeeded by reversing is never silently absorbed.
            failure = FailureClass.BACKTRACKED
        elif challenge_boundary_contact_count:
            failure = FailureClass.WALL_OR_OBSTACLE_DEPARTURE
        elif travelled_path_m < 0.25 and challenge_collision_count == 0:
            failure = FailureClass.STALL_WITHOUT_CONTACT
        else:
            failure = FailureClass.DID_NOT_REACH
        rollout_summary.update(
            {
                "rollout_waypoints_reached": reached,
                "rollout_waypoint_count": waypoint_count,
                "rollout_progress_ratio": reached / waypoint_count,
                "rollout_challenge_success": challenge_success,
                "rollout_motion_quality_passed": motion_quality_passed,
                "rollout_challenge_success_motion_gated": (
                    challenge_success_motion_gated
                ),
                # Where capability succeeded but motion quality did not, the
                # gated taxonomy records why; the capability taxonomy above
                # correctly calls it a success.
                "rollout_failure_class_motion_gated": (
                    FailureClass.MOTION_QUALITY_REJECTED.value
                    if challenge_success and not motion_quality_passed
                    else failure.value
                ),
                "rollout_completion_time_s": (
                    completion_time_s
                ),
                "rollout_travelled_path_m": travelled_path_m,
                "rollout_shortest_feasible_path_m": shortest_path_m,
                "rollout_path_efficiency": path_efficiency,
                "rollout_challenge_collision_count": challenge_collision_count,
                "rollout_challenge_boundary_contact_count": challenge_boundary_contact_count,
                # Reported for every rollout, not only failures, so the declared
                # BACKTRACK_TOLERANCE_M can be checked against real traverses.
                "rollout_max_reverse_progress_m": (
                    reverse_result.max_reverse_progress_m
                    if math.isfinite(reverse_result.max_reverse_progress_m)
                    else None
                ),
                "rollout_backtracked": reverse_result.backtracked,
                "rollout_backtrack_tolerance_m": reverse_result.tolerance_m,
                "rollout_backtrack_committed_waypoint": (
                    reverse_result.committed_waypoint
                ),
                "rollout_apertures_required": aperture_result.required,
                "rollout_apertures_cleared_forward": aperture_result.cleared_forward,
                "rollout_all_apertures_cleared_forward": aperture_result.all_cleared_forward,
                "rollout_minimum_aperture_body_clearance_m": (
                    aperture_result.minimum_body_clearance_m
                ),
                "rollout_failure_class": failure.value,
                "rollout_numerical_divergence": numerical_divergence,
                "rollout_final_heading_rad": final_heading,
                "rollout_capture_heading_rad": capture_heading,
                "rollout_terminal_heading_tolerance_rad": (
                    runtime_contract.terminal_heading_tolerance_rad
                ),
                "rollout_terminal_heading_pass": terminal_heading_pass,
                "rollout_heading_locked_pass": heading_locked_pass,
                "rollout_maximum_heading_error_rad": maximum_heading_error,
                "challenge_layout_sha256": env.config.challenge_layout.digest(),
            }
        )
        if signed_capture_heading_error is not None:
            rollout_summary["rollout_signed_heading_error_rad"] = (
                signed_capture_heading_error
            )
        c3_dose = dict(env.config.challenge_layout.dose)
        if (
            env.config.challenge_layout.tier.value == "c3_bypass_or_climb"
            and c3_dose.get("gap_width_m", 0.0) > 0.0
            and c3_dose.get("height_m", 0.40) < 0.40
            and root_positions.shape[0]
        ):
            obstacle = env.config.challenge_layout.obstacles[0]
            forward_crossings = np.flatnonzero(
                (root_positions[:-1, 0] < obstacle.center_xy[0])
                & (root_positions[1:, 0] >= obstacle.center_xy[0])
                & (np.diff(root_positions[:, 0]) > 0.0)
            )
            decision_observed = bool(forward_crossings.size)
            strategy = None
            if decision_observed:
                index = int(forward_crossings[0])
                delta_x = root_positions[index + 1, 0] - root_positions[index, 0]
                fraction = (
                    obstacle.center_xy[0] - root_positions[index, 0]
                ) / delta_x
                crossing_y = float(
                    root_positions[index, 1]
                    + fraction
                    * (root_positions[index + 1, 1] - root_positions[index, 1])
                )
                lower_y, upper_y = obstacle.bounds[2], obstacle.bounds[3]
                strategy = "climb" if lower_y <= crossing_y <= upper_y else "bypass"
                rollout_summary["rollout_c3_decision_crossing_y_m"] = crossing_y
            rollout_summary["rollout_c3_decision_observed"] = decision_observed
            rollout_summary["rollout_c3_strategy"] = strategy
    if "disabled_actuator_force" in logs:
        rollout_summary["rollout_disabled_actuator_max_abs_force_by_index"] = [
            float(value) for value in np.max(np.abs(np.asarray(logs["disabled_actuator_force"])), axis=0)
        ]
    if env.config.deployment_controller_enabled:
        trace_payload = {
            name: logs[name]
            for name in (
                "raw_normalized_action",
                "scaled_action",
                "magnitude_clipped_action",
                "slew_limited_action",
                "previous_applied_action",
                "final_joint_target",
            )
        }
        rollout_summary["controller_trace_schema"] = "deployment-controller-trace-v1"
        rollout_summary["controller_trace_sha256"] = hashlib.sha256(
            json.dumps(trace_payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    if scenario_contract is not None:
        rollout_summary.update({
            "evaluation_scenario_contract": dict(scenario_contract),
            "evaluation_scenario_contract_sha256": canonical_digest(
                scenario_contract
            ),
            **{
                field: scenario_contract[field]
                for field in (
                    "action_latency_steps", "action_latency_min_steps",
                    "action_latency_max_steps", "observation_noise_std",
                    "observation_noise_std_min", "observation_noise_std_max",
                    "contact_dropout_probability", "contact_estimator_force_noise_std_n",
                )
            },
        })
    return rollout_summary


def make_emergence_contact_collector(
    env: MJXVelocityTrackingEnv,
    make_inference_fn,
    *,
    steps: int,
    fixed_command: Sequence[float] = (0.4, 0.0, 0.0),
):
    """Compile one contact evaluator that is reused across checkpoints.

    Parameters remain a dynamic JAX argument, so all seven snapshots with the
    same architecture reuse one executable. This is much cheaper than seven
    render-only Python processes, which is why checkpoint extraction is a
    separate step after training.
    """
    import jax
    import jax.numpy as jnp

    command = jnp.asarray(fixed_command, dtype=jnp.float32)

    @jax.jit
    def collect(params, rollout_rng):
        reset_rng, scan_rng = jax.random.split(rollout_rng)
        state = env.reset_with_command(reset_rng, command)
        policy = make_inference_fn(params, deterministic=True)

        def body(carry, _):
            current, current_rng = carry
            current_rng, action_rng = jax.random.split(current_rng)
            action, _ = policy(current.obs, action_rng)
            current = env.step(current, action)
            row = jnp.asarray(
                [
                    current.metrics["forward_velocity"],
                    current.metrics["terminated_by_fall"],
                    current.info["previous_contacts"][0],
                    current.info["previous_contacts"][1],
                    current.info["previous_contacts"][2],
                    current.info["previous_contacts"][3],
                ],
                dtype=jnp.float32,
            )
            return (current, current_rng), row

        return jax.lax.scan(body, (state, scan_rng), None, length=steps)[1]

    def evaluate(params, *, seed: int) -> dict[str, list[float]]:
        matrix = np.asarray(jax.device_get(collect(params, jax.random.PRNGKey(seed))))
        names = ("forward_velocity", "terminated_by_fall", "contact_FL", "contact_FR", "contact_RL", "contact_RR")
        return {name: matrix[:, index].astype(float).tolist() for index, name in enumerate(names)}

    return evaluate


def primitive_sweep_and_render(
    env: MJXVelocityTrackingEnv,
    make_inference_fn,
    params,
    output_dir: Path,
    tag: str,
    *,
    seed: int,
    steps: int,
    render_stride: int,
    intensity: float,
    render_video: bool = True,
    render_plot: bool = True,
) -> dict[str, Any]:
    """Runs fixed primitive rollouts and writes primitive sweep plots/artifacts."""

    rows = []
    for primitive_id, primitive_name in enumerate(PRIMITIVE_NAMES):
        primitive_tag = f"{tag}_{primitive_name}"
        metrics = rollout_and_render(
            env,
            make_inference_fn,
            params,
            output_dir,
            primitive_tag,
            seed=seed + 1_000 * (primitive_id + 1),
            steps=steps,
            render_stride=render_stride,
            primitive_id=primitive_id,
            primitive_intensity=intensity,
            render_video=render_video,
            render_plot=render_plot,
        )
        target = primitive_command(primitive_id, intensity)
        rows.append(
            {
                "primitive_id": primitive_id,
                "primitive": primitive_name,
                "intensity": float(intensity),
                "target_forward_velocity": float(target[0]),
                "target_yaw_rate": float(target[2]),
                **metrics,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    acceptance = evaluate_primitive_sweep(rows)
    passed_by_name = {
        str(check["primitive"]): bool(check["passed"])
        for check in acceptance["checks"]
    }
    for row in rows:
        row["acceptance_pass"] = passed_by_name[str(row["primitive"])]
    (output_dir / f"{tag}_primitive_sweep.json").write_text(_strict_json(rows, indent=2))

    names = [row["primitive"] for row in rows]
    x = np.arange(len(rows))
    forward = [row["rollout_mean_forward_velocity"] for row in rows]
    target_forward = [row["target_forward_velocity"] for row in rows]
    yaw = [row["rollout_mean_yaw_rate"] for row in rows]
    target_yaw = [row["target_yaw_rate"] for row in rows]
    tracking = [row["rollout_mean_tracking_error"] for row in rows]
    yaw_tracking = [row["rollout_mean_yaw_tracking_error"] for row in rows]
    if render_plot:
        figure, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
        width = 0.36
        axes[0].bar(x - width / 2, target_forward, width, label="target")
        axes[0].bar(x + width / 2, forward, width, label="actual")
        axes[0].set_ylabel("forward velocity")
        axes[0].legend()
        axes[1].bar(x - width / 2, target_yaw, width, label="target")
        axes[1].bar(x + width / 2, yaw, width, label="actual")
        axes[1].set_ylabel("yaw rate")
        axes[1].legend()
        axes[2].bar(x, tracking)
        axes[2].set_ylabel("linear tracking error")
        axes[3].bar(x, yaw_tracking, color="#8e5ea2")
        axes[3].set_ylabel("yaw tracking error")
        axes[3].set_xticks(x, names, rotation=20, ha="right")
        for axis in axes:
            axis.grid(axis="y", alpha=0.25)
        figure.suptitle(f"primitive primitive sweep: {tag}")
        figure.tight_layout()
        figure.savefig(
            output_dir / f"{tag}_primitive_sweep.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(figure)

    return {
        "primitive_sweep": rows,
        "primitive_forward_span": float(max(forward) - min(forward)),
        "primitive_yaw_span": float(max(yaw) - min(yaw)),
        "primitive_mean_tracking_error": float(np.mean(tracking)),
        "primitive_fall_rate": float(np.mean([row["rollout_fell"] for row in rows])),
        "primitive_acceptance": acceptance,
        "primitive_success_count": acceptance["primitive_success_count"],
        "all_primitives_pass": acceptance["all_primitives_pass"],
    }


def gait_sweep_and_render(
    env: MJXVelocityTrackingEnv,
    make_inference_fn,
    params,
    output_dir: Path,
    tag: str,
    *,
    seed: int,
    steps: int,
    render_stride: int,
    gaits: Sequence[str],
    command_vx: float,
    match_scale: float,
    render_video: bool = True,
    render_plot: bool = True,
) -> dict[str, Any]:
    """Command each gait in turn and record what the robot actually did (gait).

    One rollout per commanded gait, at a fixed velocity command, so the only
    thing that varies across rollouts is the commanded coordinate. That is what
    makes "the executed gait matches the command" a measurement.
    """
    from holo.eval.gait_control import evaluate_command_rollout

    rows: list[dict[str, Any]] = []
    for index, gait in enumerate(gaits):
        command = command_from_gait(gait)
        gait_tag = f"{tag}_{gait}"
        metrics = rollout_and_render(
            env,
            make_inference_fn,
            params,
            output_dir,
            gait_tag,
            seed=seed + 1_000 * (index + 1),
            steps=steps,
            render_stride=render_stride,
            fixed_command=(command_vx, 0.0, 0.0),
            gait_command=command.coordinates,
            gait_leg_phases=command.leg_phases,
            render_video=render_video,
            render_plot=render_plot,
        )
        logs = json.loads((output_dir / f"{gait_tag}_rollout.json").read_text())
        result = evaluate_command_rollout(
            logs,
            {
                "robot": env.config.robot,
                "seed": seed,
                **metrics,
            },
            command,
            interface="gait_coherence_feedback",
            match_scale=match_scale,
        )
        rows.append({"commanded_gait": gait, **result.to_dict(), **metrics})

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{tag}_gait_sweep.json").write_text(_strict_json(rows, indent=2))

    if render_plot and rows:
        names = [row["commanded_gait"] for row in rows]
        x = np.arange(len(rows))
        figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        axes[0].bar(x, [row["command_match"] for row in rows], color="#2a9d8f")
        axes[0].axhline(0.5, color="black", linestyle="--", linewidth=1)
        axes[0].set_ylabel("commanded-vs-executed match")
        axes[0].set_ylim(0.0, 1.05)
        axes[1].bar(
            x,
            [1.0 if row["gait_correct"] else 0.0 for row in rows],
            color=["#2a9d8f" if row["gait_correct"] else "#e76f51" for row in rows],
        )
        axes[1].set_ylabel("executed gait == commanded gait")
        axes[1].set_xticks(x, names)
        for axis in axes:
            axis.grid(axis="y", alpha=0.25)
        figure.suptitle(f"Gait command sweep: {tag}")
        figure.tight_layout()
        figure.savefig(
            output_dir / f"{tag}_gait_sweep.png", dpi=150, bbox_inches="tight"
        )
        plt.close(figure)

    survived = [row for row in rows if not row["fell"]]
    return {
        "gait_sweep": rows,
        "gait_command_accuracy": float(
            np.mean([row["gait_correct"] and not row["fell"] for row in rows])
        ),
        "gait_mean_command_match": float(
            np.mean([0.0 if row["fell"] else row["command_match"] for row in rows])
        ),
        "gait_fall_rate": float(np.mean([row["fell"] for row in rows])),
        "gait_mean_tracking_error": (
            float(np.mean([row["tracking_error"] for row in survived]))
            if survived
            else None
        ),
    }


def main() -> None:
    # The CLI exposes every experimental setting, so a launch command is a
    # complete record of its run.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", default="velocity", choices=["velocity", "primitive", "gait"]
    )
    parser.add_argument(
        "--gait-commands",
        nargs="+",
        default=list(CONTROLLED_GAITS),
        choices=list(COMMANDABLE_GAITS),
        help="gaits sampled as commands during gait-task training",
    )
    parser.add_argument("--gait-match-weight", type=float, default=2.0)
    parser.add_argument("--gait-match-scale", type=float, default=GAIT_MATCH_SCALE)
    parser.add_argument("--gait-transition-probability", type=float, default=0.50)
    parser.add_argument("--gait-intermediate-probability", type=float, default=0.25)
    parser.add_argument("--gait-transition-start-fraction", type=float, default=0.25)
    parser.add_argument("--gait-transition-duration-fraction", type=float, default=0.50)
    parser.add_argument("--robot", default="go1", choices=["go1", "go2", "anymal_c", "a1"])
    parser.add_argument(
        "--baseline",
        default="monolithic_mlp",
        choices=["monolithic_mlp", *STRUCTURED_BASELINES],
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--rollout-seed",
        type=int,
        default=None,
        help="Evaluation RNG seed; defaults to the training/source seed.",
    )
    parser.add_argument("--num-timesteps", type=int, default=50_000_000)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--episode-seconds", type=float, default=8.0)
    parser.add_argument("--forward-min", type=float, default=0.2)
    parser.add_argument("--forward-max", type=float, default=0.7)
    parser.add_argument("--lateral-max", type=float, default=0.0)
    parser.add_argument("--yaw-rate-max", type=float, default=0.0)
    parser.add_argument("--zero-command-probability", type=float, default=0.0)
    parser.add_argument(
        "--exteroception-mode",
        choices=("blind", "planar", "planar_height"),
        default="blind",
        help="course sensing factor; sighted modes require fresh checkpoints.",
    )
    parser.add_argument("--foot-clearance-weight", type=float, default=None)
    parser.add_argument("--target-foot-clearance-m", type=float, default=None)
    parser.add_argument("--clearance-minimum-support-feet", type=float, default=None)
    parser.add_argument("--exteroception-range-noise-std", type=float, default=0.015)
    parser.add_argument("--exteroception-dropout-probability", type=float, default=0.05)
    parser.add_argument(
        "--challenge-layout",
        type=Path,
        default=None,
        help="Content-addressed course C1-C5 layout JSON.",
    )
    parser.add_argument(
        "--randomized-waypoint-training",
        action="store_true",
        help=(
            "Sample a fresh body-relative waypoint every training episode and "
            "derive the velocity/yaw command from it."
        ),
    )
    parser.add_argument("--randomized-waypoint-min-range-m", type=float, default=1.0)
    parser.add_argument("--randomized-waypoint-max-range-m", type=float, default=6.0)
    parser.add_argument(
        "--randomized-waypoint-bearing-limit-deg", type=float, default=90.0
    )
    parser.add_argument(
        "--fixed-waypoint-training",
        action="store_true",
        help="Use one fixed body-forward waypoint per training episode.",
    )
    parser.add_argument("--fixed-waypoint-range-m", type=float, default=3.5)
    parser.add_argument("--evals", type=int, default=12)
    parser.add_argument(
        "--training-metrics-steps",
        type=int,
        default=0,
        help=(
            "Emit training episode metrics at this environment-step interval; "
            "0 retains evaluator-only history."
        ),
    )
    parser.add_argument("--eval-envs", type=int, default=64)
    parser.add_argument("--tag-suffix", default="")
    parser.add_argument(
        "--campaign-id",
        default="",
        help="Stable pairing key for source/target or stress evaluations.",
    )
    parser.add_argument(
        "--evaluation-role",
        choices=("none", "source", "target", "stress"),
        default="none",
    )
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-cost", type=float, default=1e-3)
    parser.add_argument("--reward-scaling", type=float, default=0.1)
    parser.add_argument(
        "--reward-profile",
        choices=SUPPORTED_REWARD_PROFILES,
        default=FULL_REWARD_PROFILE,
        help=(
            "Versioned reward contract. legacy_simple_v1 is the additive "
            "four-term simple-baseline comparison; full_v1 preserves existing behavior."
        ),
    )
    parser.add_argument(
        "--reward-clip-max",
        type=float,
        default=None,
        help=(
            "Per-step reward ceiling. Defaults to 20 for strict cold-start "
            "training and to the legacy value 10 otherwise."
        ),
    )
    parser.add_argument(
        "--curriculum-warmup-fraction",
        type=float,
        default=0.0,
        help=(
            "Fraction of --num-timesteps trained on open ground before the "
            "obstacle course is introduced. 0.0 (default) preserves the "
            "historical single-phase behaviour exactly. Requires "
            "--challenge-layout."
        ),
    )
    parser.add_argument("--unroll-length", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-minibatches", type=int, default=8)
    parser.add_argument("--updates-per-batch", type=int, default=2)
    parser.add_argument("--policy-hidden-size", type=int, default=128)
    parser.add_argument(
        "--expected-policy-parameter-count",
        type=int,
        help="Fail closed if the initialized policy differs from a reviewed capacity map.",
    )
    parser.add_argument(
        "--capacity-map-sha256",
        help="Reviewed crossed-arm capacity-map digest bound into the checkpoint.",
    )
    parser.add_argument("--value-hidden-size", type=int, default=128)
    parser.add_argument("--network-layers", type=int, default=2)
    parser.add_argument("--init-noise-std", type=float, default=0.3)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument(
        "--record-emergence-checkpoints",
        action="store_true",
        help=(
            "contact-checkpoint only: persist the seven registered policy snapshots. "
            "Requires the 8.192M budget and 17 callback epochs; ordinary Brax "
            "evaluation is skipped to save GPU time."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--render-steps", type=int, default=400)
    parser.add_argument("--render-stride", type=int, default=3)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--three-panel-render",
        action="store_true",
        help="Also emit the fixed-world/chase/top-down course presentation GIF.",
    )
    parser.add_argument(
        "--navigate-waypoints",
        action="store_true",
        help="Use the deterministic course waypoint command controller during rollout.",
    )
    parser.add_argument(
        "--no-rollout-plot",
        action="store_true",
        help="Keep rollout JSON and summary metrics but omit the per-run PNG.",
    )
    parser.add_argument(
        "--no-task-sweep",
        action="store_true",
        help=(
            "Keep the primary deterministic rollout but skip the auxiliary "
            "primitive/gait sweep. Useful for rapid checkpoint screening."
        ),
    )
    parser.add_argument("--render-only-params", type=Path, default=None)
    parser.add_argument(
        "--extract-emergence-checkpoints",
        type=Path,
        default=None,
        help=(
            "contact-checkpoint only: evaluate the checkpoint manifest in one process, "
            "reusing a single compiled fixed-command contact rollout."
        ),
    )
    parser.add_argument(
        "--evaluation-source-summary",
        type=Path,
        help="Bound training summary for a checkpoint evaluated without updates.",
    )
    parser.add_argument(
        "--diagnostic-controller-render",
        action="store_true",
        help=(
            "Allow a fresh, unquarantined deployment-controller checkpoint to be "
            "rendered as non-promotable pilot diagnostics. Forbidden for source, "
            "target, stress, scenario, and hardware-readiness evidence."
        ),
    )
    parser.add_argument(
        "--source-bound-scenario",
        choices=tuple(SCENARIO_PATCHES),
        help=(
            "Scenario evaluation: materialize the source summary's complete "
            "environment and apply only this registered scenario patch."
        ),
    )
    parser.add_argument(
        "--allow-privileged-observation-evaluation",
        action="store_true",
        help="C4-only: evaluate the same frozen checkpoint with simulator velocity slots unmasked.",
    )
    parser.add_argument("--restore-params", type=Path, default=None)
    parser.add_argument(
        "--restore-source-summary",
        type=Path,
        default=None,
        help="Content-addressed parent summary for a restore/fine-tune lineage.",
    )
    parser.add_argument(
        "--allow-reward-changing-finetune",
        action="store_true",
        help=(
            "Record and allow a reward-spec change while restoring a checkpoint. "
            "Forbidden for render-only/evaluation paths."
        ),
    )
    parser.add_argument(
        "--cold-start-parent-summary",
        type=Path,
        default=None,
        help=(
            "Verified strict-cold parent for a continuation. This records "
            "random origin without pretending the continuation itself was random."
        ),
    )
    parser.add_argument("--primitive-intensity-min", type=float, default=0.4)
    parser.add_argument("--primitive-intensity-max", type=float, default=1.0)
    parser.add_argument("--primitive-eval-intensity", type=float, default=0.8)
    parser.add_argument("--yaw-tracking-weight", type=float, default=None)
    parser.add_argument("--yaw-progress-weight", type=float, default=None)
    parser.add_argument("--yaw-rate-penalty-weight", type=float, default=None)
    parser.add_argument("--foot-slip-penalty-weight", type=float, default=None)
    parser.add_argument("--support-quality-weight", type=float, default=None)
    parser.add_argument(
        "--synchronized-contact-penalty-weight", type=float, default=None
    )
    parser.add_argument("--actuator-saturation-penalty-weight", type=float, default=None)
    parser.add_argument("--upright-weight", type=float, default=None)
    parser.add_argument(
        "--body-angular-velocity-penalty-weight", type=float, default=None
    )
    parser.add_argument("--height-weight", type=float, default=None)
    parser.add_argument("--linear-tracking-weight", type=float, default=None)
    parser.add_argument("--forward-progress-weight", type=float, default=None)
    parser.add_argument("--vertical-velocity-penalty-weight", type=float, default=None)
    parser.add_argument("--gait-prior-thigh-amplitude", type=float, default=0.18)
    parser.add_argument("--gait-prior-calf-amplitude", type=float, default=0.45)
    parser.add_argument("--gait-prior-frequency-hz", type=float, default=GAIT_FREQUENCY_HZ)
    parser.add_argument("--gait-prior-amplitude-scale", type=float, default=1.0)
    parser.add_argument(
        "--no-gait-prior",
        action="store_true",
        help="Remove all hand-coded gait offsets; required for strict cold start.",
    )
    parser.add_argument(
        "--no-phase-clock",
        action="store_true",
        help="Zero the phase channels so the policy must discover timing itself.",
    )
    parser.add_argument(
        "--hide-phase-clock-from-policy",
        action="store_true",
        help=(
            "Keep a deterministic CPG oscillator for nominal actions but zero its "
            "policy-facing phase channels. Required for the gait CPG residual."
        ),
    )
    parser.add_argument(
        "--include-angular-velocity",
        action="store_true",
        help="Add measured body angular velocity to each joint observation.",
    )
    parser.add_argument(
        "--include-contacts",
        action="store_true",
        help="Add one estimated foot-contact bit to each joint observation.",
    )
    parser.add_argument(
        "--include-linear-acceleration",
        action="store_true",
        help="Add normalized IMU specific force to the hardware observation.",
    )
    parser.add_argument("--observation-history-steps", type=int, default=1)
    parser.add_argument("--observation-mode", choices=["full", "real"], default="full")
    parser.add_argument("--observation-noise-std", type=float, default=0.0)
    parser.add_argument("--observation-noise-std-min", type=float, default=None)
    parser.add_argument("--observation-noise-std-max", type=float, default=None)
    parser.add_argument("--contact-dropout-probability", type=float, default=0.0)
    parser.add_argument(
        "--allow-contact-estimator-perturbation",
        action="store_true",
        help="C3-only override for registered contact sensor noise/dropout stress.",
    )
    parser.add_argument("--action-latency-steps", type=int, default=0)
    parser.add_argument("--action-latency-min-steps", type=int, default=None)
    parser.add_argument("--action-latency-max-steps", type=int, default=None)
    parser.add_argument("--motor-strength-scale", type=float, default=1.0)
    parser.add_argument(
        "--disabled-joint-index",
        type=int,
        default=None,
        help=(
            "Make one canonical actuator limp by setting its force range to zero; "
            "the policy command remains observable. "
            "Indices follow holo.tasks.velocity.JOINT_NAMES."
        ),
    )
    parser.add_argument(
        "--disabled-leg",
        choices=["FL", "FR", "RL", "RR"],
        help="Set all three actuator force ranges of one leg to zero in physics (cross-body arm).",
    )
    parser.add_argument(
        "--policy-action-scale",
        type=float,
        default=1.0,
        help="Static normalized action envelope, applied identically in every backend.",
    )
    parser.add_argument(
        "--deployment-controller",
        action="store_true",
        help="Use the shared action magnitude/slew/target controller; required for corrected scenario evaluation.",
    )
    parser.add_argument(
        "--actuator-gain-scale",
        type=float,
        default=1.0,
        help="Scale position-actuator proportional and damping gains.",
    )
    parser.add_argument("--friction-scale", type=float, default=1.0)
    parser.add_argument("--mass-scale", type=float, default=1.0)
    parser.add_argument("--added-payload-kg", type=float, default=0.0)
    parser.add_argument("--payload-placement", choices=tuple(PAYLOAD_PLACEMENTS), default="symmetric")
    parser.add_argument("--slope-degrees", type=float, default=0.0)
    # Non-flat values select procedural terrain; the default stays flat.
    parser.add_argument(
        "--terrain-profile",
        choices=(*TERRAIN_PROFILES, MIXED_TERRAIN_PROFILE),
        default="flat",
    )
    parser.add_argument("--terrain-seed", type=int, default=0)
    parser.add_argument(
        "--uniform-heightfield",
        action="store_true",
        help=(
            "express the floor as a heightfield even when flat. Required for every "
            "C5 arm so single-terrain and mixed policies share one floor."
        ),
    )
    parser.add_argument(
        "--terrain-bank-training-layouts",
        action="store_true",
        help=(
            "mixed arm only: give each bank member the frozen training layout its "
            "single-terrain counterpart uses. A mixed run cannot take a single "
            "--challenge-layout because it carries one course per member."
        ),
    )
    parser.add_argument(
        "--heading-locked-corridor", action="store_true",
        help="anti-bypass evaluation only: add fixed anti-bypass corridor walls.",
    )
    parser.add_argument("--obstacle-height-m", type=float, default=0.0)
    parser.add_argument("--contact-time-constant", type=float, default=None)
    parser.add_argument("--contact-damping-ratio", type=float, default=None)
    parser.add_argument("--domain-randomization", action="store_true")
    parser.add_argument("--dr-friction-min", type=float, default=0.55)
    parser.add_argument("--dr-friction-max", type=float, default=1.35)
    parser.add_argument("--dr-mass-scale-min", type=float, default=0.80)
    parser.add_argument("--dr-mass-scale-max", type=float, default=1.20)
    parser.add_argument("--dr-kp-scale-min", type=float, default=0.50)
    parser.add_argument("--dr-kp-scale-max", type=float, default=1.25)
    parser.add_argument("--dr-kd-scale-min", type=float, default=0.70)
    parser.add_argument("--dr-kd-scale-max", type=float, default=1.40)
    parser.add_argument("--dr-motor-force-scale-min", type=float, default=0.80)
    parser.add_argument("--dr-motor-force-scale-max", type=float, default=1.05)
    parser.add_argument("--dr-contact-time-constant-min", type=float, default=0.010)
    parser.add_argument("--dr-contact-time-constant-max", type=float, default=0.035)
    parser.add_argument("--dr-contact-damping-ratio-min", type=float, default=0.70)
    parser.add_argument("--dr-contact-damping-ratio-max", type=float, default=1.40)
    parser.add_argument("--rollout-command-vx", type=float, default=0.4)
    parser.add_argument("--rollout-command-vy", type=float, default=0.0)
    parser.add_argument("--rollout-command-yaw", type=float, default=0.0)
    args = parser.parse_args()
    if args.task == "gait" and tuple(args.gait_commands) != tuple(
        gait for gait in args.gait_commands if gait in CONTROLLED_GAITS
    ):
        raise ValueError("gait command training permits only trot, pace, and bound; pronk is readout-only")
    gait_training_schedule = {
        "pure_probability": 1.0
        - args.gait_transition_probability
        - args.gait_intermediate_probability,
        "intermediate_probability": args.gait_intermediate_probability,
        "transition_probability": args.gait_transition_probability,
        "transition_start_fraction": args.gait_transition_start_fraction,
        "transition_duration_fraction": args.gait_transition_duration_fraction,
        "state_continuous": True,
    }
    batch_size = args.batch_size or args.num_envs
    if (
        args.num_envs <= 0
        or args.num_minibatches <= 0
        or batch_size <= 0
        or args.unroll_length <= 0
        or args.updates_per_batch <= 0
        or args.num_timesteps <= 0
    ):
        raise ValueError(
            "num-timesteps, num-envs, batch-size, unroll-length, "
            "num-minibatches, and updates-per-batch must be positive"
        )
    if args.evals < 2 or args.eval_envs <= 0:
        raise ValueError("evals must be at least 2 and eval-envs must be positive")
    if args.training_metrics_steps < 0:
        raise ValueError("training-metrics-steps must be non-negative")
    finite_hyperparameters = {
        "learning-rate": args.learning_rate,
        "entropy-cost": args.entropy_cost,
        "reward-scaling": args.reward_scaling,
        "episode-seconds": args.episode_seconds,
    }
    if any(not np.isfinite(value) for value in finite_hyperparameters.values()):
        raise ValueError(f"training hyperparameters must be finite: {finite_hyperparameters}")
    if args.learning_rate <= 0.0 or args.entropy_cost < 0.0 or args.reward_scaling <= 0.0:
        raise ValueError(
            "learning-rate and reward-scaling must be positive; entropy-cost "
            "must be non-negative"
        )
    if args.episode_seconds <= 0.0:
        raise ValueError("episode-seconds must be positive")
    if (batch_size * args.num_minibatches) % args.num_envs != 0:
        raise ValueError(
            "batch-size * num-minibatches must be divisible by num-envs "
            f"({batch_size} * {args.num_minibatches} vs {args.num_envs})"
        )
    if args.forward_min > args.forward_max:
        raise ValueError("forward-min must not exceed forward-max")
    if args.lateral_max < 0.0 or args.yaw_rate_max < 0.0:
        raise ValueError("lateral-max and yaw-rate-max must be non-negative")
    if not 0.0 <= args.zero_command_probability <= 1.0:
        raise ValueError("zero-command-probability must lie in [0, 1]")
    if args.reward_profile == CHALLENGE_REWARD_PROFILE:
        frozen_command = (
            args.forward_min,
            args.forward_max,
            args.lateral_max,
            args.yaw_rate_max,
            args.zero_command_probability,
        )
        if frozen_command != (0.2, 0.8, 0.25, 0.6, 0.0):
            raise ValueError(
                "challenge_locomotion_v2 requires the frozen course command "
                "envelope (0.2, 0.8, 0.25, 0.6, 0.0)"
            )
        if not np.isclose(args.exteroception_range_noise_std, 0.015) or not np.isclose(
            args.exteroception_dropout_probability, 0.05
        ):
            raise ValueError("course exteroception noise/dropout values are frozen")
    rollout_seed = args.seed if args.rollout_seed is None else args.rollout_seed
    evaluation_source: dict[str, object] = {}
    evaluation_training_contract: dict[str, object] | None = None
    evaluation_training_observation_mode: str | None = None
    scenario_binding = None
    _scenario_config = _scenario_randomization = _scenario_controller = None
    if args.diagnostic_controller_render and (
        args.render_only_params is None
        or not args.deployment_controller
        or args.evaluation_source_summary is None
        or args.evaluation_role != "none"
        or args.source_bound_scenario is not None
    ):
        raise ValueError(
            "diagnostic controller rendering requires an unreviewed render-only "
            "controller source and cannot produce inferential evidence"
        )
    if args.render_only_params is not None:
        if (
            args.reward_profile == SIMPLE_REWARD_PROFILE
            and args.evaluation_source_summary is None
        ):
            raise ValueError(
                "simple-reward render-only evaluation requires its source summary"
            )
        if args.evaluation_source_summary is None and args.deployment_controller:
            raise ValueError(
                "deployment-controller render-only evaluation requires "
                "--evaluation-source-summary"
            )
        if args.evaluation_source_summary is not None:
            if args.deployment_controller and not args.diagnostic_controller_render:
                # Deployment-controller evaluations need a promoted source summary
                # whose SHA-256 is pinned in the artifact registry.
                require_content_addressed_promotable(args.evaluation_source_summary)
            else:
                # Fresh simulation outputs may not be registered yet; they only
                # must not be quarantined. The lineage checks below still run.
                require_not_quarantined(args.evaluation_source_summary)
            evaluation_source = json.loads(args.evaluation_source_summary.read_text())
            if evaluation_source.get("checkpoint_sha256") != sha256_file(args.render_only_params):
                raise ValueError("evaluation source summary does not bind render-only checkpoint")
            if "source_summary_path" in evaluation_source:
                historical_summary = Path(str(evaluation_source["source_summary_path"]))
                if (
                    not historical_summary.is_file()
                    or evaluation_source.get("source_summary_sha256")
                    != sha256_file(historical_summary)
                ):
                    raise ValueError("evaluation lineage does not bind its historical source summary")
                training_source = json.loads(historical_summary.read_text())
            else:
                # A newly trained summary binds its own checkpoint.
                training_source = evaluation_source
            if all(
                field in training_source
                for field in ("reward_profile", "reward_spec", "reward_spec_sha256")
            ):
                validate_reward_binding(
                    training_source,
                    expected_profile=(None if args.source_bound_scenario else args.reward_profile),
                )
            elif args.reward_profile != FULL_REWARD_PROFILE:
                raise ValueError(
                    "a simple-reward evaluation needs an explicit hashed reward lineage"
                )
            evaluation_training_contract = checkpoint_training_contract(training_source)
            evaluation_training_observation_mode = str(training_source["observation_mode"])
            if args.source_bound_scenario:
                if not args.deployment_controller or args.evaluation_role != "stress":
                    raise ValueError(
                        "scenario source-bound evaluation requires deployment-controller stress mode"
                    )
                if args.allow_privileged_observation_evaluation:
                    raise ValueError(
                        "scenario source-bound C4 selects a separately trained checkpoint; "
                        "it does not unmask a real-observation policy"
                    )
                scenario_binding = bind_scenario_environment(
                    evaluation_source, args.source_bound_scenario
                )
                _scenario_config, _scenario_randomization, _scenario_controller = (
                    materialize_scenario_mjx_config(scenario_binding)
                )
                network = policy_network_contract(evaluation_source)
                policy_layers = tuple(network["policy_hidden_layers"])
                value_layers = tuple(network["value_hidden_layers"])
                if (
                    not policy_layers
                    or len(set(policy_layers)) != 1
                    or (network["baseline"] in STRUCTURED_BASELINES and len(set(value_layers)) != 1)
                ):
                    raise ValueError("scenario source network has an unsupported nonuniform layout")
                # These values are read from the source summary, not from the
                # deployment-scenario launcher. The fixed command and rollout
                # seed remain evaluation inputs below.
                args.task = _scenario_config.task
                args.robot = _scenario_config.robot
                args.seed = int(evaluation_source["seed"])
                args.baseline = str(network["baseline"])
                args.network_layers = len(policy_layers)
                args.policy_hidden_size = policy_layers[0]
                args.value_hidden_size = value_layers[0]
                args.init_noise_std = float(network["init_noise_std"])
                args.reward_profile = _scenario_config.reward_config.reward_profile
                args.reward_clip_max = _scenario_config.reward_clip_max
                args.forward_min = _scenario_config.command_range.forward_min
                args.forward_max = _scenario_config.command_range.forward_max
                args.lateral_max = _scenario_config.command_range.lateral_max
                args.yaw_rate_max = _scenario_config.command_range.yaw_rate_max
                args.zero_command_probability = _scenario_config.command_range.zero_command_probability
                args.episode_seconds = _scenario_config.episode_seconds
                args.no_gait_prior = not _scenario_config.use_gait_prior
                args.no_phase_clock = not _scenario_config.use_phase_clock
                args.hide_phase_clock_from_policy = not _scenario_config.phase_clock_observed
                args.include_angular_velocity = _scenario_config.include_angular_velocity
                args.include_linear_acceleration = _scenario_config.include_linear_acceleration
                args.include_contacts = _scenario_config.include_contacts
                args.observation_history_steps = _scenario_config.observation_history_steps
                args.observation_mode = _scenario_config.observation_mode
                args.observation_noise_std = _scenario_config.observation_noise_std
                args.observation_noise_std_min = _scenario_config.observation_noise_std_min
                args.observation_noise_std_max = _scenario_config.observation_noise_std_max
                args.contact_dropout_probability = _scenario_config.contact_dropout_probability
                args.action_latency_steps = _scenario_config.action_latency_steps
                args.action_latency_min_steps = _scenario_config.action_latency_min_steps
                args.action_latency_max_steps = _scenario_config.action_latency_max_steps
                args.motor_strength_scale = _scenario_config.motor_strength_scale
                args.friction_scale = _scenario_config.friction_scale
                args.mass_scale = _scenario_config.mass_scale
                args.policy_action_scale = _scenario_config.policy_action_scale
            else:
                validate_render_only_evaluation_contract(evaluation_source, args)
            if args.deployment_controller:
                controller_payload = evaluation_source.get("deployment_controller")
                if not isinstance(controller_payload, dict):
                    raise ValueError("evaluation source lacks trained deployment controller")
                expected_controller = DeploymentControllerSpec(**controller_payload)
                if (
                    evaluation_source.get("deployment_controller_hash")
                    != expected_controller.digest()
                ):
                    raise ValueError("evaluation source controller payload/hash mismatch")
            if args.allow_privileged_observation_evaluation and args.observation_mode != "full":
                raise ValueError("privileged C4 override requires observation_mode=full")
    elif args.source_bound_scenario:
        raise ValueError("scenario source-bound evaluation requires --evaluation-source-summary")
    if args.source_bound_scenario and args.render_only_params is None:
        raise ValueError("scenario source-bound evaluation requires --render-only-params")
    if args.extract_emergence_checkpoints is not None and any(
        value is not None for value in (args.render_only_params, args.restore_params)
    ):
        raise ValueError("emergence extraction cannot also restore or render one checkpoint")
    random_weight_start = bool(
        args.restore_params is None
        and args.render_only_params is None
        and args.extract_emergence_checkpoints is None
    )
    restored_checkpoint_sha256: str | None = None
    restore_source: dict[str, object] = {}
    if args.restore_source_summary is not None:
        if args.restore_params is None:
            raise ValueError("restore-source-summary requires restore-params")
        restore_source = json.loads(args.restore_source_summary.read_text())
        if restore_source.get("checkpoint_sha256") != sha256_file(args.restore_params):
            raise ValueError("restore source summary does not bind restore checkpoint")
        restored_checkpoint_sha256 = sha256_file(args.restore_params)
        # A fine-tune may change the reward profile. The parent summary must
        # still be internally valid and bound to the restored checkpoint, but it
        # is not required to name the new profile.
        validate_reward_binding(
            restore_source,
            expected_profile=(
                None if args.allow_reward_changing_finetune else args.reward_profile
            ),
        )
    elif args.restore_params is not None and args.reward_profile == SIMPLE_REWARD_PROFILE:
        raise ValueError("simple-reward restore requires --restore-source-summary")
    # A direct cold start requires a graph policy, random weights, no render-only
    # path, no gait prior, and no phase clock.
    direct_cold_start = bool(
        args.baseline in STRUCTURED_BASELINES
        and args.restore_params is None
        and args.render_only_params is None
        and args.extract_emergence_checkpoints is None
        and args.no_gait_prior
        and args.no_phase_clock
    )
    # A safety continuation is allowed only when its parent summary proves a
    # direct random cold origin with the same graph baseline and observations.
    cold_start_lineage_verified = False
    if args.cold_start_parent_summary is not None:
        if args.restore_params is None:
            raise ValueError("cold-start-parent-summary requires restore-params")
        parent = json.loads(args.cold_start_parent_summary.read_text())
        restored_checkpoint_sha256 = sha256_file(args.restore_params)
        cold_start_lineage_verified = bool(
            parent.get("cold_start_graph_only") is True
            and parent.get("restore_params") is None
            and parent.get("use_gait_prior") is False
            and parent.get("use_phase_clock") is False
            and parent.get("include_angular_velocity") is True
            and parent.get("include_linear_acceleration", False)
            == args.include_linear_acceleration
            and parent.get("include_contacts", False) == args.include_contacts
            and int(parent.get("observation_history_steps", 1))
            == args.observation_history_steps
            and parent.get("observation_mode", "full") == args.observation_mode
            and parent.get("baseline") == args.baseline
            and parent.get("checkpoint_sha256") == restored_checkpoint_sha256
        )
        if not cold_start_lineage_verified:
            raise ValueError("cold-start parent summary failed provenance checks")
    elif args.restore_params is not None:
        restored_checkpoint_sha256 = sha256_file(args.restore_params)
    if random_weight_start:
        initialization_mode = "random"
    elif cold_start_lineage_verified:
        initialization_mode = "cold_start_continuation"
    elif args.restore_params is not None:
        initialization_mode = "restore"
    elif args.render_only_params is not None:
        initialization_mode = "render_only"
    elif args.extract_emergence_checkpoints is not None:
        initialization_mode = "checkpoint_series_evaluation"
    else:  # pragma: no cover - all parser modes are covered above
        raise RuntimeError("unable to classify policy initialization mode")
    cold_start_graph_only = bool(
        direct_cold_start
        or (
            cold_start_lineage_verified
            and args.baseline in STRUCTURED_BASELINES
            and args.no_gait_prior
            and args.no_phase_clock
        )
    )
    hardware_cold_start = bool(
        cold_start_graph_only
        and args.observation_mode == "real"
        and args.include_angular_velocity
        and args.include_linear_acceleration
        and args.include_contacts
        and args.observation_history_steps >= 2
        and args.domain_randomization
    )
    # The larger cold ceiling keeps lower-priority safety gradients visible once
    # straight and fast walking already earn a large positive reward.
    reward_clip_max = (
        float(args.reward_clip_max)
        if args.reward_clip_max is not None
        else (20.0 if cold_start_graph_only else 10.0)
    )
    if reward_clip_max <= 0.0:
        raise ValueError("reward-clip-max must be positive")

    ensure_brax_jax_compatibility()
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks
    from brax.training.agents.ppo import train as ppo_train

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag_suffix = args.tag_suffix
    if tag_suffix and not tag_suffix.startswith("_"):
        tag_suffix = f"_{tag_suffix}"
    robot_prefix = "" if args.robot == "go1" else f"{args.robot}_"
    task_prefix = "" if args.task == "velocity" else f"{args.task}_"
    tag = f"{robot_prefix}{task_prefix}{args.baseline}_mjx_seed{args.seed}{tag_suffix}"
    # Command and reward objects are immutable inputs to the environment, so
    # training code cannot change evaluation semantics mid-run.
    command_range = VelocityCommandRange(
        forward_min=args.forward_min,
        forward_max=args.forward_max,
        lateral_max=args.lateral_max,
        yaw_rate_max=args.yaw_rate_max,
        zero_command_probability=args.zero_command_probability,
        command_mode_weights=(
            (0.40, 0.20, 0.25, 0.15)
            if args.reward_profile == CHALLENGE_REWARD_PROFILE
            else (0.0, 0.0, 0.0, 1.0)
        ),
    )
    reward_config = replace(
        DEFAULT_REWARD_CONFIG,
        reward_profile=args.reward_profile,
        **(
            CHALLENGE_REWARD_OVERRIDES
            if args.reward_profile == CHALLENGE_REWARD_PROFILE
            else {}
        ),
    )
    reward_overrides = {
        key: value
        for key, value in {
            "yaw_tracking_weight": args.yaw_tracking_weight,
            "yaw_progress_weight": args.yaw_progress_weight,
            "yaw_rate_penalty_weight": args.yaw_rate_penalty_weight,
            "foot_slip_penalty_weight": args.foot_slip_penalty_weight,
            "support_quality_weight": args.support_quality_weight,
            "synchronized_contact_penalty_weight": (
                args.synchronized_contact_penalty_weight
            ),
            "actuator_saturation_penalty_weight": args.actuator_saturation_penalty_weight,
            "upright_weight": args.upright_weight,
            "body_angular_velocity_penalty_weight": (
                args.body_angular_velocity_penalty_weight
            ),
            "height_weight": args.height_weight,
            "linear_tracking_weight": args.linear_tracking_weight,
            "forward_progress_weight": args.forward_progress_weight,
            "vertical_velocity_penalty_weight": args.vertical_velocity_penalty_weight,
            "foot_clearance_weight": args.foot_clearance_weight,
            "target_foot_clearance_m": args.target_foot_clearance_m,
            "clearance_minimum_support_feet": args.clearance_minimum_support_feet,
        }.items()
        if value is not None
    }
    if reward_overrides and args.reward_profile in {
        SIMPLE_REWARD_PROFILE,
        CHALLENGE_REWARD_PROFILE,
    }:
        raise ValueError(
            "weight overrides are excluded from frozen non-historical reward profiles; "
            "remove the override flags"
        )
    if reward_overrides:
        reward_config = replace(reward_config, **reward_overrides)
    if scenario_binding is not None:
        assert _scenario_config is not None
        reward_config = _scenario_config.reward_config
    reward_spec, reward_spec_sha256 = reward_spec_and_digest(reward_config)
    for lineage_name, lineage in (
        ("evaluation", evaluation_source), ("restore", restore_source)
    ):
        if lineage and "reward_spec_sha256" in lineage:
            if lineage.get("reward_spec_sha256") != reward_spec_sha256:
                if (
                    lineage_name == "restore"
                    and args.allow_reward_changing_finetune
                    and args.restore_params is not None
                    and args.render_only_params is None
                ):
                    continue
                raise ValueError(
                    f"{lineage_name} reward specification differs from checkpoint source"
                )
    domain_randomization = DomainRandomizationConfig(
        enabled=args.domain_randomization,
        friction_min=args.dr_friction_min,
        friction_max=args.dr_friction_max,
        mass_scale_min=args.dr_mass_scale_min,
        mass_scale_max=args.dr_mass_scale_max,
        kp_scale_min=args.dr_kp_scale_min,
        kp_scale_max=args.dr_kp_scale_max,
        kd_scale_min=args.dr_kd_scale_min,
        kd_scale_max=args.dr_kd_scale_max,
        motor_force_scale_min=args.dr_motor_force_scale_min,
        motor_force_scale_max=args.dr_motor_force_scale_max,
        contact_time_constant_min=args.dr_contact_time_constant_min,
        contact_time_constant_max=args.dr_contact_time_constant_max,
        contact_damping_ratio_min=args.dr_contact_damping_ratio_min,
        contact_damping_ratio_max=args.dr_contact_damping_ratio_max,
    )
    if scenario_binding is not None:
        assert _scenario_randomization is not None
        domain_randomization = _scenario_randomization
    domain_randomization.validate()
    randomization_fn = make_domain_randomization_fn(domain_randomization)
    challenge_layout = None
    if args.challenge_layout is not None:
        from holo.course.layouts import layout_from_payload

        layout_document = json.loads(args.challenge_layout.read_text())
        layout_payload = layout_document.get("layout", layout_document)
        challenge_layout = layout_from_payload(layout_payload)
        declared_digest = layout_document.get("layout_sha256")
        if declared_digest is not None and declared_digest != challenge_layout.digest():
            raise ValueError("challenge layout digest mismatch")
    if (
        args.reward_profile == CHALLENGE_REWARD_PROFILE
        and challenge_layout is not None
        and args.render_only_params is None
    ):
        frozen_warmup = challenge_contract().training_curriculum.warmup_fraction
        if not math.isclose(
            args.curriculum_warmup_fraction, frozen_warmup, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "course challenge training must use the frozen curriculum warm-up "
                f"fraction {frozen_warmup}; received {args.curriculum_warmup_fraction}"
            )
    # One environment implementation serves every baseline so comparisons are
    # architectural rather than task-specific.
    env = MJXVelocityTrackingEnv(
        (_scenario_config if scenario_binding is not None else MJXVelocityConfig(
            task=args.task,
            robot=args.robot,
            command_range=command_range,
            reward_config=reward_config,
            reward_clip_max=reward_clip_max,
            episode_seconds=args.episode_seconds,
            primitive_intensity_min=args.primitive_intensity_min,
            primitive_intensity_max=args.primitive_intensity_max,
            observation_mode=args.observation_mode,
            observation_noise_std=args.observation_noise_std,
            observation_noise_std_min=args.observation_noise_std_min,
            observation_noise_std_max=args.observation_noise_std_max,
            contact_dropout_probability=args.contact_dropout_probability,
            action_latency_steps=args.action_latency_steps,
            action_latency_min_steps=args.action_latency_min_steps,
            action_latency_max_steps=args.action_latency_max_steps,
            motor_strength_scale=args.motor_strength_scale,
            disabled_joint_index=args.disabled_joint_index,
            disabled_leg=args.disabled_leg,
            policy_action_scale=args.policy_action_scale,
            deployment_controller_enabled=args.deployment_controller,
            actuator_gain_scale=args.actuator_gain_scale,
            friction_scale=args.friction_scale,
            mass_scale=args.mass_scale,
            added_payload_kg=args.added_payload_kg,
            payload_placement=args.payload_placement,
            slope_degrees=args.slope_degrees,
            terrain_profile=args.terrain_profile,
            terrain_seed=args.terrain_seed,
            uniform_heightfield=args.uniform_heightfield,
            # The mixed arm's bank holds one realization per member profile at
            # the run's own terrain seed, so it is paired with the specialists
            # rather than drawing an unrelated terrain population.
            terrain_bank_members=(
                tuple(
                    (profile, args.terrain_seed)
                    for profile in MIXED_TERRAIN_MEMBER_PROFILES
                )
                if args.terrain_profile == MIXED_TERRAIN_PROFILE
                else None
            ),
            terrain_bank_use_training_layouts=args.terrain_bank_training_layouts,
            heading_locked_corridor=args.heading_locked_corridor,
            obstacle_height_m=args.obstacle_height_m,
            exteroception_mode=args.exteroception_mode,
            exteroception_range_noise_std_m=args.exteroception_range_noise_std,
            exteroception_dropout_probability=args.exteroception_dropout_probability,
            challenge_layout=challenge_layout,
            randomized_waypoint_training=args.randomized_waypoint_training,
            randomized_waypoint_min_range_m=args.randomized_waypoint_min_range_m,
            randomized_waypoint_max_range_m=args.randomized_waypoint_max_range_m,
            randomized_waypoint_bearing_limit_rad=float(
                np.deg2rad(args.randomized_waypoint_bearing_limit_deg)
            ),
            fixed_waypoint_training=args.fixed_waypoint_training,
            fixed_waypoint_range_m=args.fixed_waypoint_range_m,
            contact_time_constant=args.contact_time_constant,
            contact_damping_ratio=args.contact_damping_ratio,
            use_gait_prior=not args.no_gait_prior,
            use_phase_clock=not args.no_phase_clock,
            phase_clock_observed=not (
                args.no_phase_clock or args.hide_phase_clock_from_policy
            ),
            include_angular_velocity=args.include_angular_velocity,
            include_linear_acceleration=args.include_linear_acceleration,
            include_contacts=args.include_contacts,
            observation_history_steps=args.observation_history_steps,
            gait_prior_thigh_amplitude=args.gait_prior_thigh_amplitude,
            gait_prior_calf_amplitude=args.gait_prior_calf_amplitude,
            gait_prior_frequency_hz=args.gait_prior_frequency_hz,
            gait_prior_amplitude_scale=args.gait_prior_amplitude_scale,
            gait_match_weight=args.gait_match_weight,
            gait_match_scale=args.gait_match_scale,
            gait_commands=tuple(args.gait_commands),
            gait_transition_probability=args.gait_transition_probability,
            gait_intermediate_probability=args.gait_intermediate_probability,
            gait_transition_start_fraction=args.gait_transition_start_fraction,
            gait_transition_duration_fraction=args.gait_transition_duration_fraction,
        ))
    )
    evaluation_environment = (
        scenario_binding.resulting_environment
        if scenario_binding is not None
        else mjx_evaluation_environment(
            env.config, domain_randomization, env._deployment_controller
        )
    )
    policy_observation_payload = observation_contract(
        env._deployment_controller,
        history_steps=env.config.observation_history_steps,
        observation_clip=env.config.observation_clip,
        specific_force_contract=SPECIFIC_FORCE_CONTRACT,
    )
    policy_observation_digest = observation_contract_digest(policy_observation_payload)
    if evaluation_source and args.deployment_controller:
        if evaluation_source.get("deployment_controller_hash") != env._deployment_controller.digest():
            raise ValueError("evaluation deployment controller differs from training")
    if evaluation_source and not args.allow_contact_estimator_perturbation:
        if evaluation_source.get("contact_estimator_hash") != env._contact_estimator.digest():
            raise ValueError("evaluation contact estimator differs from training")
    # The single-rollout artifact of a gait run is the first commanded gait, so
    # a gait tag always has a directly comparable nominal rollout next to its sweep.
    default_gait = command_from_gait(args.gait_commands[0]) if args.task == "gait" else None
    default_gait_command = default_gait.coordinates.tolist() if default_gait else None
    default_gait_leg_phases = default_gait.leg_phases if default_gait else None
    history: list[dict[str, float]] = []
    # A curriculum run calls ppo_train.train twice, and Brax restarts its step
    # counter at 0 for the second phase. This offset keeps the history step axis
    # monotonic across phases so learning curves stay correct. Single-phase runs
    # keep offset 0.
    step_offset = {"value": 0, "phase": 1}

    def progress(step: int, metrics: dict[str, Any]) -> None:
        row = {
            "step": float(step + step_offset["value"]),
            "curriculum_phase": step_offset["phase"],
            **_jsonable_metrics(metrics),
        }
        history.append(row)
        _atomic_write_text(
            args.output_dir / f"{tag}_history.json",
            _strict_json(history, indent=2),
        )
        interesting = {
            key: row[key]
            for key in row
            if key in ("step", "eval/episode_reward", "eval/episode_forward_velocity", "eval/episode_linear_tracking_error")
        }
        print(json.dumps(interesting, sort_keys=True), flush=True)

    checkpoint_dir = args.output_dir / f"{tag}_checkpoint"
    network_layers = max(1, args.network_layers)
    policy_layers = (args.policy_hidden_size,) * network_layers
    value_layers = (args.value_hidden_size,) * network_layers
    # Structured policies receive the canonical morphology graph; the monolithic
    # branch receives the same flat observation without graph message passing.
    if args.baseline in STRUCTURED_BASELINES:
        def network_factory(
            observation_size, action_size, preprocess_observations_fn
        ):
            return make_structured_ppo_networks(
                observation_size=observation_size,
                action_size=action_size,
                preprocess_observations_fn=preprocess_observations_fn,
                baseline=args.baseline,
                hidden_dimension=args.policy_hidden_size,
                embedding_dimension=args.policy_hidden_size,
                number_of_layers=network_layers,
                value_hidden_layers=value_layers,
                init_noise_std=args.init_noise_std,
                frame_observation_dimension=env.frame_observation_dimension,
            )
    else:
        def network_factory(
            observation_size, action_size, preprocess_observations_fn
        ):
            return ppo_networks.make_ppo_networks(
                observation_size=observation_size,
                action_size=action_size,
                preprocess_observations_fn=preprocess_observations_fn,
                policy_hidden_layer_sizes=policy_layers,
                value_hidden_layer_sizes=value_layers,
                init_noise_std=args.init_noise_std,
            )
    if (args.expected_policy_parameter_count is None) != (
        args.capacity_map_sha256 is None
    ):
        raise ValueError(
            "capacity map digest and expected policy parameter count must be supplied together"
        )
    if args.expected_policy_parameter_count is not None:
        if (
            not isinstance(args.capacity_map_sha256, str)
            or len(args.capacity_map_sha256) != 64
            or any(c not in "0123456789abcdef" for c in args.capacity_map_sha256)
        ):
            raise ValueError("capacity-matched training requires a lowercase map SHA-256")
        capacity_network = network_factory(
            observation_size=env.observation_size,
            action_size=env.action_size,
            preprocess_observations_fn=running_statistics.normalize,
        )
        capacity_params = capacity_network.policy_network.init(
            jax.random.PRNGKey(20260806)
        )
        initialized_policy_count = policy_parameter_count(capacity_params)
        if initialized_policy_count != args.expected_policy_parameter_count:
            raise ValueError(
                "initialized policy parameter count differs from the reviewed capacity map"
            )
    print(
        _strict_json(
            {
                "baseline": args.baseline,
                "task": args.task,
                "robot": args.robot,
                "seed": args.seed,
                "campaign_id": args.campaign_id,
                "evaluation_role": args.evaluation_role,
                "diagnostic_controller_render": args.diagnostic_controller_render,
                "num_timesteps": args.num_timesteps,
                "num_envs": args.num_envs,
                "forward_min": args.forward_min,
                "forward_max": args.forward_max,
                "lateral_max": args.lateral_max,
                "yaw_rate_max": args.yaw_rate_max,
                "zero_command_probability": args.zero_command_probability,
                "randomized_waypoint_training": args.randomized_waypoint_training,
                "randomized_waypoint_range_m": [
                    args.randomized_waypoint_min_range_m,
                    args.randomized_waypoint_max_range_m,
                ],
                "randomized_waypoint_bearing_limit_deg": (
                    args.randomized_waypoint_bearing_limit_deg
                ),
                "fixed_waypoint_training": args.fixed_waypoint_training,
                "fixed_waypoint_range_m": args.fixed_waypoint_range_m,
                "yaw_tracking_weight": args.yaw_tracking_weight,
                "yaw_progress_weight": reward_config.yaw_progress_weight,
                "yaw_rate_penalty_weight": reward_config.yaw_rate_penalty_weight,
                "foot_slip_penalty_weight": reward_config.foot_slip_penalty_weight,
            "foot_clearance_weight": reward_config.foot_clearance_weight,
            "target_foot_clearance_m": reward_config.target_foot_clearance_m,
            "clearance_minimum_support_feet": reward_config.clearance_minimum_support_feet,
                "support_quality_weight": reward_config.support_quality_weight,
                "synchronized_contact_penalty_weight": (
                    reward_config.synchronized_contact_penalty_weight
                ),
                "actuator_saturation_penalty_weight": reward_config.actuator_saturation_penalty_weight,
                "upright_weight": reward_config.upright_weight,
                "body_angular_velocity_penalty_weight": (
                    reward_config.body_angular_velocity_penalty_weight
                ),
                "height_weight": reward_config.height_weight,
                "linear_tracking_weight": reward_config.linear_tracking_weight,
                "forward_progress_weight": reward_config.forward_progress_weight,
                "vertical_velocity_penalty_weight": reward_config.vertical_velocity_penalty_weight,
                "gait_prior_thigh_amplitude": args.gait_prior_thigh_amplitude,
                "gait_prior_calf_amplitude": args.gait_prior_calf_amplitude,
                "gait_prior_frequency_hz": args.gait_prior_frequency_hz,
                "gait_prior_amplitude_scale": args.gait_prior_amplitude_scale,
                "gait_commands": list(args.gait_commands),
                "gait_match_weight": args.gait_match_weight,
                "gait_match_scale": args.gait_match_scale,
                "control_interface": (
                    "cpg_feedback_residual" if args.task == "gait" and not args.no_gait_prior
                    else "gait_coherence_feedback" if args.task == "gait" else None
                ),
                "gait_training_schedule": gait_training_schedule if args.task == "gait" else None,
                "use_gait_prior": not args.no_gait_prior,
                "use_phase_clock": not args.no_phase_clock,
                "phase_clock_observed": not (
                    args.no_phase_clock or args.hide_phase_clock_from_policy
                ),
                "include_angular_velocity": args.include_angular_velocity,
                "include_linear_acceleration": args.include_linear_acceleration,
                "include_contacts": args.include_contacts,
                "observation_history_steps": args.observation_history_steps,
                "cold_start_graph_only": cold_start_graph_only,
                "hardware_cold_start": hardware_cold_start,
                "cold_start_lineage_verified": cold_start_lineage_verified,
                "cold_start_parent_summary": (
                    str(args.cold_start_parent_summary)
                    if args.cold_start_parent_summary
                    else None
                ),
                "initialization_mode": initialization_mode,
                "reward_clip_max": reward_clip_max,
                "observation_mode": args.observation_mode,
                "observation_noise_std": args.observation_noise_std,
                "observation_noise_std_range": [
                    args.observation_noise_std_min,
                    args.observation_noise_std_max,
                ],
                "contact_dropout_probability": args.contact_dropout_probability,
                "contact_estimator": asdict(env._contact_estimator),
                "contact_estimator_hash": env._contact_estimator.digest(),
                "contact_measurement_source": contact_measurement_source(),
                "policy_observation_contract": policy_observation_payload,
                "policy_observation_contract_sha256": policy_observation_digest,
                "contact_estimator_perturbation": asdict(env._runtime_contact_estimator),
                "action_latency_steps": args.action_latency_steps,
                "action_latency_range_steps": [
                    args.action_latency_min_steps,
                    args.action_latency_max_steps,
                ],
                "motor_strength_scale": args.motor_strength_scale,
                "disabled_joint_index": args.disabled_joint_index,
                "disabled_leg": args.disabled_leg,
                "policy_action_scale": args.policy_action_scale,
                "deployment_controller_enabled": args.deployment_controller,
                "deployment_controller": asdict(env._deployment_controller) if args.deployment_controller else None,
                "deployment_controller_hash": env._deployment_controller.digest() if args.deployment_controller else None,
                "actuator_gain_scale": args.actuator_gain_scale,
                "friction_scale": args.friction_scale,
                "mass_scale": args.mass_scale,
                "added_payload_kg": args.added_payload_kg,
                "payload_placement": args.payload_placement,
                "slope_degrees": args.slope_degrees,
                "contact_time_constant": args.contact_time_constant,
                "contact_damping_ratio": args.contact_damping_ratio,
                **terrain_evidence(env),
                **rhmp_evidence(args.baseline),
                "domain_randomization": domain_randomization.to_dict(),
                "unroll_length": args.unroll_length,
                "batch_size": batch_size,
                "num_minibatches": args.num_minibatches,
                "updates_per_batch": args.updates_per_batch,
                "policy_hidden_layers": policy_layers,
                "value_hidden_layers": value_layers,
                "init_noise_std": args.init_noise_std,
            },
            sort_keys=True,
        ),
        flush=True,
    )

    if args.extract_emergence_checkpoints is not None:
        from holo.eval.emergence import (
            DEFAULT_EMERGENCE_SPEC,
            analyze_emergence_checkpoint,
            emergence_event,
        )

        records = json.loads(args.extract_emergence_checkpoints.read_text())
        if not isinstance(records, list) or not records:
            raise ValueError("emergence checkpoint manifest must be a non-empty list")
        ppo_network = network_factory(
            observation_size=env.observation_size,
            action_size=env.action_size,
            preprocess_observations_fn=running_statistics.normalize,
        )
        make_inference_fn = ppo_networks.make_inference_fn(ppo_network)
        evaluate_contacts = make_emergence_contact_collector(
            env,
            make_inference_fn,
            steps=DEFAULT_EMERGENCE_SPEC.rollout_steps,
            fixed_command=(DEFAULT_EMERGENCE_SPEC.command_vx_m_s, 0.0, 0.0),
        )
        checkpoints = []
        for row in sorted(records, key=lambda item: int(item["training_step"])):
            params_path = Path(str(row["params_path"]))
            if sha256_file(params_path) != row["params_sha256"]:
                raise ValueError(f"emergence checkpoint digest mismatch: {params_path}")
            with params_path.open("rb") as stream:
                checkpoint_params = pickle.load(stream)
            logs = evaluate_contacts(checkpoint_params, seed=rollout_seed + 70_000)
            measured = analyze_emergence_checkpoint(
                logs,
                training_step=int(row["training_step"]),
            )
            checkpoints.append({**row, **measured})
        result = {
            "hypothesis": "H15_time_to_persistent_gait" if args.reward_profile == FULL_REWARD_PROFILE else "H17_simple_reward_emergence",
            "robot": args.robot,
            "baseline": args.baseline,
            "seed": args.seed,
            "reward_profile": args.reward_profile,
            "checkpoint_manifest": str(args.extract_emergence_checkpoints),
            "checkpoints": checkpoints,
            "event": emergence_event(checkpoints, training_budget=8_192_000),
        }
        output_path = args.output_dir / f"{tag}_emergence.json"
        output_path.write_text(_strict_json(result, indent=2, sort_keys=True))
        print(_strict_json(result, indent=2))
        return

    # Render-only mode rebuilds the exact network and environment but never
    # updates weights, so fixed stress and transfer evaluations are comparable.
    if args.render_only_params is not None:
        with args.render_only_params.open("rb") as f:
            params = pickle.load(f)
        parameter_count = trainable_parameter_count(params)
        initialized_policy_count = policy_parameter_count(params)
        if (
            args.expected_policy_parameter_count is not None
            and initialized_policy_count != args.expected_policy_parameter_count
        ):
            raise ValueError(
                "initialized policy parameter count differs from the reviewed capacity map"
            )
        ppo_network = network_factory(
            observation_size=env.observation_size,
            action_size=env.action_size,
            preprocess_observations_fn=running_statistics.normalize,
        )
        make_inference_fn = ppo_networks.make_inference_fn(ppo_network)
        history_path = args.output_dir / f"{tag}_history.json"
        if history_path.exists():
            history = json.loads(history_path.read_text())
        rollout_metrics = {}
        if not args.no_render:
            rollout_metrics = rollout_and_render(
                env,
                make_inference_fn,
                params,
                args.output_dir,
                tag,
                seed=rollout_seed,
                steps=args.render_steps,
                render_stride=args.render_stride,
                fixed_command=(
                    args.rollout_command_vx,
                    args.rollout_command_vy,
                    args.rollout_command_yaw,
                ),
                gait_command=default_gait_command,
                gait_leg_phases=default_gait_leg_phases,
                render_video=not args.no_video,
                render_plot=not args.no_rollout_plot,
                three_panel_render=args.three_panel_render,
                navigate_waypoints=args.navigate_waypoints,
                scenario_contract=(
                    scenario_binding.provenance()["evaluation_scenario_contract"]
                    if scenario_binding is not None else None
                ),
            )
            if args.task == "primitive" and not args.no_task_sweep:
                rollout_metrics.update(
                    primitive_sweep_and_render(
                        env,
                        make_inference_fn,
                        params,
                        args.output_dir,
                        tag,
                        seed=rollout_seed,
                        steps=args.render_steps,
                        render_stride=args.render_stride,
                        intensity=args.primitive_eval_intensity,
                        render_video=not args.no_video,
                        render_plot=not args.no_rollout_plot,
                    )
                )
            if args.task == "gait" and not args.no_task_sweep:
                rollout_metrics.update(
                    gait_sweep_and_render(
                        env,
                        make_inference_fn,
                        params,
                        args.output_dir,
                        tag,
                        seed=rollout_seed,
                        steps=args.render_steps,
                        render_stride=args.render_stride,
                        gaits=args.gait_commands,
                        command_vx=args.rollout_command_vx,
                        match_scale=args.gait_match_scale,
                        render_video=not args.no_video,
                        render_plot=not args.no_rollout_plot,
                    )
                )
        save_history_plot(history, args.output_dir / f"{tag}_training.png")
        final_metrics = {
            key: value for key, value in (history[-1] if history else {}).items() if key != "step"
        }
        summary = {
            "tag": tag,
            "task": args.task,
            "robot": args.robot,
            "baseline": args.baseline,
            "backend": "mjx",
            "backend_version": {
                package: metadata.version(package)
                for package in ("mujoco", "brax", "jax")
            },
            "seed": args.seed,
            "rollout_seed": rollout_seed,
            "campaign_id": args.campaign_id,
            "evaluation_role": args.evaluation_role,
            "diagnostic_controller_render": args.diagnostic_controller_render,
            "num_timesteps": args.num_timesteps,
            "num_envs": args.num_envs,
            "episode_seconds": args.episode_seconds,
            "forward_min": args.forward_min,
            "forward_max": args.forward_max,
            "lateral_max": args.lateral_max,
            "yaw_rate_max": args.yaw_rate_max,
            "zero_command_probability": args.zero_command_probability,
            "randomized_waypoint_training": args.randomized_waypoint_training,
            "randomized_waypoint_min_range_m": args.randomized_waypoint_min_range_m,
            "randomized_waypoint_max_range_m": args.randomized_waypoint_max_range_m,
            "randomized_waypoint_bearing_limit_deg": (
                args.randomized_waypoint_bearing_limit_deg
            ),
            "fixed_waypoint_training": args.fixed_waypoint_training,
            "fixed_waypoint_range_m": args.fixed_waypoint_range_m,
            "exteroception_mode": args.exteroception_mode,
            "challenge_layout_path": (
                str(args.challenge_layout) if args.challenge_layout else None
            ),
            "challenge_layout_sha256": (
                challenge_layout.digest() if challenge_layout else None
            ),
            "evaluation_horizon_steps": args.render_steps,
            "evaluation_termination_contract": (
                "fixed_horizon_or_fall_or_course_completion_or_numerical_divergence"
                if args.navigate_waypoints
                else "fixed_horizon_or_fall"
            ),
            "primitive_eval_intensity": args.primitive_eval_intensity,
            "yaw_tracking_weight": args.yaw_tracking_weight,
            "yaw_progress_weight": reward_config.yaw_progress_weight,
            "yaw_rate_penalty_weight": reward_config.yaw_rate_penalty_weight,
            "foot_slip_penalty_weight": reward_config.foot_slip_penalty_weight,
            "foot_clearance_weight": reward_config.foot_clearance_weight,
            "target_foot_clearance_m": reward_config.target_foot_clearance_m,
            "clearance_minimum_support_feet": reward_config.clearance_minimum_support_feet,
            "support_quality_weight": reward_config.support_quality_weight,
            "synchronized_contact_penalty_weight": (
                reward_config.synchronized_contact_penalty_weight
            ),
            "actuator_saturation_penalty_weight": reward_config.actuator_saturation_penalty_weight,
            "upright_weight": reward_config.upright_weight,
            "body_angular_velocity_penalty_weight": (
                reward_config.body_angular_velocity_penalty_weight
            ),
            "height_weight": reward_config.height_weight,
            "linear_tracking_weight": reward_config.linear_tracking_weight,
            "forward_progress_weight": reward_config.forward_progress_weight,
            "vertical_velocity_penalty_weight": reward_config.vertical_velocity_penalty_weight,
            "gait_prior_thigh_amplitude": args.gait_prior_thigh_amplitude,
            "gait_prior_calf_amplitude": args.gait_prior_calf_amplitude,
            "gait_prior_frequency_hz": args.gait_prior_frequency_hz,
            "gait_prior_amplitude_scale": args.gait_prior_amplitude_scale,
            "gait_commands": list(args.gait_commands),
            "gait_match_weight": args.gait_match_weight,
            "gait_match_scale": args.gait_match_scale,
            "control_interface": (
                "cpg_feedback_residual" if args.task == "gait" and not args.no_gait_prior
                else "gait_coherence_feedback" if args.task == "gait" else None
            ),
            "gait_training_schedule": gait_training_schedule if args.task == "gait" else None,
            "use_gait_prior": not args.no_gait_prior,
            "use_phase_clock": not args.no_phase_clock,
            "phase_clock_observed": not (
                args.no_phase_clock or args.hide_phase_clock_from_policy
            ),
            "include_angular_velocity": args.include_angular_velocity,
            "include_linear_acceleration": args.include_linear_acceleration,
            "include_contacts": args.include_contacts,
            "specific_force_contract": SPECIFIC_FORCE_CONTRACT,
            "observation_history_steps": args.observation_history_steps,
            "cold_start_graph_only": cold_start_graph_only,
            "hardware_cold_start": hardware_cold_start,
            "cold_start_lineage_verified": cold_start_lineage_verified,
            "cold_start_parent_summary": (
                str(args.cold_start_parent_summary)
                if args.cold_start_parent_summary
                else None
            ),
            "initialization_mode": initialization_mode,
            "reward_clip_max": reward_clip_max,
            "reward_profile": args.reward_profile,
            "reward_spec": reward_spec,
            "reward_spec_sha256": reward_spec_sha256,
            **(
                challenge_contract(
                    height_scan=args.exteroception_mode == "planar_height"
                ).binding()
                if args.reward_profile == CHALLENGE_REWARD_PROFILE
                else {}
            ),
            "observation_mode": args.observation_mode,
            "observation_noise_std": args.observation_noise_std,
            "observation_noise_std_range": [
                args.observation_noise_std_min,
                args.observation_noise_std_max,
            ],
            "contact_dropout_probability": args.contact_dropout_probability,
            "contact_estimator": asdict(env._contact_estimator),
            "contact_estimator_hash": env._contact_estimator.digest(),
            "contact_estimator_perturbation": asdict(env._runtime_contact_estimator),
            "action_latency_steps": args.action_latency_steps,
            "action_latency_range_steps": [
                args.action_latency_min_steps,
                args.action_latency_max_steps,
            ],
            "motor_strength_scale": args.motor_strength_scale,
            "disabled_joint_index": args.disabled_joint_index,
            "disabled_leg": args.disabled_leg,
            "policy_action_scale": args.policy_action_scale,
            "deployment_controller_enabled": args.deployment_controller,
            "deployment_controller": (
                asdict(env._deployment_controller) if args.deployment_controller else None
            ),
            "deployment_controller_hash": (
                env._deployment_controller.digest() if args.deployment_controller else None
            ),
            "actuator_gain_scale": args.actuator_gain_scale,
            "friction_scale": args.friction_scale,
            "mass_scale": args.mass_scale,
            "added_payload_kg": args.added_payload_kg,
            "payload_placement": args.payload_placement,
            "slope_degrees": args.slope_degrees,
            "contact_time_constant": args.contact_time_constant,
            "contact_damping_ratio": args.contact_damping_ratio,
            **terrain_evidence(env),
            **rhmp_evidence(args.baseline),
            "domain_randomization": domain_randomization.to_dict(),
            "rollout_command_vx": args.rollout_command_vx,
            "rollout_command_vy": args.rollout_command_vy,
            "rollout_command_yaw": args.rollout_command_yaw,
            "restore_params": str(args.render_only_params),
            "checkpoint_sha256": sha256_file(args.render_only_params),
            "trainable_parameter_count": parameter_count,
            "model_path": str(env.robot_spec.model_path),
            "model_sha256": sha256_file(env.robot_spec.model_path),
            "robot_asset_tree_sha256": robot_asset_tree_sha256(),
            "mjx_evaluation_environment": evaluation_environment,
            "policy_observation_contract": policy_observation_payload,
            "policy_observation_contract_sha256": policy_observation_digest,
            "observation_contract": {
                "mode": args.observation_mode,
                "include_angular_velocity": args.include_angular_velocity,
                "include_linear_acceleration": args.include_linear_acceleration,
                "include_contacts": args.include_contacts,
                "history_steps": args.observation_history_steps,
                "frame_dimension": env.frame_observation_dimension,
                "specific_force_contract": SPECIFIC_FORCE_CONTRACT,
                "exteroception_contract": (
                    EXTEROCEPTION_CONTRACT_VERSION
                    if args.exteroception_mode != "blind" else None
                ),
                "exteroception_mode": args.exteroception_mode,
            },
            "runtime_parameters": {
                "control_hz": 1.0 / float(env.dt),
                "episode_seconds": args.episode_seconds,
                "command_vx": args.rollout_command_vx,
                "command_vy": args.rollout_command_vy,
                "command_yaw": args.rollout_command_yaw,
                "terrain_height_contract": env._terrain_height_contract,
                "terrain_profile": env._applied_terrain.profile.name,
                "terrain_seed": env._applied_terrain.seed,
                "terrain_profile_sha256": env._applied_terrain.digest,
            },
            **code_provenance(),
            **course_scheduler_provenance(),
            "training_config": {
                "learning_rate": args.learning_rate,
                "entropy_cost": args.entropy_cost,
                "reward_scaling": args.reward_scaling,
                "unroll_length": args.unroll_length,
                "batch_size": batch_size,
                "num_minibatches": args.num_minibatches,
                "updates_per_batch": args.updates_per_batch,
                "eval_envs": min(args.eval_envs, args.num_envs),
                "training_metrics_steps": args.training_metrics_steps,
                "policy_hidden_layers": list(policy_layers),
                "value_hidden_layers": list(value_layers),
                "init_noise_std": args.init_noise_std,
                "save_checkpoint": args.save_checkpoint,
            },
            "group_action": (
                "signed_physical_klein_four" if args.baseline.startswith("eq_")
                else "wrong_unsigned_cyclic_four" if args.baseline.startswith("wrong_group_")
                else "none"
            ),
            "group_normalizer": (
                "group-orbit-symmetrized-v1"
                if args.baseline.startswith(("eq_", "wrong_group_")) else "not_applicable"
            ),
            "hardware_torque_limits_nm": [
                float(value) for value in env.robot_spec.torque_limit_nm
            ],
            "wall_clock_seconds": None,
            "final_metrics": final_metrics,
            **rollout_metrics,
        }
        if evaluation_source:
            for field in (
                "hardware_cold_start",
                "cold_start_graph_only",
                "cold_start_lineage_verified",
                "cold_start_parent_summary",
                "initialization_mode",
            ):
                summary[field] = evaluation_source.get(field)
            summary["source_summary_path"] = str(args.evaluation_source_summary)
            summary["source_summary_sha256"] = sha256_file(args.evaluation_source_summary)
            summary["checkpoint_training_contract"] = evaluation_training_contract
            summary["checkpoint_training_contract_hash"] = contract_digest(
                evaluation_training_contract or {}
            )
            summary["checkpoint_training_observation_mode"] = (
                evaluation_training_observation_mode
            )
        rollout_path = args.output_dir / f"{tag}_rollout.json"
        if not rollout_path.is_file():
            raise RuntimeError("render-only evaluation did not retain its rollout evidence")
        summary["rollout_file"] = rollout_path.name
        summary["rollout_sha256"] = sha256_file(rollout_path)
        if scenario_binding is not None:
            # Required raw-row fields for the deployment-scenario builder. They
            # bind the exact source, declared treatment, and resulting
            # configuration without relying on launcher defaults.
            summary.update(scenario_binding.provenance())
            summary["source_bound_scenario"] = scenario_binding.scenario
        _atomic_write_text(
            args.output_dir / f"{tag}_summary.json",
            _strict_json(summary, indent=2),
        )
        print(_strict_json(summary, indent=2))
        return

    # Training begins from random parameters or an explicitly recorded
    # checkpoint; cold lineage validation above decides whether restore is valid.
    restore_params = None
    if args.restore_params is not None:
        with args.restore_params.open("rb") as f:
            restore_params = pickle.load(f)

    emergence_records: list[dict[str, object]] = []
    emergence_target_steps: tuple[int, ...] = ()
    if args.record_emergence_checkpoints:
        from holo.eval.emergence import (
            DEFAULT_CHECKPOINT_STEPS,
            DEFAULT_EMERGENCE_SPEC,
            emergence_checkpoint_steps,
        )

        # The grid is derived from the budget rather than hard-coded. At
        # (8_192_000, 17) it returns the default grid exactly; any other budget
        # gets a log-spaced grid on exact evaluator boundaries, so longer runs
        # can be instrumented too.
        emergence_target_steps = emergence_checkpoint_steps(
            args.num_timesteps, args.evals
        )
        is_registered_grid = emergence_target_steps == DEFAULT_CHECKPOINT_STEPS
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            checkpoint_dir / "emergence_spec.json",
            _strict_json(
                {
                    **DEFAULT_EMERGENCE_SPEC.payload(),
                    "checkpoint_steps": list(emergence_target_steps),
                    "num_timesteps": args.num_timesteps,
                    "evals": args.evals,
                    # Distinguishes a longer run from the default 8.192M-step grid.
                    "matches_registered_grid": is_registered_grid,
                },
                indent=2,
                sort_keys=True,
            ),
        )

    def persist_emergence_params(current_step, _make_policy, current_params) -> None:
        """Checkpoint callback: snapshot parameters at fixed steps, never evaluate.

        Keeping rollout evaluation out of PPO avoids recompiling a simulator at
        every callback and makes checkpoint recording almost free in GPU-hours.
        The later extractor builds one compiled fixed-command evaluator and
        reuses it for all seven snapshots.
        """
        step = int(current_step)
        if step not in emergence_target_steps:
            return
        path = checkpoint_dir / f"emergence_step{step:08d}_params.pkl"
        _atomic_pickle_dump(path, current_params)
        record = {"training_step": step, "params_path": str(path), "params_sha256": sha256_file(path)}
        emergence_records.append(record)
        _atomic_write_text(
            checkpoint_dir / "emergence_checkpoints.json",
            _strict_json(emergence_records, indent=2, sort_keys=True),
        )

    curriculum_spec = None
    curriculum_plan = None
    if args.curriculum_warmup_fraction > 0.0:
        if not 0.0 < args.curriculum_warmup_fraction < 1.0:
            raise ValueError("--curriculum-warmup-fraction must lie in (0, 1)")
        if challenge_layout is None:
            raise ValueError(
                "--curriculum-warmup-fraction requires --challenge-layout: the "
                "warm-up phase is defined as the same task with the course removed"
            )
        if args.record_emergence_checkpoints:
            raise ValueError(
                "--curriculum-warmup-fraction cannot be combined with "
                "--record-emergence-checkpoints: the registered emergence "
                "boundaries assume one continuous training phase"
            )
        curriculum_plan = plan_exact_brax_curriculum(
            total_timesteps=args.num_timesteps,
            warmup_fraction=args.curriculum_warmup_fraction,
            total_evals=args.evals,
            batch_size=batch_size,
            unroll_length=args.unroll_length,
            num_minibatches=args.num_minibatches,
        )
        curriculum_spec = {
            "schema": "holo-locomotion-curriculum-v1",
            "warmup_fraction": args.curriculum_warmup_fraction,
            **curriculum_plan.to_dict(),
            "warmup_task": "identical contract with challenge_layout removed",
            "course_task": "frozen challenge layout",
            # Brax's public restore hook transfers policy/value/normalizer
            # parameters, not optimizer moments. Record this explicitly so a
            # two-stage run cannot be mistaken for uninterrupted PPO.
            "optimizer_state_reinitialized_between_phases": True,
            "policy_parameters_transferred_between_phases": True,
            "value_parameters_transferred_between_phases": True,
            "observation_normalizer_transferred_between_phases": True,
            "observation_normalizer_updates_during_course_phase": True,
            # Do not replay the warm-up phase's stochastic reset/randomization
            # stream when geometry is introduced.
            "course_seed_offset": (
                challenge_contract().training_curriculum.course_seed_offset
            ),
            "rationale": (
                "obstacle-contact and fall penalties are live from step 0, so a "
                "policy that cannot yet stand is punished for touching the course; "
                "the warm-up phase lets locomotion form before the course is added"
            ),
        }

    start = time.time()

    # Brax PPO owns vectorization and optimization; this wrapper owns experiment
    # identity, network fairness, rollout metrics, and artifact persistence.
    def _run_training(
        environment, timesteps, restore, evals, checkpoint_path, *, training_seed
    ):
        return ppo_train.train(
            environment=environment,
            num_timesteps=timesteps,
            num_envs=args.num_envs,
            episode_length=round(args.episode_seconds / float(env.dt)),
            action_repeat=1,
            learning_rate=args.learning_rate,
            entropy_cost=args.entropy_cost,
            discounting=0.99,
            unroll_length=args.unroll_length,
            batch_size=batch_size,
            num_minibatches=args.num_minibatches,
            num_updates_per_batch=args.updates_per_batch,
            normalize_observations=True,
            reward_scaling=args.reward_scaling,
            clipping_epsilon=0.2,
            gae_lambda=0.95,
            max_grad_norm=1.0,
            randomization_fn=randomization_fn,
            wrap_env_fn=full_state_training_wrap,
            network_factory=network_factory,
            seed=training_seed,
            num_evals=evals,
            num_eval_envs=min(args.eval_envs, args.num_envs),
            deterministic_eval=True,
            log_training_metrics=args.training_metrics_steps > 0,
            training_metrics_steps=(
                args.training_metrics_steps or None
            ),
            progress_fn=progress,
            run_evals=not args.record_emergence_checkpoints,
            policy_params_fn=persist_emergence_params,
            save_checkpoint_path=checkpoint_path,
            restore_params=restore,
        )

    # Orbax rejects a relative checkpoint path ("Checkpoint path should be
    # absolute"), and --output-dir is normally given relative to the repo root.
    # Resolved only here so every recorded artifact path elsewhere keeps its
    # existing relative form.
    save_path = str(checkpoint_dir.resolve()) if args.save_checkpoint else None
    if curriculum_spec is None:
        make_inference_fn, params, metrics = _run_training(
            env,
            args.num_timesteps,
            restore_params,
            args.evals,
            save_path,
            training_seed=args.seed,
        )
    else:
        assert curriculum_plan is not None
        # Phase 1 removes the obstacle course so the policy can learn to stand
        # and walk before anything penalises it for touching an obstacle. A
        # policy that cannot yet stand, placed in a cluttered course with
        # obstacle-contact and fall penalties live from step 0, tends to settle
        # on standing still and touching nothing.
        warmup_env = MJXVelocityTrackingEnv(
            replace(env.config, challenge_layout=None)
        )
        if warmup_env.observation_size != env.observation_size:
            raise ValueError(
                "curriculum phases disagree on observation size "
                f"({warmup_env.observation_size} vs {env.observation_size}); "
                "parameters could not transfer between phases"
            )
        print(
            f"[curriculum] phase 1/2: {curriculum_spec['warmup_timesteps']:,} steps "
            "on open ground (no obstacle course)",
            flush=True,
        )
        _, warmup_params, warmup_metrics = _run_training(
            warmup_env,
            curriculum_plan.warmup_timesteps,
            restore_params,
            curriculum_plan.warmup_evals,
            None,
            training_seed=args.seed,
        )
        validate_finite_training_outputs(warmup_params, warmup_metrics)
        print(
            f"[curriculum] phase 2/2: {curriculum_spec['course_timesteps']:,} steps "
            "on the obstacle course",
            flush=True,
        )
        # Continue the step axis rather than restarting it at 0.  The exact
        # phase planner makes the requested and observed boundary identical;
        # checking the callback keeps a future Brax rounding change from
        # breaking the fixed 25/75 phase split.
        observed_warmup_steps = (
            int(history[-1]["step"]) if history else curriculum_spec["warmup_timesteps"]
        )
        if observed_warmup_steps != curriculum_plan.warmup_timesteps:
            raise RuntimeError(
                "warm-up budget drifted despite preflight planning: observed "
                f"{observed_warmup_steps}, expected {curriculum_plan.warmup_timesteps}"
            )
        step_offset["value"] = observed_warmup_steps
        step_offset["phase"] = 2
        curriculum_spec["observed_warmup_steps"] = observed_warmup_steps
        make_inference_fn, params, metrics = _run_training(
            env,
            curriculum_plan.course_timesteps,
            warmup_params,
            curriculum_plan.course_evals,
            save_path,
            training_seed=(
                args.seed + challenge_contract().training_curriculum.course_seed_offset
            ),
        )
        curriculum_spec = {
            **curriculum_spec,
            "warmup_final_metrics": _jsonable_metrics(warmup_metrics),
        }
    wall_clock = time.time() - start
    validate_finite_training_outputs(params, metrics)
    observed_total_steps = int(history[-1]["step"]) if history else 0
    if observed_total_steps < args.num_timesteps:
        raise RuntimeError(
            "Brax reported fewer environment steps than requested: "
            f"{observed_total_steps} < {args.num_timesteps}"
        )
    if curriculum_plan is not None and observed_total_steps != args.num_timesteps:
        raise RuntimeError(
            "exact curriculum budget drifted despite preflight planning: "
            f"observed {observed_total_steps}, expected {args.num_timesteps}"
        )
    if curriculum_spec is not None:
        curriculum_spec["observed_total_timesteps"] = observed_total_steps
    final_metrics = _jsonable_metrics(metrics)
    rollout_metrics = {}
    produced_checkpoint_path = args.output_dir / f"{tag}_params.pkl"
    _atomic_pickle_dump(produced_checkpoint_path, params)
    produced_checkpoint_sha256 = sha256_file(produced_checkpoint_path)
    checkpoint_contract_path = args.output_dir / f"{tag}_params.contract.json"
    _atomic_write_text(
        checkpoint_contract_path,
        _strict_json(
            {
                "schema_version": 1,
                "checkpoint_file": produced_checkpoint_path.name,
                "checkpoint_sha256": produced_checkpoint_sha256,
                "reward_profile": args.reward_profile,
                "reward_spec": reward_spec,
                "reward_spec_sha256": reward_spec_sha256,
                "robot_asset_tree_sha256": robot_asset_tree_sha256(),
                **(
                    challenge_contract().binding()
                    if args.reward_profile == CHALLENGE_REWARD_PROFILE
                    else {}
                ),
            },
            indent=2,
            sort_keys=True,
        ),
    )
    parameter_count = trainable_parameter_count(params)
    initialized_policy_count = policy_parameter_count(params)
    if (
        args.expected_policy_parameter_count is not None
        and initialized_policy_count != args.expected_policy_parameter_count
    ):
        raise ValueError(
            "initialized policy parameter count differs from the reviewed capacity map"
        )
    if not args.no_render:
        rollout_metrics = rollout_and_render(
            env,
            make_inference_fn,
            params,
            args.output_dir,
            tag,
            seed=rollout_seed,
            steps=args.render_steps,
            render_stride=args.render_stride,
                fixed_command=(
                    args.rollout_command_vx,
                    args.rollout_command_vy,
                    args.rollout_command_yaw,
                ),
            gait_command=default_gait_command,
            gait_leg_phases=default_gait_leg_phases,
            render_video=not args.no_video,
            render_plot=not args.no_rollout_plot,
            three_panel_render=args.three_panel_render,
            navigate_waypoints=args.navigate_waypoints,
        )
        if args.task == "primitive" and not args.no_task_sweep:
            rollout_metrics.update(
                primitive_sweep_and_render(
                    env,
                    make_inference_fn,
                    params,
                    args.output_dir,
                    tag,
                    seed=rollout_seed,
                    steps=args.render_steps,
                    render_stride=args.render_stride,
                    intensity=args.primitive_eval_intensity,
                    render_video=not args.no_video,
                    render_plot=not args.no_rollout_plot,
                )
            )
        if args.task == "gait" and not args.no_task_sweep:
            rollout_metrics.update(
                gait_sweep_and_render(
                    env,
                    make_inference_fn,
                    params,
                    args.output_dir,
                    tag,
                    seed=rollout_seed,
                    steps=args.render_steps,
                    render_stride=args.render_stride,
                    gaits=args.gait_commands,
                    command_vx=args.rollout_command_vx,
                    match_scale=args.gait_match_scale,
                    render_video=not args.no_video,
                    render_plot=not args.no_rollout_plot,
                )
            )

    save_history_plot(history, args.output_dir / f"{tag}_training.png")
    # The summary repeats all provenance and environment choices so a result can
    # be checked without relying on a launch script or terminal log.
    summary = {
        "tag": tag,
        "task": args.task,
        "robot": args.robot,
        "baseline": args.baseline,
        "backend": "mjx",
        "backend_version": {
            package: metadata.version(package)
            for package in ("mujoco", "brax", "jax")
        },
        "seed": args.seed,
        "rollout_seed": rollout_seed,
        "campaign_id": args.campaign_id,
        "evaluation_role": args.evaluation_role,
        "diagnostic_controller_render": args.diagnostic_controller_render,
        "num_timesteps": args.num_timesteps,
        "observed_num_timesteps": observed_total_steps,
        "num_envs": args.num_envs,
        # PPO shape. The throughput summarizer checks that every probe point
        # shares one training shape before it will publish a budget, so the shape
        # must be recorded here.
        "batch_size": args.batch_size,
        "num_minibatches": args.num_minibatches,
        "unroll_length": args.unroll_length,
        "updates_per_batch": args.updates_per_batch,
        "evals": args.evals,
        "save_checkpoint": bool(args.save_checkpoint),
        "episode_seconds": args.episode_seconds,
        "forward_min": args.forward_min,
        "forward_max": args.forward_max,
        "lateral_max": args.lateral_max,
        "yaw_rate_max": args.yaw_rate_max,
        "zero_command_probability": args.zero_command_probability,
        "randomized_waypoint_training": args.randomized_waypoint_training,
        "randomized_waypoint_min_range_m": args.randomized_waypoint_min_range_m,
        "randomized_waypoint_max_range_m": args.randomized_waypoint_max_range_m,
        "randomized_waypoint_bearing_limit_deg": (
            args.randomized_waypoint_bearing_limit_deg
        ),
        "fixed_waypoint_training": args.fixed_waypoint_training,
        "fixed_waypoint_range_m": args.fixed_waypoint_range_m,
        "command_mode_weights": list(command_range.command_mode_weights),
        "exteroception_mode": args.exteroception_mode,
        "exteroception_range_noise_std_m": args.exteroception_range_noise_std,
        "exteroception_dropout_probability": args.exteroception_dropout_probability,
        "challenge_layout_path": str(args.challenge_layout) if args.challenge_layout else None,
        "challenge_layout_sha256": challenge_layout.digest() if challenge_layout else None,
        "primitive_eval_intensity": args.primitive_eval_intensity,
        "yaw_tracking_weight": args.yaw_tracking_weight,
        "yaw_progress_weight": reward_config.yaw_progress_weight,
        "yaw_rate_penalty_weight": reward_config.yaw_rate_penalty_weight,
        "foot_slip_penalty_weight": reward_config.foot_slip_penalty_weight,
            "foot_clearance_weight": reward_config.foot_clearance_weight,
            "target_foot_clearance_m": reward_config.target_foot_clearance_m,
            "clearance_minimum_support_feet": reward_config.clearance_minimum_support_feet,
        "support_quality_weight": reward_config.support_quality_weight,
        "synchronized_contact_penalty_weight": (
            reward_config.synchronized_contact_penalty_weight
        ),
        "actuator_saturation_penalty_weight": reward_config.actuator_saturation_penalty_weight,
        "upright_weight": reward_config.upright_weight,
        "body_angular_velocity_penalty_weight": (
            reward_config.body_angular_velocity_penalty_weight
        ),
        "height_weight": reward_config.height_weight,
        "linear_tracking_weight": reward_config.linear_tracking_weight,
        "forward_progress_weight": reward_config.forward_progress_weight,
        "vertical_velocity_penalty_weight": reward_config.vertical_velocity_penalty_weight,
        "gait_prior_thigh_amplitude": args.gait_prior_thigh_amplitude,
        "gait_prior_calf_amplitude": args.gait_prior_calf_amplitude,
        "gait_prior_frequency_hz": args.gait_prior_frequency_hz,
        "gait_prior_amplitude_scale": args.gait_prior_amplitude_scale,
        "gait_commands": list(args.gait_commands),
        "gait_match_weight": args.gait_match_weight,
        "gait_match_scale": args.gait_match_scale,
        "control_interface": (
            "cpg_feedback_residual" if args.task == "gait" and not args.no_gait_prior
            else "gait_coherence_feedback" if args.task == "gait" else None
        ),
        "gait_training_schedule": gait_training_schedule if args.task == "gait" else None,
        "use_gait_prior": not args.no_gait_prior,
        "use_phase_clock": not args.no_phase_clock,
        "phase_clock_observed": not (
            args.no_phase_clock or args.hide_phase_clock_from_policy
        ),
        "include_angular_velocity": args.include_angular_velocity,
        "include_linear_acceleration": args.include_linear_acceleration,
        "include_contacts": args.include_contacts,
        "specific_force_contract": SPECIFIC_FORCE_CONTRACT,
        "observation_history_steps": args.observation_history_steps,
        "cold_start_graph_only": cold_start_graph_only,
        "hardware_cold_start": hardware_cold_start,
        "cold_start_lineage_verified": cold_start_lineage_verified,
        "cold_start_parent_summary": (
            str(args.cold_start_parent_summary)
            if args.cold_start_parent_summary
            else None
        ),
        "initialization_mode": initialization_mode,
        "reward_clip_max": reward_clip_max,
        "reward_profile": args.reward_profile,
        "reward_spec": reward_spec,
        "reward_spec_sha256": reward_spec_sha256,
        "reward_changing_finetune": bool(
            args.allow_reward_changing_finetune
            and bool(restore_source)
            and restore_source.get("reward_spec_sha256") != reward_spec_sha256
        ),
        **(
            challenge_contract(
                height_scan=args.exteroception_mode == "planar_height"
            ).binding()
            if args.reward_profile == CHALLENGE_REWARD_PROFILE
            else {}
        ),
        "observation_mode": args.observation_mode,
        "observation_noise_std": args.observation_noise_std,
        "observation_noise_std_range": [
            args.observation_noise_std_min,
            args.observation_noise_std_max,
        ],
        "contact_dropout_probability": args.contact_dropout_probability,
        "contact_estimator": asdict(env._contact_estimator),
        "contact_estimator_hash": env._contact_estimator.digest(),
        "contact_estimator_perturbation": asdict(env._runtime_contact_estimator),
        "contact_measurement_source": contact_measurement_source(),
        "action_latency_steps": args.action_latency_steps,
        "action_latency_range_steps": [
            args.action_latency_min_steps,
            args.action_latency_max_steps,
        ],
        "motor_strength_scale": args.motor_strength_scale,
        "disabled_joint_index": args.disabled_joint_index,
        "disabled_leg": args.disabled_leg,
        "policy_action_scale": args.policy_action_scale,
        "deployment_controller_enabled": args.deployment_controller,
        "deployment_controller": (
            asdict(env._deployment_controller) if args.deployment_controller else None
        ),
        "deployment_controller_hash": (
            env._deployment_controller.digest() if args.deployment_controller else None
        ),
        "actuator_gain_scale": args.actuator_gain_scale,
        "friction_scale": args.friction_scale,
        "mass_scale": args.mass_scale,
        "added_payload_kg": args.added_payload_kg,
        "payload_placement": args.payload_placement,
        "slope_degrees": args.slope_degrees,
        "contact_time_constant": args.contact_time_constant,
        "contact_damping_ratio": args.contact_damping_ratio,
        **terrain_evidence(env),
        **rhmp_evidence(args.baseline),
        "domain_randomization": domain_randomization.to_dict(),
        "rollout_command_vx": args.rollout_command_vx,
        "rollout_command_vy": args.rollout_command_vy,
        "rollout_command_yaw": args.rollout_command_yaw,
        "restore_params": str(args.restore_params) if args.restore_params else None,
        "checkpoint_file": produced_checkpoint_path.name,
        "checkpoint_sha256": produced_checkpoint_sha256,
        "action_size": env.action_size,
        "trainable_parameter_count": parameter_count,
        "policy_parameter_count": initialized_policy_count,
        "expected_policy_parameter_count": args.expected_policy_parameter_count,
        "capacity_map_sha256": args.capacity_map_sha256,
        "restored_checkpoint_sha256": restored_checkpoint_sha256,
        "restore_source_summary_path": (
            str(args.restore_source_summary) if args.restore_source_summary else None
        ),
        "restore_source_summary_sha256": (
            sha256_file(args.restore_source_summary)
            if args.restore_source_summary else None
        ),
        "checkpoint_contract_path": str(checkpoint_contract_path),
        "checkpoint_contract_sha256": sha256_file(checkpoint_contract_path),
        "model_path": str(env.robot_spec.model_path),
        "model_sha256": sha256_file(env.robot_spec.model_path),
        "robot_asset_tree_sha256": robot_asset_tree_sha256(),
        "mjx_evaluation_environment": evaluation_environment,
        "policy_observation_contract": policy_observation_payload,
        "policy_observation_contract_sha256": policy_observation_digest,
        "observation_contract": {
            "mode": args.observation_mode,
            "include_angular_velocity": args.include_angular_velocity,
            "include_linear_acceleration": args.include_linear_acceleration,
            "include_contacts": args.include_contacts,
            "history_steps": args.observation_history_steps,
            "frame_dimension": env.frame_observation_dimension,
            "specific_force_contract": SPECIFIC_FORCE_CONTRACT,
            "exteroception_contract": (
                EXTEROCEPTION_CONTRACT_VERSION
                if args.exteroception_mode != "blind" else None
            ),
            "exteroception_mode": args.exteroception_mode,
        },
        "runtime_parameters": {
            "control_hz": 1.0 / float(env.dt),
            "episode_seconds": args.episode_seconds,
            "command_vx": args.rollout_command_vx,
            "command_vy": args.rollout_command_vy,
            "command_yaw": args.rollout_command_yaw,
            "terrain_height_contract": env._terrain_height_contract,
            "terrain_profile": env._applied_terrain.profile.name,
            "terrain_seed": env._applied_terrain.seed,
            "terrain_profile_sha256": env._applied_terrain.digest,
        },
        **code_provenance(),
        **course_scheduler_provenance(),
        "training_config": {
            "learning_rate": args.learning_rate,
            "entropy_cost": args.entropy_cost,
            "reward_scaling": args.reward_scaling,
            "discounting": 0.99,
            "gae_lambda": 0.95,
            "clipping_epsilon": 0.2,
            "maximum_gradient_norm": 1.0,
            "unroll_length": args.unroll_length,
            "batch_size": batch_size,
            "num_minibatches": args.num_minibatches,
            "updates_per_batch": args.updates_per_batch,
            "evals": args.evals,
            "eval_envs": min(args.eval_envs, args.num_envs),
            "training_metrics_steps": args.training_metrics_steps,
            "normalize_observations": True,
            "normalizer_mode": "welford",
            "autoreset_contract": "holo-full-recurrent-state-v1",
            "termination_bootstrap_contract": (
                "brax-0.14-termination-no-bootstrap-truncation-trace-mask"
            ),
            "policy_hidden_layers": list(policy_layers),
            "value_hidden_layers": list(value_layers),
            "init_noise_std": args.init_noise_std,
            "save_checkpoint": args.save_checkpoint,
        },
        "group_action": (
            "signed_physical_klein_four" if args.baseline.startswith("eq_")
            else "wrong_unsigned_cyclic_four" if args.baseline.startswith("wrong_group_")
            else "none"
        ),
        "group_normalizer": (
            "group-orbit-symmetrized-v1"
            if args.baseline.startswith(("eq_", "wrong_group_")) else "not_applicable"
        ),
        "hardware_torque_limits_nm": [
            float(value) for value in env.robot_spec.torque_limit_nm
        ],
        "wall_clock_seconds": wall_clock,
        # Null for single-phase runs, so a curriculum run is never mistaken for
        # a single-phase one.
        "training_curriculum": curriculum_spec,
        "final_metrics": final_metrics,
        **rollout_metrics,
    }
    # The architecture is emitted once by the checkpoint producer.  Consumers
    # reconstruct solely from this content-addressed payload, never CLI defaults.
    summary["policy_network_contract"] = policy_network_contract(summary)
    summary["policy_network_contract_sha256"] = canonical_digest(
        summary["policy_network_contract"]
    )
    _atomic_write_text(
        checkpoint_contract_path,
        _strict_json(
            {
                "schema_version": 2,
                "checkpoint_file": produced_checkpoint_path.name,
                "checkpoint_sha256": produced_checkpoint_sha256,
                "reward_profile": args.reward_profile,
                "reward_spec": reward_spec,
                "reward_spec_sha256": reward_spec_sha256,
                "robot_asset_tree_sha256": robot_asset_tree_sha256(),
                "policy_network_contract": summary["policy_network_contract"],
                "policy_network_contract_sha256": summary["policy_network_contract_sha256"],
                "policy_parameter_count": summary["policy_parameter_count"],
                "expected_policy_parameter_count": summary[
                    "expected_policy_parameter_count"
                ],
                "capacity_map_sha256": summary["capacity_map_sha256"],
                **course_scheduler_provenance(),
                **(
                    challenge_contract(
                        height_scan=args.exteroception_mode == "planar_height"
                    ).binding()
                    if args.reward_profile == CHALLENGE_REWARD_PROFILE
                    else {}
                ),
            },
            indent=2,
            sort_keys=True,
        ),
    )
    summary["checkpoint_contract_sha256"] = sha256_file(checkpoint_contract_path)
    training_contract = checkpoint_training_contract(summary)
    summary["checkpoint_training_contract"] = training_contract
    summary["checkpoint_training_contract_hash"] = contract_digest(training_contract)
    summary["checkpoint_training_observation_mode"] = args.observation_mode
    _atomic_write_text(
        args.output_dir / f"{tag}_summary.json",
        _strict_json(summary, indent=2),
    )
    print(_strict_json(summary, indent=2))


if __name__ == "__main__":
    main()
