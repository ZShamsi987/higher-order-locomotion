"""Fail-closed evidence status and provenance helpers."""
from __future__ import annotations

from enum import StrEnum
import hashlib
import json
from pathlib import Path
from typing import Mapping


class ArtifactStatus(StrEnum):
    VALID = "VALID"
    VALID_LIMITED_SCOPE = "VALID_LIMITED_SCOPE"
    NEGATIVE_RESULT = "NEGATIVE_RESULT"
    SUPERSEDED = "SUPERSEDED"
    INVALID_PROTOCOL = "INVALID_PROTOCOL"
    SYNTHETIC_ONLY = "SYNTHETIC_ONLY"
    PENDING_RERUN = "PENDING_RERUN"
    HISTORICAL_DO_NOT_PROMOTE = "HISTORICAL_DO_NOT_PROMOTE"


class EvidenceKind(StrEnum):
    """Evidence modality; simulation must never be labelled physical/robot."""

    REAL_ROBOT_ROLLOUT = "REAL_ROBOT_ROLLOUT"
    PHYSICS_SIMULATION_ROLLOUT = "PHYSICS_SIMULATION_ROLLOUT"
    SYNTHETIC_CONTACT_TEST = "SYNTHETIC_CONTACT_TEST"
    IMPLEMENTATION_TEST = "IMPLEMENTATION_TEST"
    HISTORICAL_ANALYSIS = "HISTORICAL_ANALYSIS"


PROMOTABLE = frozenset({ArtifactStatus.VALID, ArtifactStatus.VALID_LIMITED_SCOPE,
                        ArtifactStatus.NEGATIVE_RESULT})
REGISTRY_PATH = Path(__file__).resolve().parents[1] / "ARTIFACT_STATUS.json"
REPOSITORY_ROOT = REGISTRY_PATH.parent


def validate_clean_code_provenance(
    value: Mapping[str, object] | object, *, label: str = "code provenance"
) -> dict[str, object]:
    """Require a reproducible committed source state at evaluation boundaries."""
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} is missing")
    required = {"code_commit", "code_dirty", "source_tree_sha256"}
    if set(value) != required:
        raise ValueError(f"{label} must contain exactly {sorted(required)}")
    commit, tree = str(value["code_commit"]), str(value["source_tree_sha256"])
    if value["code_dirty"] is not False:
        raise ValueError(f"{label} must be clean")
    if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
        raise ValueError(f"{label} has an invalid commit SHA-1")
    if len(tree) != 64 or any(character not in "0123456789abcdef" for character in tree):
        raise ValueError(f"{label} has an invalid source-tree SHA-256")
    return dict(value)


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, Mapping[str, object]]:
    payload = json.loads(path.read_text())
    if int(payload.get("schema_version", 0)) != 1:
        raise ValueError("unsupported artifact-status registry schema")
    return dict(payload["artifacts"])


def record_for(path: str | Path, *, registry: Mapping[str, Mapping[str, object]] | None = None) -> Mapping[str, object]:
    candidate = Path(path)
    try:
        key = candidate.resolve().relative_to(REPOSITORY_ROOT.resolve()).as_posix()
    except ValueError:
        key = str(candidate).replace("\\", "/")
    records = registry if registry is not None else load_registry()
    try:
        return records[key]
    except KeyError as exc:
        raise PermissionError(f"unregistered evidence cannot be promoted: {key}") from exc


def require_promotable(
    path: str | Path, *, real_robot: bool = False
) -> Mapping[str, object]:
    record = record_for(path)
    status = ArtifactStatus(str(record["status"]))
    if status not in PROMOTABLE:
        raise PermissionError(f"{path} is {status}; canonical builders must reject it")
    try:
        kind = EvidenceKind(str(record["evidence_kind"]))
    except (KeyError, ValueError) as exc:
        raise PermissionError(f"{path} has an invalid evidence kind") from exc
    if real_robot and kind is not EvidenceKind.REAL_ROBOT_ROLLOUT:
        raise PermissionError(f"{path} is not real-robot rollout evidence")
    return record


def require_not_quarantined(
    path: str | Path, *, real_robot: bool = False
) -> Mapping[str, object] | None:
    """Reject explicitly bad registry entries while allowing fresh raw outputs.

    Builders use this for newly generated summaries/rollouts before a human has
    registered every raw file.  If the artifact has no registry row, protocol and
    lineage checks still run.  If it does have a row, the status and evidence
    kind must be promotable.
    """
    try:
        return require_promotable(path, real_robot=real_robot)
    except PermissionError as exc:
        if "unregistered evidence cannot be promoted" in str(exc):
            return None
        raise


def require_content_addressed_promotable(
    path: str | Path, *, real_robot: bool = False
) -> Mapping[str, object]:
    """Require promotion plus an immutable registry SHA-256 binding."""
    record = require_promotable(path, real_robot=real_robot)
    expected = str(record.get("sha256", ""))
    candidate = Path(path)
    if not candidate.is_file():
        raise PermissionError(f"promoted evidence file is missing: {path}")
    actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if len(expected) != 64 or expected != actual:
        raise PermissionError(
            f"{path} is not bound to its exact SHA-256 in ARTIFACT_STATUS.json"
        )
    return record
