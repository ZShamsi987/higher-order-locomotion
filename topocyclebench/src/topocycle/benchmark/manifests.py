"""Experiment reproducibility metadata collection."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from topocycle.models.results import ExperimentManifest


def environment_metadata() -> dict[str, Any]:
    """Collect OS, Python, and direct dependency versions."""
    packages = [
        "topocyclebench",
        "numpy",
        "scipy",
        "pandas",
        "pyarrow",
        "matplotlib",
        "typer",
        "PyYAML",
        "Jinja2",
    ]
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed-as-distribution"
    return {
        "platform": platform.platform(),
        "operating_system": platform.system(),
        "machine": platform.machine(),
        "python": sys.version,
        "python_executable": sys.executable,
        "dependencies": versions,
    }


def git_commit(path: Path) -> str | None:
    """Return the containing Git commit when available."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or None


def stable_hash(value: Any) -> str:
    """Hash JSON-compatible input deterministically."""
    payload = json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def create_manifest(
    experiment_id: str,
    configuration: dict[str, Any],
    descriptors: list[dict[str, Any]],
    seeds: list[int],
    *,
    repository_path: Path,
    input_dataset_hash: str | None = None,
) -> ExperimentManifest:
    """Create a fully populated experiment manifest."""
    try:
        version = importlib.metadata.version("topocyclebench")
    except importlib.metadata.PackageNotFoundError:
        version = "0.1.0+source"
    environment = environment_metadata()
    return ExperimentManifest(
        experiment_id,
        version,
        datetime.now(UTC).isoformat(),
        environment,
        configuration,
        descriptors,
        seeds,
        input_dataset_hash or stable_hash(configuration),
        git_commit(repository_path),
    )
