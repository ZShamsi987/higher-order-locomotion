# Repository and robot-asset paths, resolved relative to this file so every run
# finds the same models regardless of the working directory.
from __future__ import annotations

import hashlib
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MENAGERIE_ROOT = Path(
    os.environ.get("HOLO_MENAGERIE_DIR", PROJECT_ROOT / "third_party" / "mujoco_menagerie")
)
GO1_MODEL_PATH = MENAGERIE_ROOT / "unitree_go1/scene.xml"
GO2_MODEL_PATH = MENAGERIE_ROOT / "unitree_go2/scene_mjx.xml"
ANYMAL_C_MODEL_PATH = (
    MENAGERIE_ROOT / "anybotics_anymal_c/scene_mjx.xml"
)
A1_MODEL_PATH = MENAGERIE_ROOT / "unitree_a1/scene.xml"

REQUIRED_ROBOT_ASSET_DIRECTORIES = (
    "unitree_go1",
    "unitree_go2",
    "anybotics_anymal_c",
    "unitree_a1",
)

ROBOT_MODEL_PATHS = {
    "go1": GO1_MODEL_PATH,
    "go2": GO2_MODEL_PATH,
    "anymal_c": ANYMAL_C_MODEL_PATH,
    "a1": A1_MODEL_PATH,
}


def robot_asset_tree_sha256(root: Path = MENAGERIE_ROOT) -> str:
    """Content-address every required robot asset without metadata dependence."""
    digest = hashlib.sha256()
    files = []
    for directory in REQUIRED_ROBOT_ASSET_DIRECTORIES:
        candidate = root / directory
        if not candidate.is_dir() or candidate.is_symlink():
            raise FileNotFoundError(f"required robot asset directory missing: {candidate}")
        directory_files = []
        for path in candidate.rglob("*"):
            # Reject directory symlinks as well as file symlinks.  Filtering
            # through is_file() first would silently omit a symlinked directory
            # even though an XML include or mesh path could still traverse it.
            if path.is_symlink():
                raise ValueError(f"robot asset tree must not contain symlinks: {path}")
            if path.is_file():
                directory_files.append(path)
        if not directory_files:
            raise FileNotFoundError(f"required robot asset directory is empty: {candidate}")
        files.extend(directory_files)
    for path in sorted(files, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root).as_posix().encode()
        digest.update(relative + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def require_go1_model_path() -> Path:
    """Return the Go1 MuJoCo model path or raise a clear setup error."""
    if not GO1_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Unitree Go1 MuJoCo model not found at "
            f"{GO1_MODEL_PATH}. Run scripts/fetch_robot_models.sh before "
            "running simulator demos or environment tests."
        )
    return GO1_MODEL_PATH


def require_robot_model_path(robot: str) -> Path:
    """Return a supported MuJoCo/MJX model path with a useful setup error."""
    try:
        path = ROBOT_MODEL_PATHS[robot]
    except KeyError as exc:
        raise ValueError(
            f"unknown robot {robot!r}; available robots: {tuple(ROBOT_MODEL_PATHS)}"
        ) from exc
    if not path.exists():
        raise FileNotFoundError(
            f"{robot} MuJoCo model not found at {path}. Run "
            "scripts/fetch_robot_models.sh before running simulation."
        )
    return path
