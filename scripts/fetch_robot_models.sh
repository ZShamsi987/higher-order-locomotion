#!/usr/bin/env bash
# Fetch the Unitree Go1, Go2, A1 and ANYmal-C models from MuJoCo Menagerie,
# pinned to the revision every experiment in this repository was run against.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${HOLO_MENAGERIE_DIR:-$ROOT/third_party/mujoco_menagerie}"
REVISION=71f066ad0be9cd271f7ed58c030243ef157af9f4

if [ -f "$DEST/unitree_go2/scene_mjx.xml" ]; then
  echo "robot models already present in $DEST"
  exit 0
fi

mkdir -p "$(dirname "$DEST")"
git clone --quiet --filter=blob:none --no-checkout \
  https://github.com/google-deepmind/mujoco_menagerie.git "$DEST"
git -C "$DEST" sparse-checkout set unitree_go1 unitree_go2 unitree_a1 anybotics_anymal_c
git -C "$DEST" checkout --quiet "$REVISION"
echo "robot models ready in $DEST"
