"""Obstacle-course (challenge suite) contracts and evaluation instruments.

The package does not depend on JAX or Brax, so every contract, layout, gate,
and estimator can be checked on CPU before any GPU training run.
"""

from holo.course.cross_terrain import (
    CROSS_TERRAIN_PROFILES,
    CrossTerrainMatrix,
    build_cross_terrain_matrix,
    render_matrix,
    select_viable_doses,
)
from holo.course.solvability import (
    LayoutSolvability,
    Solvability,
    assess_layout,
    audit_dose_series,
    render_dose_audit,
    required_foot_clearance_m,
    scorable_dose_indices,
)
from holo.course.turn_symmetry import (
    DirectionalThresholds,
    TurnSymmetryContrast,
    directional_thresholds,
    group_rollouts_by_direction,
    turn_symmetry_contrast,
    turn_symmetry_report,
)
from holo.course.contract import (
    CHALLENGE_CONTRACT_VERSION,
    EXTEROCEPTION_CONTRACT_VERSION,
    ChallengeContract,
    CommandMode,
    ExteroceptionSpec,
    challenge_contract,
)

__all__ = [
    "CHALLENGE_CONTRACT_VERSION",
    "CROSS_TERRAIN_PROFILES",
    "CrossTerrainMatrix",
    "DirectionalThresholds",
    "build_cross_terrain_matrix",
    "render_matrix",
    "select_viable_doses",
    "LayoutSolvability",
    "Solvability",
    "assess_layout",
    "audit_dose_series",
    "render_dose_audit",
    "required_foot_clearance_m",
    "scorable_dose_indices",
    "TurnSymmetryContrast",
    "directional_thresholds",
    "group_rollouts_by_direction",
    "turn_symmetry_contrast",
    "turn_symmetry_report",
    "EXTEROCEPTION_CONTRACT_VERSION",
    "ChallengeContract",
    "CommandMode",
    "ExteroceptionSpec",
    "challenge_contract",
]
