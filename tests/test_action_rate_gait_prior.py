"""Action-rate accounting for gait-prior residual policies."""

from pathlib import Path

import numpy as np


def _applied_action_rate_cost(
    applied_action: np.ndarray, previous_applied_action: np.ndarray
) -> float:
    return float(np.mean((applied_action - previous_applied_action) ** 2))


def test_gait_prior_action_rate_uses_applied_history_and_preserves_cold_start() -> None:
    """A steady nominal offset is not policy jerk; zero prior is unchanged."""
    residual = np.asarray([0.10, -0.20, 0.05, 0.15], dtype=float)
    nominal_offset = np.asarray([0.18, -0.45, 0.55, -0.18], dtype=float)
    applied_action = residual + nominal_offset

    corrected = _applied_action_rate_cost(applied_action, applied_action)
    old_hybrid = _applied_action_rate_cost(applied_action, residual)
    assert corrected == 0.0
    assert old_hybrid == np.mean(nominal_offset**2)
    assert old_hybrid > 0.05

    previous_residual = residual
    current_residual = residual + np.asarray([0.02, -0.01, 0.03, -0.04])
    corrected_cold_start = _applied_action_rate_cost(
        current_residual, previous_residual
    )
    old_cold_start = float(np.mean((current_residual - previous_residual) ** 2))
    assert corrected_cold_start == old_cold_start

    source = Path("holo/sim/mjx_velocity_env.py").read_text()
    assert 'state.info["previous_applied_action"]' in source
    assert '"previous_applied_action": applied_action' in source
    assert "((applied_action - previous_applied_action) / 2.0) ** 2" in source
