"""Tests for the C2 left/right turn-symmetry probe.

These cover properties whose violation would produce a plausible but wrong
number: silent imputation of censored thresholds, unpaired seeds leaking into a
paired contrast, and sign conventions that make the two directions incomparable.
"""

from __future__ import annotations

import pytest

from holo.course.turn_symmetry import (
    LEFT,
    RIGHT,
    directional_thresholds,
    group_rollouts_by_direction,
    turn_symmetry_contrast,
    turn_symmetry_report,
)

# A clean dose-response: success falls from 1.0 to 0.0 across the swept range,
# crossing 50% inside it, so a threshold is estimable.
DOSES = (15.0, 30.0, 45.0, 60.0, 90.0)


def _bracketing(midpoint: float) -> tuple[list[int], list[int]]:
    """Successes/trials whose 50% crossing sits near ``midpoint`` degrees."""
    trials = [10] * len(DOSES)
    successes = [10 if dose < midpoint else 0 for dose in DOSES]
    # Put one partially-successful dose at the crossing so the fit is not degenerate.
    for index, dose in enumerate(DOSES):
        if dose == midpoint:
            successes[index] = 5
    return successes, trials


def _flat_failure() -> tuple[list[int], list[int]]:
    """A floored response: never crosses 50%, so no threshold exists."""
    return [0] * len(DOSES), [10] * len(DOSES)


def test_symmetric_policy_has_near_zero_asymmetry() -> None:
    left_successes, trials = _bracketing(45.0)
    right_successes, _ = _bracketing(45.0)
    result = directional_thresholds(
        0, DOSES, left_successes, trials, DOSES, right_successes, trials
    )
    assert result.estimable
    assert result.asymmetry == pytest.approx(0.0, abs=1e-6)


def test_asymmetric_policy_reports_positive_asymmetry_and_a_sign() -> None:
    left_successes, trials = _bracketing(60.0)
    right_successes, _ = _bracketing(30.0)
    result = directional_thresholds(
        0, DOSES, left_successes, trials, DOSES, right_successes, trials
    )
    assert result.estimable
    assert result.asymmetry > 0.0
    # Left tolerates a larger angle than right, so the signed difference is positive.
    assert result.signed_difference is not None and result.signed_difference > 0.0


def test_one_sided_failure_is_censored_not_imputed() -> None:
    """A non-bracketing side must yield no asymmetry at all.

    Imputing a boundary threshold here would turn "not measurable" into "maximally
    asymmetric" and bias the contrast.
    """
    left_successes, trials = _bracketing(45.0)
    right_successes, _ = _flat_failure()
    result = directional_thresholds(
        0, DOSES, left_successes, trials, DOSES, right_successes, trials
    )
    assert not result.estimable
    assert result.asymmetry is None
    assert result.signed_difference is None
    assert "right" in result.reason()


def test_signed_doses_are_rejected() -> None:
    """Both sides must be given as magnitudes or the fits run in opposite directions."""
    successes, trials = _bracketing(45.0)
    with pytest.raises(ValueError, match="magnitude"):
        directional_thresholds(
            0, DOSES, successes, trials, (-15.0, -30.0, -45.0, -60.0, -90.0), successes, trials
        )


def _entry(seed: int, left_mid: float, right_mid: float):
    left_successes, trials = _bracketing(left_mid)
    right_successes, _ = _bracketing(right_mid)
    return directional_thresholds(
        seed, DOSES, left_successes, trials, DOSES, right_successes, trials
    )


def test_contrast_pairs_on_seed_and_excludes_unmatched() -> None:
    physical = [_entry(0, 45.0, 45.0), _entry(1, 45.0, 45.0)]
    wrong = [_entry(0, 60.0, 30.0), _entry(2, 60.0, 30.0)]  # seed 2 unmatched
    contrast = turn_symmetry_contrast(physical, wrong)
    assert contrast.paired_seeds == (0,)
    assert 1 in contrast.excluded_seeds
    assert 2 in contrast.excluded_seeds


def test_physical_arm_with_lower_asymmetry_gives_negative_delta() -> None:
    """The directional prediction is Delta_A < 0."""
    physical = [_entry(seed, 45.0, 45.0) for seed in range(3)]      # symmetric
    wrong = [_entry(seed, 60.0, 30.0) for seed in range(3)]         # asymmetric
    contrast = turn_symmetry_contrast(physical, wrong)
    assert contrast.mean_delta is not None and contrast.mean_delta < 0.0
    assert contrast.seeds_favouring_physical == 3
    assert contrast.seeds_favouring_wrong_group == 0


def test_censored_seed_is_reported_with_a_reason() -> None:
    left_successes, trials = _bracketing(45.0)
    flat, _ = _flat_failure()
    physical = [
        _entry(0, 45.0, 45.0),
        directional_thresholds(1, DOSES, left_successes, trials, DOSES, flat, trials),
    ]
    wrong = [_entry(0, 60.0, 30.0), _entry(1, 60.0, 30.0)]
    contrast = turn_symmetry_contrast(physical, wrong)
    assert contrast.paired_seeds == (0,)
    assert "non-estimable" in contrast.excluded_seeds[1]


def test_contrast_with_no_estimable_pairs_is_not_estimable() -> None:
    flat, trials = _flat_failure()
    physical = [directional_thresholds(0, DOSES, flat, trials, DOSES, flat, trials)]
    wrong = [_entry(0, 45.0, 45.0)]
    contrast = turn_symmetry_contrast(physical, wrong)
    assert contrast.mean_delta is None
    assert "not estimable" in contrast.summary()


def test_report_carries_both_curves_not_only_the_scalar() -> None:
    physical = [_entry(0, 45.0, 45.0)]
    wrong = [_entry(0, 60.0, 30.0)]
    report = turn_symmetry_report(turn_symmetry_contrast(physical, wrong), physical, wrong)
    assert report["hypothesis"] == "turn-symmetry"
    assert report["directional_prediction"] == "Delta_A < 0"
    assert len(report["physical_curves"]) == 1
    assert len(report["wrong_group_curves"]) == 1
    for curve in report["physical_curves"]:
        assert "left_slope" in curve and "right_slope" in curve


def test_grouping_uses_sign_for_direction_and_magnitude_for_dose() -> None:
    rows = [
        {"seed": 0, "turn_angle_degrees": 45.0, "success": True},
        {"seed": 0, "turn_angle_degrees": 45.0, "success": False},
        {"seed": 0, "turn_angle_degrees": -45.0, "success": True},
        {"seed": 0, "turn_angle_degrees": 0.0, "success": True},  # not a turn
    ]
    grouped = group_rollouts_by_direction(rows)
    assert grouped[0][LEFT][45.0] == (1, 2)
    assert grouped[0][RIGHT][45.0] == (1, 1)
    # The zero-angle rollout belongs to neither direction and must be dropped.
    assert 0.0 not in grouped[0][LEFT]
    assert 0.0 not in grouped[0][RIGHT]
