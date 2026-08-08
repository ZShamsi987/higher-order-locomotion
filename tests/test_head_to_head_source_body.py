"""Regression coverage for explicit gait cross-body reuse direction."""

from __future__ import annotations

import pytest

from holo.eval.gait_control import CommandResult, head_to_head


def _result(*, interface: str, robot: str, gait_correct: bool, seed: int) -> CommandResult:
    return CommandResult(
        interface=interface,
        robot=robot,
        seed=seed,
        commanded_gait="trot",
        commanded_coordinates=[1.0, 0.0, -0.5],
        executed_coordinates=[1.0, 0.0, -0.5],
        executed_gait="trot",
        command_match=1.0 if gait_correct else 0.0,
        raw_coordinate_match=1.0 if gait_correct else 0.0,
        gait_correct=gait_correct,
        activity_valid=gait_correct,
        cycling_score=1.0 if gait_correct else 0.0,
        transitions=[2.0] * 4,
        confidence=1.0 if gait_correct else 0.0,
        surrogate_coordinates=[1.0, 0.0, -0.5],
        surrogate_agreement=1.0,
        tracking_error=0.1,
        fell=False,
        steps=128,
        stance_fraction=0.5,
        silent_feet=[],
    )


def _results(robot: str, interface: str, correct: int, total: int) -> list[CommandResult]:
    return [
        _result(
            interface=interface,
            robot=robot,
            gait_correct=seed < correct,
            seed=seed,
        )
        for seed in range(total)
    ]


def test_explicit_go2_source_keeps_the_reuse_ratio_in_transfer_direction() -> None:
    results = (
        _results("go2", "gait_coherence_feedback", correct=9, total=10)
        + _results("anymal_c", "gait_coherence_feedback", correct=3, total=4)
        + _results("go2", "cpg_feedback", correct=8, total=10)
        + _results("anymal_c", "cpg_feedback", correct=2, total=4)
    )

    report = head_to_head(results, source_body="go2")

    assert report["source_body"] == "go2"
    reuse = report["zero_realignment_reuse"]["anymal_c"][
        "gait_coherence_feedback"
    ]
    assert reuse["source_gait_accuracy"] == pytest.approx(0.90)
    assert reuse["target_gait_accuracy"] == pytest.approx(0.75)
    assert reuse["zero_realignment_retention"] == pytest.approx(0.75 / 0.90)
    assert reuse["zero_realignment_retention"] < 1.0


def test_multiple_shared_bodies_require_an_explicit_source() -> None:
    results = (
        _results("go2", "gait_coherence_feedback", correct=1, total=1)
        + _results("anymal_c", "gait_coherence_feedback", correct=1, total=1)
        + _results("go2", "cpg_feedback", correct=1, total=1)
        + _results("anymal_c", "cpg_feedback", correct=1, total=1)
    )

    with pytest.raises(ValueError, match="cross-body reuse direction is ambiguous"):
        head_to_head(results)


def test_one_shared_body_needs_no_transfer_direction() -> None:
    results = (
        _results("go2", "gait_coherence_feedback", correct=1, total=1)
        + _results("go2", "cpg_feedback", correct=1, total=1)
    )

    report = head_to_head(results)

    assert report["source_body"] == "go2"
    assert report["zero_realignment_reuse"] == {}
