"""Left/right turn-symmetry probe for the C2 turning tier.

A left and a right turn are mirror images under the sagittal reflection. A policy
built on the body's physical symmetry group has that reflection in its weights,
so it should turn about equally well both ways; a policy built on an equally
constrained but non-physical group has no such guarantee. Per seed the statistic
is ``A = |theta50_left - theta50_right|`` and the contrast is
``Delta_A = A_physical - A_wrong_group``, with the prediction ``Delta_A < 0``.
The probe reuses the C2 dose sweep and needs no extra rollouts.

``A`` cannot distinguish a shift, a slope difference, and a one-sided failure, so
:func:`turn_symmetry_report` always returns both dose-response curves with it. A
seed whose sweep does not bracket 50% on one side is censored and counted, never
assigned a threshold at the edge of the swept range, because that imputation
would bias ``Delta_A`` toward whichever side the failures fall on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from holo.course.statistics import ThresholdEstimate, fit_threshold

# Turn direction labels used throughout the C2 tier. Left is the positive
# rotation about the vertical axis, matching the right-hand rule.
LEFT = "left"
RIGHT = "right"
TURN_DIRECTIONS: tuple[str, str] = (LEFT, RIGHT)


@dataclass(frozen=True)
class DirectionalThresholds:
    """Per-seed left and right turn thresholds and their asymmetry.

    Attributes
    ----------
    seed:
        Training seed. The unit of analysis for every downstream contrast.
    left, right:
        The full dose-response estimates, retained so a caller can inspect
        slope and confidence intervals rather than only the collapsed scalar.
    asymmetry:
        ``|theta50_left - theta50_right|`` in the dose unit (degrees), or
        ``None`` when either side is non-estimable.
    signed_difference:
        ``theta50_left - theta50_right``, retained because the *sign* says which
        direction is harder, which the absolute asymmetry discards.
    """

    seed: int
    left: ThresholdEstimate
    right: ThresholdEstimate
    asymmetry: float | None
    signed_difference: float | None

    @property
    def estimable(self) -> bool:
        """True when both directions produced a bracketed threshold."""
        return self.asymmetry is not None

    def reason(self) -> str:
        """Explain why this seed is non-estimable, or confirm that it is."""
        if self.estimable:
            return "estimable"
        failures = []
        if not self.left.bracketed:
            failures.append(f"left: {self.left.reason}")
        if not self.right.bracketed:
            failures.append(f"right: {self.right.reason}")
        return "; ".join(failures) if failures else "unknown"


def directional_thresholds(
    seed: int,
    left_doses: Sequence[float],
    left_successes: Sequence[int],
    left_trials: Sequence[int],
    right_doses: Sequence[float],
    right_successes: Sequence[int],
    right_trials: Sequence[int],
) -> DirectionalThresholds:
    """Fit separate left and right dose-response curves for one seed.

    Doses are the magnitude of the commanded turn in degrees, so both sides
    are positive and directly comparable. Passing signed angles would make the
    two fits run in opposite directions and the difference meaningless.
    """
    for name, doses in ((LEFT, left_doses), (RIGHT, right_doses)):
        if any(float(dose) < 0.0 for dose in doses):
            raise ValueError(
                f"{name} doses must be turn magnitudes (non-negative degrees); "
                "signed angles make the two fits incomparable"
            )

    left = fit_threshold(left_doses, left_successes, left_trials)
    right = fit_threshold(right_doses, right_successes, right_trials)

    if left.bracketed and right.bracketed and left.threshold is not None and right.threshold is not None:
        signed = float(left.threshold - right.threshold)
        asymmetry = abs(signed)
    else:
        signed = None
        asymmetry = None

    return DirectionalThresholds(
        seed=int(seed),
        left=left,
        right=right,
        asymmetry=asymmetry,
        signed_difference=signed,
    )


@dataclass(frozen=True)
class TurnSymmetryContrast:
    """The ``Delta_A`` contrast between a physical and a wrong-group arm."""

    physical_asymmetries: dict[int, float]
    wrong_group_asymmetries: dict[int, float]
    paired_seeds: tuple[int, ...]
    delta_asymmetry: dict[int, float]
    mean_delta: float | None
    excluded_seeds: dict[int, str]

    @property
    def seeds_favouring_physical(self) -> int:
        """Count of paired seeds where the physical arm is *less* asymmetric.

        The directional hypothesis is ``Delta_A < 0``, so a negative difference
        supports it.
        """
        return sum(1 for value in self.delta_asymmetry.values() if value < 0.0)

    @property
    def seeds_favouring_wrong_group(self) -> int:
        return sum(1 for value in self.delta_asymmetry.values() if value > 0.0)

    def summary(self) -> str:
        if self.mean_delta is None:
            return (
                "turn-symmetry contrast not estimable: "
                f"{len(self.excluded_seeds)} seed(s) censored, 0 paired"
            )
        return (
            f"Delta_A mean={self.mean_delta:+.3f} deg over {len(self.paired_seeds)} paired seeds; "
            f"physical less asymmetric in {self.seeds_favouring_physical}, "
            f"wrong group in {self.seeds_favouring_wrong_group}; "
            f"{len(self.excluded_seeds)} seed(s) censored"
        )


def turn_symmetry_contrast(
    physical: Sequence[DirectionalThresholds],
    wrong_group: Sequence[DirectionalThresholds],
) -> TurnSymmetryContrast:
    """Pair two arms on seed and compute ``Delta_A = A_physical - A_wrong``.

    Only seeds estimable in both arms enter the contrast. A seed censored in
    either arm is recorded in ``excluded_seeds`` with the reason, so the count
    and cause of exclusions can be reported rather than silently absorbed.

    The pairing is essential: the two arms share initialisation seeds and
    environment sampling, and pairing removes that shared variance. An unpaired
    comparison of ten-seed arms would be badly underpowered for the same data.
    """
    physical_by_seed = {entry.seed: entry for entry in physical}
    wrong_by_seed = {entry.seed: entry for entry in wrong_group}

    excluded: dict[int, str] = {}
    paired: list[int] = []
    for seed in sorted(set(physical_by_seed) | set(wrong_by_seed)):
        in_physical = physical_by_seed.get(seed)
        in_wrong = wrong_by_seed.get(seed)
        if in_physical is None:
            excluded[seed] = "absent from physical arm"
            continue
        if in_wrong is None:
            excluded[seed] = "absent from wrong-group arm"
            continue
        if not in_physical.estimable:
            excluded[seed] = f"physical non-estimable ({in_physical.reason()})"
            continue
        if not in_wrong.estimable:
            excluded[seed] = f"wrong-group non-estimable ({in_wrong.reason()})"
            continue
        paired.append(seed)

    physical_asymmetries = {
        seed: float(physical_by_seed[seed].asymmetry) for seed in paired
    }
    wrong_asymmetries = {seed: float(wrong_by_seed[seed].asymmetry) for seed in paired}
    delta = {
        seed: physical_asymmetries[seed] - wrong_asymmetries[seed] for seed in paired
    }
    mean_delta = float(np.mean(list(delta.values()))) if delta else None

    return TurnSymmetryContrast(
        physical_asymmetries=physical_asymmetries,
        wrong_group_asymmetries=wrong_asymmetries,
        paired_seeds=tuple(paired),
        delta_asymmetry=delta,
        mean_delta=mean_delta,
        excluded_seeds=excluded,
    )


def turn_symmetry_report(
    contrast: TurnSymmetryContrast,
    physical: Sequence[DirectionalThresholds],
    wrong_group: Sequence[DirectionalThresholds],
) -> dict[str, object]:
    """Assemble the full reportable record, curves included.

    Returns the per-seed directional thresholds as well as the collapsed
    contrast. Without them a shift, a slope change, and a one-sided failure are
    indistinguishable, and those have different mechanical explanations.
    """

    def _curves(entries: Sequence[DirectionalThresholds]) -> list[dict[str, object]]:
        return [
            {
                "seed": entry.seed,
                "left_threshold": entry.left.threshold,
                "left_ci95": entry.left.threshold_ci95,
                "left_slope": entry.left.slope,
                "left_bracketed": entry.left.bracketed,
                "right_threshold": entry.right.threshold,
                "right_ci95": entry.right.threshold_ci95,
                "right_slope": entry.right.slope,
                "right_bracketed": entry.right.bracketed,
                "asymmetry": entry.asymmetry,
                "signed_difference": entry.signed_difference,
                "status": entry.reason(),
            }
            for entry in entries
        ]

    return {
        "hypothesis": "turn-symmetry",
        "statistic": "A = |theta50_left - theta50_right|",
        "contrast": "Delta_A = A_physical - A_wrong_group",
        "directional_prediction": "Delta_A < 0",
        "mean_delta_asymmetry": contrast.mean_delta,
        "paired_seed_count": len(contrast.paired_seeds),
        "paired_seeds": list(contrast.paired_seeds),
        "seeds_favouring_physical": contrast.seeds_favouring_physical,
        "seeds_favouring_wrong_group": contrast.seeds_favouring_wrong_group,
        "excluded_seeds": dict(contrast.excluded_seeds),
        "physical_curves": _curves(physical),
        "wrong_group_curves": _curves(wrong_group),
        # Stated explicitly so a consumer of this record cannot mistake the
        # collapsed scalar for the whole result.
        "reporting_requirement": (
            "both dose-response curves must be reported, not only the collapsed "
            "asymmetry; a single number hides whether the asymmetry comes from a "
            "shift, a slope difference, or a one-sided failure"
        ),
    }


def group_rollouts_by_direction(
    rows: Sequence[Mapping[str, object]],
    *,
    angle_key: str = "turn_angle_degrees",
    success_key: str = "success",
    seed_key: str = "seed",
) -> dict[int, dict[str, dict[float, tuple[int, int]]]]:
    """Bucket per-rollout records into ``seed -> direction -> dose -> (wins, n)``.

    Sign convention: a negative commanded angle is a right turn, a positive
    one is a left turn, and the bucket key is the magnitude so both sides share a
    dose axis. A zero angle is not a turn and is dropped, since it belongs to
    neither direction and would otherwise inflate both.
    """
    grouped: dict[int, dict[str, dict[float, list[int]]]] = {}
    for row in rows:
        angle = float(row[angle_key])  # type: ignore[arg-type]
        if angle == 0.0:
            continue
        seed = int(row[seed_key])  # type: ignore[arg-type]
        direction = LEFT if angle > 0.0 else RIGHT
        magnitude = abs(angle)
        bucket = grouped.setdefault(seed, {LEFT: {}, RIGHT: {}})
        wins, trials = bucket[direction].setdefault(magnitude, [0, 0])
        bucket[direction][magnitude] = [
            wins + (1 if bool(row[success_key]) else 0),
            trials + 1,
        ]
    return {
        seed: {
            direction: {dose: (counts[0], counts[1]) for dose, counts in doses.items()}
            for direction, doses in directions.items()
        }
        for seed, directions in grouped.items()
    }


__all__ = [
    "LEFT",
    "RIGHT",
    "TURN_DIRECTIONS",
    "DirectionalThresholds",
    "TurnSymmetryContrast",
    "directional_thresholds",
    "group_rollouts_by_direction",
    "turn_symmetry_contrast",
    "turn_symmetry_report",
]
