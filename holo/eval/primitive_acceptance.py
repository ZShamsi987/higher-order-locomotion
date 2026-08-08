"""Fixed-threshold acceptance checks for the four motion primitives."""

# Each requested behavior has a signed, fixed threshold checked after training, so
# a policy that ignores the primitive id cannot pass by looking generally active.

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class PrimitiveAcceptanceThresholds:
    max_tracking_error: float = 0.30
    stand_max_forward_speed: float = 0.15
    stand_max_abs_yaw_rate: float = 0.25
    walk_min_forward_retention: float = 0.65
    walk_max_abs_yaw_rate: float = 0.30
    turn_min_yaw_retention: float = 0.35
    turn_max_forward_error: float = 0.25


def evaluate_primitive_sweep(
    rows: Sequence[Mapping[str, object]],
    thresholds: PrimitiveAcceptanceThresholds = PrimitiveAcceptanceThresholds(),
) -> dict[str, object]:
    """Return an explicit pass/fail report for stand, walk, and signed turns."""

    by_name = {str(row["primitive"]): row for row in rows}
    required = ("stand", "walk_forward", "turn_left", "turn_right")
    missing = [name for name in required if name not in by_name]
    if missing:
        raise ValueError(f"primitive sweep is missing rows: {missing}")

    checks: list[dict[str, object]] = []
    for name in required:
        row = by_name[name]
        forward = float(row["rollout_mean_forward_velocity"])
        yaw = float(row["rollout_mean_yaw_rate"])
        target_forward = float(row["target_forward_velocity"])
        target_yaw = float(row["target_yaw_rate"])
        tracking_error = float(row["rollout_mean_tracking_error"])
        stable = not bool(row.get("rollout_fell", 1.0))
        tracking_ok = tracking_error <= thresholds.max_tracking_error

        if name == "stand":
            behavior_ok = (
                abs(forward) <= thresholds.stand_max_forward_speed
                and abs(yaw) <= thresholds.stand_max_abs_yaw_rate
            )
            measured = max(
                abs(forward) / thresholds.stand_max_forward_speed,
                abs(yaw) / thresholds.stand_max_abs_yaw_rate,
            )
            criterion = "low forward/yaw drift"
        elif name == "walk_forward":
            forward_retention = forward / max(target_forward, 1e-8)
            behavior_ok = (
                forward_retention >= thresholds.walk_min_forward_retention
                and abs(yaw) <= thresholds.walk_max_abs_yaw_rate
            )
            measured = forward_retention
            criterion = "forward retention and low yaw drift"
        else:
            yaw_retention = yaw / target_yaw if abs(target_yaw) > 1e-8 else 0.0
            behavior_ok = (
                yaw_retention >= thresholds.turn_min_yaw_retention
                and abs(forward - target_forward)
                <= thresholds.turn_max_forward_error
            )
            measured = yaw_retention
            criterion = "correct signed yaw and bounded forward error"

        passed = stable and tracking_ok and behavior_ok
        checks.append(
            {
                "primitive": name,
                "passed": passed,
                "stable": stable,
                "tracking_ok": tracking_ok,
                "behavior_ok": behavior_ok,
                "measured": float(measured),
                "criterion": criterion,
            }
        )

    return {
        "all_primitives_pass": all(bool(check["passed"]) for check in checks),
        "primitive_success_count": sum(bool(check["passed"]) for check in checks),
        "thresholds": asdict(thresholds),
        "checks": checks,
    }
