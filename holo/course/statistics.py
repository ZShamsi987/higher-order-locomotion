"""Dose-response estimators, power analysis, and fail-closed tier gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

import numpy as np
from scipy import optimize, stats

from holo.eval.robustness import paired_sign_flip_pvalue
from holo.eval.statistics import holm_adjust, wilson_interval
from holo.eval.statistics import (
    bootstrap_interval,
    interquartile_mean,
    paired_probability_interval,
    probability_of_improvement,
)


@dataclass(frozen=True)
class ThresholdEstimate:
    threshold: float | None
    threshold_ci95: tuple[float, float] | None
    slope: float | None
    bracketed: bool
    successes: int
    trials: int
    reason: str


def _logistic(dose: np.ndarray, midpoint: float, log_slope: float) -> np.ndarray:
    slope = math.exp(float(log_slope))
    return 1.0 / (1.0 + np.exp(np.clip(slope * (dose - midpoint), -60.0, 60.0)))


def fit_threshold(
    doses: Sequence[float],
    successes: Sequence[int],
    trials: Sequence[int],
) -> ThresholdEstimate:
    """Fit the 50% threshold from binomial dose-response observations.

    The convention is success decreases as dose increases.  A non-bracketed or
    all-equal response returns an explicit non-estimable result, never an
    extrapolated threshold.
    """
    x = np.asarray(doses, dtype=float)
    raw_wins = np.asarray(successes, dtype=float)
    raw_counts = np.asarray(trials, dtype=float)
    if (
        x.ndim != 1
        or not (x.shape == raw_wins.shape == raw_counts.shape)
        or x.size < 2
    ):
        raise ValueError("threshold fit requires equally sized dose vectors")
    if (
        not np.isfinite(x).all()
        or not np.isfinite(raw_wins).all()
        or not np.isfinite(raw_counts).all()
        or np.any(raw_wins != np.floor(raw_wins))
        or np.any(raw_counts != np.floor(raw_counts))
    ):
        raise ValueError("binomial successes and trials must be finite integer counts")
    wins = raw_wins.astype(int)
    counts = raw_counts.astype(int)
    if np.any(counts <= 0) or np.any(wins < 0) or np.any(wins > counts):
        raise ValueError("invalid finite binomial dose-response data")
    order = np.argsort(x)
    x, wins, counts = x[order], wins[order], counts[order]
    if np.any(np.diff(x) <= 0.0):
        raise ValueError("threshold fit requires distinct increasing dose cells")
    proportions = wins / counts
    # The logistic model decreases with dose, so the easiest dose must be at or
    # above 0.5 and the hardest at or below it. Accepting any one value above and
    # one below 0.5 would admit a reversed or U-shaped response and yield a
    # threshold the fitted model cannot represent.
    bracketed = bool(proportions[0] >= 0.5 and proportions[-1] <= 0.5)
    if not bracketed:
        return ThresholdEstimate(
            None,
            None,
            None,
            False,
            int(wins.sum()),
            int(counts.sum()),
            "response_does_not_directionally_bracket_50_percent",
        )
    if np.all(proportions == proportions[0]):
        return ThresholdEstimate(None, None, None, False, int(wins.sum()), int(counts.sum()), "degenerate_constant_response")

    def objective(parameters: np.ndarray) -> float:
        predicted = np.clip(_logistic(x, parameters[0], parameters[1]), 1e-9, 1.0 - 1e-9)
        return float(-np.sum(wins * np.log(predicted) + (counts - wins) * np.log(1.0 - predicted)))

    result = optimize.minimize(
        objective,
        np.asarray([float(np.median(x)), math.log(2.0 / max(float(np.ptp(x)), 1e-6))]),
        method="L-BFGS-B",
        bounds=((float(x.min()), float(x.max())), (-8.0, 8.0)),
    )
    if not result.success or not np.isfinite(result.x).all():
        return ThresholdEstimate(None, None, None, False, int(wins.sum()), int(counts.sum()), "optimizer_failed")
    midpoint, log_slope = (float(value) for value in result.x)
    if np.isclose(log_slope, -8.0, atol=1e-5) or np.isclose(
        log_slope, 8.0, atol=1e-5
    ):
        return ThresholdEstimate(
            None,
            None,
            None,
            False,
            int(wins.sum()),
            int(counts.sum()),
            "slope_at_optimization_bound",
        )
    predicted = _logistic(x, midpoint, log_slope)
    slope = math.exp(log_slope)
    linear_predictor = slope * (midpoint - x)
    derivatives = np.column_stack(
        (np.full_like(x, slope, dtype=float), linear_predictor)
    )
    fisher = derivatives.T @ (
        (counts * predicted * (1.0 - predicted))[:, None] * derivatives
    )
    if not np.isfinite(fisher).all() or np.linalg.matrix_rank(fisher) != 2:
        return ThresholdEstimate(
            None,
            None,
            None,
            False,
            int(wins.sum()),
            int(counts.sum()),
            "singular_observed_information",
        )
    covariance = np.linalg.inv(fisher)
    variance = float(covariance[0, 0])
    if not math.isfinite(variance) or variance < 0.0:
        return ThresholdEstimate(
            None,
            None,
            None,
            False,
            int(wins.sum()),
            int(counts.sum()),
            "invalid_threshold_variance",
        )
    half = float(stats.norm.ppf(0.975)) * math.sqrt(variance)
    threshold_ci95 = (
        float(max(x.min(), midpoint - half)),
        float(min(x.max(), midpoint + half)),
    )
    return ThresholdEstimate(
        midpoint, threshold_ci95, slope, True,
        int(wins.sum()), int(counts.sum()), "estimated",
    )


@dataclass(frozen=True)
class DoubleBracketDecision:
    passed: bool
    anti_floor_passed: bool
    anti_ceiling_passed: bool
    reference_bracketed: bool
    weakest_architecture: str
    strongest_architecture: str
    architecture_bracket_counts: dict[str, int]
    all_architectures_bracketed: bool
    easiest_seed_passes: int
    hardest_success_rate: float
    degradation: float
    minimum_detectable_difference: float | None
    reason: str

    def payload(self) -> dict[str, object]:
        return asdict(self)


def minimum_detectable_paired_effect(
    paired_differences: Sequence[float],
    *,
    power: float = 0.80,
    alpha: float = 0.05,
) -> float | None:
    if not 0.0 < power < 1.0 or not 0.0 < alpha < 1.0:
        raise ValueError("power and alpha must lie strictly between zero and one")
    differences = np.asarray(paired_differences, dtype=float)
    if differences.ndim != 1 or differences.size < 2 or not np.isfinite(differences).all():
        return None
    standard_deviation = float(np.std(differences, ddof=1))
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_power = float(stats.norm.ppf(power))
    return (z_alpha + z_power) * standard_deviation / math.sqrt(differences.size)


def double_bracket_gate(
    success_rates: Mapping[str, np.ndarray],
    *,
    reference_architecture: str,
    paired_degradation_reference: Sequence[float] | None = None,
) -> DoubleBracketDecision:
    """Apply the anti-floor, anti-ceiling and bracketing checks for a tier.

    All must pass before any architecture contrast is computed on the tier. Each
    matrix is shaped ``[seed, dose]`` and stores per-seed trial success
    probabilities in ascending difficulty order.
    """
    if reference_architecture not in success_rates:
        raise ValueError("reference architecture is absent from gate inputs")
    arrays = {name: np.asarray(values, dtype=float) for name, values in success_rates.items()}
    shapes = {array.shape for array in arrays.values()}
    if len(shapes) != 1:
        raise ValueError("all gate matrices must have the same seed/dose shape")
    shape = next(iter(shapes))
    if len(shape) != 2 or shape[0] not in (10, 20) or shape[1] < 2:
        raise ValueError(
            "double-bracket inputs must use exactly 10 or 20 paired seeds and >=2 doses"
        )
    if any(not np.isfinite(array).all() or np.any((array < 0.0) | (array > 1.0)) for array in arrays.values()):
        raise ValueError("gate probabilities must be finite and lie in [0, 1]")
    weakest = min(arrays, key=lambda name: float(np.mean(arrays[name][:, 0])))
    # The anti-ceiling condition must be evaluated on the strongest response
    # at the hardest dose.  Checking the weakest architecture here can certify
    # a saturated instrument when the other architectures are still at 95%+.
    strongest = max(arrays, key=lambda name: float(np.mean(arrays[name][:, -1])))
    required_seed_passes = 8 * shape[0] // 10
    easiest_seed_passes = int(np.sum(arrays[weakest][:, 0] > 0.70))
    anti_floor = easiest_seed_passes >= required_seed_passes
    hardest_rate = float(np.mean(arrays[strongest][:, -1]))
    anti_ceiling = hardest_rate < 0.30
    degradation = float(np.mean(arrays[weakest][:, 0] - arrays[weakest][:, -1]))
    architecture_bracket_counts = {
        name: int(
            np.sum((array[:, 0] >= 0.5) & (array[:, -1] <= 0.5))
        )
        for name, array in arrays.items()
    }
    reference_bracketed = architecture_bracket_counts[reference_architecture] >= required_seed_passes
    all_architectures_bracketed = all(
        count >= required_seed_passes
        for count in architecture_bracket_counts.values()
    )
    mde = minimum_detectable_paired_effect(
        paired_degradation_reference
        if paired_degradation_reference is not None
        else arrays[weakest][:, 0] - arrays[weakest][:, -1]
    )
    passed = anti_floor and anti_ceiling and all_architectures_bracketed
    failures = []
    if not anti_floor:
        failures.append("anti_floor_failed")
    if not anti_ceiling:
        failures.append("anti_ceiling_failed")
    if not reference_bracketed:
        failures.append("reference_did_not_bracket_50_percent")
    if not all_architectures_bracketed:
        failures.extend(
            f"{name}_did_not_bracket_50_percent"
            for name, count in architecture_bracket_counts.items()
            if count < required_seed_passes and name != reference_architecture
        )
    return DoubleBracketDecision(
        passed, anti_floor, anti_ceiling, reference_bracketed, weakest,
        strongest, architecture_bracket_counts, all_architectures_bracketed,
        easiest_seed_passes, hardest_rate, degradation, mde,
        "passed" if passed else "+".join(failures),
    )


@dataclass(frozen=True)
class SwitchEstimate:
    switch_height_m: float | None
    switch_height_ci95: tuple[float, float] | None
    bracketed: bool
    climb_trials: int
    bypass_trials: int
    reason: str


def fit_strategy_switch(
    heights_m: Sequence[float],
    bypasses: Sequence[int],
    trials: Sequence[int],
) -> SwitchEstimate:
    estimate = fit_threshold(heights_m, np.asarray(trials) - np.asarray(bypasses), trials)
    return SwitchEstimate(
        estimate.threshold,
        estimate.threshold_ci95,
        estimate.bracketed,
        int(np.sum(np.asarray(trials) - np.asarray(bypasses))),
        int(np.sum(bypasses)),
        estimate.reason,
    )


def optimal_switch_height(
    *,
    maximum_kinematic_clearance_m: float,
    direct_path_m: float,
    bypass_path_m: float,
    climb_energy_per_m: float,
    travel_energy_per_m: float,
) -> float:
    """Kinematic/route-cost reference for h* with explicit energy inputs.

    There is no universal conversion between vertical clearance and horizontal
    travel. Requiring both coefficients prevents an undocumented default from
    being presented as a physically optimal strategy threshold.
    """
    if (
        maximum_kinematic_clearance_m <= 0.0
        or direct_path_m <= 0.0
        or bypass_path_m < direct_path_m
        or climb_energy_per_m <= 0.0
        or travel_energy_per_m <= 0.0
        or not np.isfinite(
            (
                maximum_kinematic_clearance_m,
                direct_path_m,
                bypass_path_m,
                climb_energy_per_m,
                travel_energy_per_m,
            )
        ).all()
    ):
        raise ValueError("invalid physical switch reference inputs")
    detour_cost = travel_energy_per_m * (bypass_path_m - direct_path_m)
    height = detour_cost / climb_energy_per_m
    return float(np.clip(height, 0.0, maximum_kinematic_clearance_m))


def paired_family(
    contrasts: Mapping[str, tuple[Sequence[float], Sequence[float]]],
    *,
    higher_is_better: bool = True,
) -> dict[str, dict[str, object]]:
    """Paired contrasts with uncertainty and probability of improvement."""
    raw: dict[str, dict[str, object]] = {}
    direction = 1.0 if higher_is_better else -1.0
    for contrast_index, (name, (candidate, comparator)) in enumerate(contrasts.items()):
        left, right = np.asarray(candidate, dtype=float), np.asarray(comparator, dtype=float)
        if left.shape != right.shape or left.ndim != 1 or left.size < 2:
            raise ValueError(f"contrast {name!r} is not a paired seed vector")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"contrast {name!r} contains non-finite thresholds")
        raw_difference = left - right
        difference = direction * raw_difference
        mean = float(np.mean(difference))
        interval = bootstrap_interval(
            difference,
            np.mean,
            seed=5_000 + contrast_index,
        )
        pvalue = paired_sign_flip_pvalue(
            difference,
            np.zeros_like(difference),
            seed=7_500 + contrast_index,
        )
        oriented_left, oriented_right = direction * left, direction * right
        raw[name] = {
            "higher_is_better": higher_is_better,
            "raw_mean_candidate_minus_comparator": float(np.mean(raw_difference)),
            "mean_difference": mean,
            "ci95": [float(value) for value in interval],
            "ci95_method": "paired_seed_percentile_bootstrap",
            "iqm_difference": interquartile_mean(difference),
            "iqm_difference_ci95": bootstrap_interval(
                difference,
                interquartile_mean,
                seed=10_000 + contrast_index,
            ),
            "probability_of_improvement": probability_of_improvement(
                oriented_left, oriented_right
            ),
            "probability_of_improvement_ci95": paired_probability_interval(
                oriented_left,
                oriented_right,
                seed=20_000 + contrast_index,
            ),
            "pvalue": pvalue,
            "pvalue_method": (
                "one_sided_exact_paired_sign_flip"
                if difference.size <= 20
                else "one_sided_monte_carlo_paired_sign_flip"
            ),
            "pairs": int(difference.size),
        }
    adjusted = holm_adjust(raw)
    for name, value in adjusted.items():
        raw[name]["holm_pvalue"] = value
    return raw


__all__ = [
    "DoubleBracketDecision",
    "SwitchEstimate",
    "ThresholdEstimate",
    "double_bracket_gate",
    "fit_strategy_switch",
    "fit_threshold",
    "minimum_detectable_paired_effect",
    "optimal_switch_height",
    "paired_family",
    "wilson_interval",
]
