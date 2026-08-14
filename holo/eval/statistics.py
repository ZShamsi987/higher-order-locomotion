"""Statistical primitives for the symmetry ablation and anti-bypass corridor evaluations."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np
from scipy import stats


def wilson_interval(successes: int, total: int, *, alpha: float = 0.05) -> list[float]:
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("Wilson interval requires 0 <= successes <= total")
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [float(max(0.0, center - half)), float(min(1.0, center + half))]


def interquartile_mean(values: Sequence[float]) -> float:
    """IQM with fractional boundary weights, defined for small seed counts."""
    ordered = np.sort(np.asarray(values, dtype=float))
    if ordered.size == 0 or not np.isfinite(ordered).all():
        raise ValueError("IQM requires at least one finite value")
    lower = 0.25 * ordered.size
    upper = 0.75 * ordered.size
    total = 0.0
    weight = 0.0
    for index, value in enumerate(ordered):
        overlap = max(0.0, min(index + 1.0, upper) - max(float(index), lower))
        total += overlap * float(value)
        weight += overlap
    return float(total / weight)


def bootstrap_interval(
    values: Sequence[float],
    statistic,
    *,
    seed: int = 0,
    samples: int = 20_000,
    alpha: float = 0.05,
) -> list[float]:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("bootstrap requires a non-empty finite vector")
    if np.all(array == array[0]):
        # Every resample is identical, so the percentile distribution is a
        # point mass.  Skip the redundant statistic calls; the interval is exact.
        value = float(statistic(array))
        return [value, value]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(samples, array.size))
    estimates = np.asarray([statistic(array[row]) for row in indices], dtype=float)
    return [
        float(np.quantile(estimates, alpha / 2.0)),
        float(np.quantile(estimates, 1.0 - alpha / 2.0)),
    ]


def probability_of_improvement(
    candidate: Sequence[float], comparator: Sequence[float]
) -> float:
    """Paired probability, awarding half weight to exact ties."""
    left = np.asarray(candidate, dtype=float)
    right = np.asarray(comparator, dtype=float)
    if left.shape != right.shape or left.ndim != 1 or left.size == 0:
        raise ValueError("probability of improvement requires paired vectors")
    differences = left - right
    return float(np.mean(differences > 0.0) + 0.5 * np.mean(differences == 0.0))


def paired_probability_interval(
    candidate: Sequence[float],
    comparator: Sequence[float],
    *,
    seed: int = 0,
    samples: int = 20_000,
) -> list[float]:
    left = np.asarray(candidate, dtype=float)
    right = np.asarray(comparator, dtype=float)
    if left.shape != right.shape or left.ndim != 1 or left.size == 0:
        raise ValueError("paired bootstrap requires equal non-empty vectors")
    comparison_scores = (
        (left > right).astype(float) + 0.5 * (left == right).astype(float)
    )
    if np.all(comparison_scores == comparison_scores[0]):
        value = float(comparison_scores[0])
        return [value, value]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, left.size, size=(samples, left.size))
    estimates = [probability_of_improvement(left[row], right[row]) for row in indices]
    return [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))]


def performance_profile(
    values: Sequence[float], thresholds: Sequence[float]
) -> list[float]:
    array = np.asarray(values, dtype=float)
    grid = np.asarray(thresholds, dtype=float)
    if array.ndim != 1 or array.size == 0 or grid.ndim != 1:
        raise ValueError("performance profile requires vectors")
    return [float(np.mean(array >= threshold)) for threshold in grid]


def holm_adjust(tests: Mapping[str, Mapping[str, object]]) -> dict[str, float]:
    """Return monotone Holm-adjusted p-values without mutating inputs."""
    ordered = sorted(tests, key=lambda key: float(tests[key]["pvalue"]))
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, key in enumerate(ordered):
        candidate = min(1.0, (len(ordered) - rank) * float(tests[key]["pvalue"]))
        running = max(running, candidate)
        adjusted[key] = running
    return adjusted


def kaplan_meier(
    times: Sequence[float], observed: Sequence[bool]
) -> list[dict[str, float | int]]:
    durations = np.asarray(times, dtype=float)
    events = np.asarray(observed, dtype=bool)
    if durations.shape != events.shape or durations.ndim != 1 or durations.size == 0:
        raise ValueError("Kaplan-Meier requires paired non-empty vectors")
    if np.any(durations < 0.0) or not np.isfinite(durations).all():
        raise ValueError("Kaplan-Meier times must be finite and non-negative")
    survival = 1.0
    rows: list[dict[str, float | int]] = [
        {"time": 0.0, "at_risk": int(durations.size), "events": 0, "censored": 0, "survival": 1.0}
    ]
    for time in np.unique(durations):
        at_risk = int(np.sum(durations >= time))
        at_time = durations == time
        event_count = int(np.sum(at_time & events))
        censored = int(np.sum(at_time & ~events))
        if event_count:
            survival *= 1.0 - event_count / at_risk
        rows.append(
            {
                "time": float(time),
                "at_risk": at_risk,
                "events": event_count,
                "censored": censored,
                "survival": float(survival),
            }
        )
    return rows


def logrank_test(groups: Mapping[str, tuple[Sequence[float], Sequence[bool]]]) -> dict[str, object]:
    """k-sample log-rank test with censoring retained at the training budget."""
    names = tuple(groups)
    if len(names) < 2:
        raise ValueError("log-rank test requires at least two groups")
    times = {name: np.asarray(groups[name][0], dtype=float) for name in names}
    events = {name: np.asarray(groups[name][1], dtype=bool) for name in names}
    for name in names:
        if times[name].shape != events[name].shape or times[name].size == 0:
            raise ValueError(f"invalid log-rank group {name}")
    event_times = np.unique(
        np.concatenate([times[name][events[name]] for name in names])
    )
    observed_total = np.zeros(len(names), dtype=float)
    expected_total = np.zeros(len(names), dtype=float)
    covariance = np.zeros((len(names), len(names)), dtype=float)
    for time in event_times:
        at_risk = np.asarray([np.sum(times[name] >= time) for name in names], dtype=float)
        deaths = np.asarray(
            [np.sum((times[name] == time) & events[name]) for name in names], dtype=float
        )
        total_risk = float(np.sum(at_risk))
        total_deaths = float(np.sum(deaths))
        if total_risk <= 1.0 or total_deaths <= 0.0:
            continue
        fractions = at_risk / total_risk
        observed_total += deaths
        expected_total += total_deaths * fractions
        factor = total_deaths * (total_risk - total_deaths) / (total_risk - 1.0)
        covariance += factor * (np.diag(fractions) - np.outer(fractions, fractions))
    difference = (observed_total - expected_total)[:-1]
    reduced_covariance = covariance[:-1, :-1]
    statistic = float(difference @ np.linalg.pinv(reduced_covariance) @ difference)
    degrees = len(names) - 1
    return {
        "groups": list(names),
        "chi_square": statistic,
        "degrees_of_freedom": degrees,
        "pvalue": float(stats.chi2.sf(statistic, degrees)),
        "observed_events": observed_total.astype(int).tolist(),
        "expected_events": expected_total.tolist(),
    }


__all__ = [
    "bootstrap_interval",
    "holm_adjust",
    "interquartile_mean",
    "kaplan_meier",
    "logrank_test",
    "paired_probability_interval",
    "performance_profile",
    "probability_of_improvement",
    "wilson_interval",
]
