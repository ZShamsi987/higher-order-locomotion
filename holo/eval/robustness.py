"""Outcome-blind robustness analyses for the symmetry and contact-emergence results.

These supplement the primary analyses rather than replacing them. The symmetry
ablation gets zero-aware paired summaries because transfer has a point mass at
zero. The contact-emergence analysis gets a threshold/persistence sensitivity
grid, which is reported in full and corrected as one exploratory family.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy import stats

from holo.eval.statistics import interquartile_mean


TRANSFER_SUCCESS_THRESHOLD = 1e-12
CONTACT_DISTANCE_THRESHOLDS = (0.08, 0.10, 0.12, 0.14, 0.16, 0.20, 0.24)
CONTACT_PERSISTENCE_WIDTHS = (2, 3, 4)


def paired_binary_exact(candidate: Sequence[float], control: Sequence[float]) -> dict[str, object]:
    """Exact paired success analysis with zeros retained as failures."""
    left = np.asarray(candidate, dtype=float) > TRANSFER_SUCCESS_THRESHOLD
    right = np.asarray(control, dtype=float) > TRANSFER_SUCCESS_THRESHOLD
    if left.shape != right.shape or left.ndim != 1 or left.size == 0:
        raise ValueError("paired binary analysis requires equal non-empty vectors")
    favorable = int(np.sum(left & ~right))
    unfavorable = int(np.sum(~left & right))
    discordant = favorable + unfavorable
    pvalue = (
        float(stats.binomtest(favorable, discordant, 0.5, alternative="greater").pvalue)
        if discordant
        else 1.0
    )
    return {
        "candidate_successes": int(np.sum(left)),
        "control_successes": int(np.sum(right)),
        "paired_success_rate_difference": float(np.mean(left) - np.mean(right)),
        "favorable_discordant_pairs": favorable,
        "unfavorable_discordant_pairs": unfavorable,
        "exact_one_sided_pvalue": pvalue,
    }


def stratified_paired_bootstrap(
    candidate: np.ndarray,
    control: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float],
    *,
    seed: int,
    samples: int = 50_000,
) -> dict[str, object]:
    """Bootstrap paired seeds independently inside fixed architecture strata."""
    left = np.asarray(candidate, dtype=float)
    right = np.asarray(control, dtype=float)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] == 0:
        raise ValueError("stratified paired bootstrap requires equal 2D matrices")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("stratified paired bootstrap requires finite inputs")
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples, dtype=float)
    for draw in range(samples):
        indices = rng.integers(0, left.shape[1], size=left.shape)
        sampled_left = np.take_along_axis(left, indices, axis=1)
        sampled_right = np.take_along_axis(right, indices, axis=1)
        estimates[draw] = statistic(sampled_left, sampled_right)
    estimate = statistic(left, right)
    return {
        "estimate": float(estimate),
        "ci95": [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))],
    }


def paired_iqm_difference(candidate: np.ndarray, control: np.ndarray) -> float:
    return interquartile_mean(np.ravel(candidate)) - interquartile_mean(np.ravel(control))


def paired_probability_of_improvement(candidate: np.ndarray, control: np.ndarray) -> float:
    differences = np.ravel(candidate) - np.ravel(control)
    return float(np.mean(differences > 0.0) + 0.5 * np.mean(differences == 0.0))


def paired_sign_flip_pvalue(
    candidate: np.ndarray,
    control: np.ndarray,
    *,
    seed: int,
    samples: int = 200_000,
) -> float:
    """One-sided paired randomization p-value for a positive mean effect."""
    left = np.asarray(candidate, dtype=float)
    right = np.asarray(control, dtype=float)
    if left.shape != right.shape or left.size == 0 or not np.isfinite(left - right).all():
        raise ValueError("paired sign-flip test requires equal finite arrays")
    differences = left - right
    observed = float(np.mean(differences))
    if differences.size <= 20:
        # Enumerate the exact randomization distribution at 10- or 20-seed
        # sample sizes. Monte Carlo noise near a Holm boundary could otherwise
        # change a decision between invocations.
        total = 1 << int(differences.size)
        flat_differences = differences.reshape(-1)
        exceedances = 0
        bit_positions = np.arange(differences.size, dtype=np.uint64)
        for start in range(0, total, 65_536):
            codes = np.arange(start, min(start + 65_536, total), dtype=np.uint64)
            bits = ((codes[:, None] >> bit_positions) & 1).astype(float)
            signs = 2.0 * bits - 1.0
            estimates = np.mean(signs * flat_differences, axis=1)
            exceedances += int(np.sum(estimates >= observed - 1e-15))
        return float(exceedances / total)

    rng = np.random.default_rng(seed)
    exceedances = 0
    remaining = samples
    while remaining:
        count = min(10_000, remaining)
        signs = rng.choice((-1.0, 1.0), size=(count, *differences.shape))
        estimates = np.mean(signs * differences, axis=tuple(range(1, signs.ndim)))
        exceedances += int(np.sum(estimates >= observed))
        remaining -= count
    return float((exceedances + 1) / (samples + 1))


def sensitivity_event(
    checkpoints: Sequence[dict[str, object]],
    *,
    threshold: float,
    persistence: int,
    training_budget: int,
) -> tuple[int, bool]:
    """Recompute the contact-emergence event with only its tau/W parameters changed."""
    if threshold not in CONTACT_DISTANCE_THRESHOLDS or persistence not in CONTACT_PERSISTENCE_WIDTHS:
        raise ValueError("contact sensitivity point is outside the configured sensitivity grid")
    ordered = sorted(checkpoints, key=lambda row: int(row["training_step"]))
    flags = [
        bool(
            row.get("valid", False)
            and row.get("viability_guard", False)
            and row.get("every_foot_cycles", False)
            and float(row["trot_distance_cycles"]) < threshold
        )
        for row in ordered
    ]
    for index in range(len(flags) - persistence + 1):
        if all(flags[index:index + persistence]):
            return int(ordered[index]["training_step"]), True
    return int(training_budget), False


__all__ = [
    "CONTACT_DISTANCE_THRESHOLDS",
    "CONTACT_PERSISTENCE_WIDTHS",
    "TRANSFER_SUCCESS_THRESHOLD",
    "paired_binary_exact",
    "paired_iqm_difference",
    "paired_probability_of_improvement",
    "paired_sign_flip_pvalue",
    "sensitivity_event",
    "stratified_paired_bootstrap",
]
