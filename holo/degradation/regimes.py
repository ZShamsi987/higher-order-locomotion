"""Training/evaluation regimes, outcome metrics, and the four-cell protocol.

Regime ``H`` (healthy) keeps every actuator at its nominal torque ceiling. Regime ``D``
(degraded) weakens two actuators per episode, drawn from the training pair set with the
mixture in :mod:`holo.degradation.faults`, and evaluates on held-out pairs crossed with
the fixed severity grid. Crossing training and evaluation regime gives four cells:
``H -> H`` and ``D -> D`` (in-regime competence), ``H -> D`` (zero-shot robustness to
unseen faults) and ``D -> H`` (cost or benefit of fault training on the nominal task).
Each rollout reports return, survival rate and velocity RMSE, since any one alone can
hide a degenerate strategy: return conflates surviving with tracking well, and a policy
that freezes on a zero command has perfect survival and zero velocity error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping, Sequence

import numpy as np


class Regime(str, Enum):
    """Training or evaluation condition."""

    HEALTHY = "H"
    DEGRADED = "D"

    def describe(self) -> str:
        return "healthy" if self is Regime.HEALTHY else "degraded"


@dataclass(frozen=True)
class RolloutOutcome:
    """Per-episode results, from which every aggregate is built.

    Episodes are stored individually rather than pre-aggregated so that seed-level
    pairing and bootstrap resampling remain possible.
    """

    architecture: str
    seed: int
    training_regime: Regime
    evaluation_regime: Regime
    episode_return: float
    fell: bool
    commanded_velocity: tuple[float, ...]
    realised_velocity: tuple[float, ...]
    # Optional provenance so an outcome can be traced back to its exact condition.
    actuator_pair: tuple[int, int] | None = None
    torque_fractions: tuple[float, ...] | None = None

    def velocity_squared_error(self) -> float:
        """Squared error between commanded and realised velocity, summed over axes."""
        commanded = np.asarray(self.commanded_velocity, dtype=np.float64)
        realised = np.asarray(self.realised_velocity, dtype=np.float64)
        if commanded.shape != realised.shape:
            raise ValueError(
                "commanded and realised velocity must have equal shape, "
                f"received {commanded.shape} and {realised.shape}"
            )
        return float(np.sum((commanded - realised) ** 2))

    def velocity_component_count(self) -> int:
        return len(self.commanded_velocity)


@dataclass
class RegimeSummary:
    """Aggregated outcomes for one (architecture, training, evaluation) cell."""

    architecture: str
    training_regime: Regime
    evaluation_regime: Regime
    episode_count: int
    mean_return: float
    return_standard_error: float
    survival_rate: float
    survival_standard_error: float
    velocity_root_mean_square_error: float
    per_seed_returns: dict[int, float] = field(default_factory=dict)

    def cell_name(self) -> str:
        return f"{self.training_regime.value} -> {self.evaluation_regime.value}"

    def as_row(self) -> str:
        """One formatted table row, matching the layout used in the results tables."""
        return (
            f"{self.architecture:<10}"
            f"{self.mean_return:>8.2f}+-{self.return_standard_error:<6.2f}"
            f"{self.survival_rate:>7.2f}+-{self.survival_standard_error:<5.2f}"
            f"{self.velocity_root_mean_square_error:>8.3f}"
        )


def _standard_error(values: Sequence[float]) -> float:
    """Standard error of the mean; zero for a single observation.

    Returning zero rather than NaN for ``n == 1`` keeps table formatting simple;
    single-seed cells should be labelled as such in the caption.
    """
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def summarise_regime_cell(
    outcomes: Iterable[RolloutOutcome],
    *,
    architecture: str,
    training_regime: Regime,
    evaluation_regime: Regime,
) -> RegimeSummary:
    """Aggregate episodes belonging to one cell of the four-cell design.

    Standard errors are computed across seeds, not across episodes. Episodes from
    one seed share a policy and are not independent replicates; treating them as
    such would shrink the error bars by roughly the square root of the episode
    count.
    """
    selected = [
        outcome
        for outcome in outcomes
        if outcome.architecture == architecture
        and outcome.training_regime is training_regime
        and outcome.evaluation_regime is evaluation_regime
    ]
    if not selected:
        raise ValueError(
            f"no outcomes for {architecture} under "
            f"{training_regime.value}->{evaluation_regime.value}"
        )

    per_seed_returns: dict[int, list[float]] = {}
    per_seed_survival: dict[int, list[float]] = {}
    squared_error_total = 0.0
    velocity_component_total = 0
    for outcome in selected:
        per_seed_returns.setdefault(outcome.seed, []).append(outcome.episode_return)
        per_seed_survival.setdefault(outcome.seed, []).append(0.0 if outcome.fell else 1.0)
        squared_error_total += outcome.velocity_squared_error()
        velocity_component_total += outcome.velocity_component_count()

    seed_mean_returns = {seed: float(np.mean(values)) for seed, values in per_seed_returns.items()}
    seed_mean_survival = [float(np.mean(values)) for values in per_seed_survival.values()]

    velocity_rmse = (
        math.sqrt(squared_error_total / velocity_component_total)
        if velocity_component_total
        else float("nan")
    )

    return RegimeSummary(
        architecture=architecture,
        training_regime=training_regime,
        evaluation_regime=evaluation_regime,
        episode_count=len(selected),
        mean_return=float(np.mean(list(seed_mean_returns.values()))),
        return_standard_error=_standard_error(list(seed_mean_returns.values())),
        survival_rate=float(np.mean(seed_mean_survival)),
        survival_standard_error=_standard_error(seed_mean_survival),
        velocity_root_mean_square_error=velocity_rmse,
        per_seed_returns=seed_mean_returns,
    )


def build_results_table(
    outcomes: Sequence[RolloutOutcome],
    architectures: Sequence[str],
    *,
    training_regime: Regime,
    evaluation_regime: Regime,
) -> list[RegimeSummary]:
    """Summarise one cell for every architecture, preserving the given order.

    Architectures with no outcomes are skipped rather than raising, so a partially
    complete run still renders; the caller can compare the returned length against
    ``architectures`` to detect what is missing.
    """
    summaries: list[RegimeSummary] = []
    for architecture in architectures:
        try:
            summaries.append(
                summarise_regime_cell(
                    outcomes,
                    architecture=architecture,
                    training_regime=training_regime,
                    evaluation_regime=evaluation_regime,
                )
            )
        except ValueError:
            continue
    return summaries


def render_results_table(summaries: Sequence[RegimeSummary], title: str) -> str:
    """Format a cell's summaries as a fixed-width table."""
    header = (
        f"{title}\n"
        f"{'actor':<10}{'return':>16}{'survival':>14}{'vel RMSE':>8}\n"
        + "-" * 48
    )
    return "\n".join([header] + [summary.as_row() for summary in summaries])


def paired_seed_differences(
    outcomes: Sequence[RolloutOutcome],
    architecture_a: str,
    architecture_b: str,
    *,
    training_regime: Regime,
    evaluation_regime: Regime,
) -> dict[int, float]:
    """Per-seed return difference ``a - b`` for seeds present in both arms.

    Seeds are the unit of analysis. Pairing on seed removes the variance shared
    through initialisation and environment sampling. Seeds present in only one arm
    are dropped, not imputed, since an imputed seed would bias the contrast toward
    whichever arm was more complete.
    """
    summary_a = summarise_regime_cell(
        outcomes,
        architecture=architecture_a,
        training_regime=training_regime,
        evaluation_regime=evaluation_regime,
    )
    summary_b = summarise_regime_cell(
        outcomes,
        architecture=architecture_b,
        training_regime=training_regime,
        evaluation_regime=evaluation_regime,
    )
    shared_seeds = sorted(set(summary_a.per_seed_returns) & set(summary_b.per_seed_returns))
    return {
        seed: summary_a.per_seed_returns[seed] - summary_b.per_seed_returns[seed]
        for seed in shared_seeds
    }


FOUR_CELL_PROTOCOL: tuple[tuple[Regime, Regime], ...] = (
    (Regime.HEALTHY, Regime.HEALTHY),
    (Regime.DEGRADED, Regime.DEGRADED),
    (Regime.HEALTHY, Regime.DEGRADED),
    (Regime.DEGRADED, Regime.HEALTHY),
)


def describe_protocol() -> str:
    """Return a human-readable description of the four evaluation cells."""
    lines = ["Four-cell training x evaluation protocol:"]
    descriptions = {
        (Regime.HEALTHY, Regime.HEALTHY): "in-regime nominal competence",
        (Regime.DEGRADED, Regime.DEGRADED): "in-regime compensation under faults",
        (Regime.HEALTHY, Regime.DEGRADED): "zero-shot robustness to unseen faults",
        (Regime.DEGRADED, Regime.HEALTHY): "cost (or benefit) of fault training on the nominal task",
    }
    for training, evaluation in FOUR_CELL_PROTOCOL:
        lines.append(
            f"  {training.value} -> {evaluation.value}: {descriptions[(training, evaluation)]}"
        )
    return "\n".join(lines)


__all__ = [
    "FOUR_CELL_PROTOCOL",
    "Regime",
    "RegimeSummary",
    "RolloutOutcome",
    "build_results_table",
    "describe_protocol",
    "paired_seed_differences",
    "render_results_table",
    "summarise_regime_cell",
]
