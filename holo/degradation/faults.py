"""Actuator degradation by torque-limit scaling, and the train/held-out fault split.

An actuator's torque ceiling is scaled as ``tau_max_i = rho_i * tau_max_nominal_i``
with ``rho_i`` in [0, 1] (1 is healthy, 0 is total loss of authority). The joint
still moves and is still observed, so the morphology is unchanged and only control
authority varies; locking the joint instead would change the kinematic structure.
Single faults are mostly trivial for a quadruped, so two actuators are degraded at a
time. The 66 unordered pairs are split disjointly into training and held-out sets
by :func:`build_degradation_split`, and held-out pairs measure generalisation to
unseen faults.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from holo.degradation.go1_complex import NUMBER_OF_JOINTS, joint_name

# Every unordered pair of distinct actuators. Order within a pair is normalised
# to (lower, higher) so a pair has exactly one representation and set membership
# tests are unambiguous.
ALL_ACTUATOR_PAIRS: tuple[tuple[int, int], ...] = tuple(
    itertools.combinations(range(NUMBER_OF_JOINTS), 2)
)
NUMBER_OF_PAIRS = len(ALL_ACTUATOR_PAIRS)  # 66

# Training-time sampling mixture. A third of episodes stay healthy so the policy
# does not forget nominal locomotion; the rest are split between severe weakening
# and outright death, with weakening the more common case because it is both more
# physically realistic and a harder credit-assignment problem than a dead joint.
HEALTHY_EPISODE_FRACTION = 0.30
WEAK_EPISODE_FRACTION = 0.50
DEAD_EPISODE_FRACTION = 0.20

# Weakened actuators draw their retained-torque fraction log-uniformly. Log rather
# than linear sampling puts equal mass on each order of magnitude, so the severe
# end (a few percent of nominal) is represented rather than being swamped by the
# mild end.
WEAK_TORQUE_FRACTION_MINIMUM = 0.05
WEAK_TORQUE_FRACTION_MAXIMUM = 0.20

# The evaluation grid. Fixed and shared by every architecture so that reported
# numbers are averages over identical conditions.
EVALUATION_TORQUE_FRACTIONS: tuple[float, ...] = (
    0.0,
    0.025,
    0.05,
    0.075,
    0.10,
    0.15,
    0.20,
    0.25,
    0.50,
)


@dataclass(frozen=True)
class DegradationSample:
    """One episode's actuator condition.

    Attributes
    ----------
    pair:
        The two actuator indices affected.
    torque_fractions:
        Retained torque fraction for each member of ``pair``, same order.
    regime_label:
        ``"healthy"``, ``"weak"``, or ``"dead"``, so training curves can be
        broken down by condition.
    """

    pair: tuple[int, int]
    torque_fractions: tuple[float, float]
    regime_label: str

    def as_torque_scale_vector(self) -> np.ndarray:
        """Expand to a length-12 multiplier over all actuators.

        Unaffected actuators receive ``1.0``. This vector multiplies the nominal
        torque limits elementwise and is the only thing the simulator needs.
        """
        scale = np.ones(NUMBER_OF_JOINTS, dtype=np.float32)
        for actuator, fraction in zip(self.pair, self.torque_fractions):
            scale[actuator] = float(fraction)
        return scale

    def describe(self) -> str:
        first, second = self.pair
        return (
            f"{self.regime_label}: {joint_name(first)}={self.torque_fractions[0]:.3f}, "
            f"{joint_name(second)}={self.torque_fractions[1]:.3f}"
        )


@dataclass(frozen=True)
class DegradationSplit:
    """Disjoint training and held-out actuator-pair sets."""

    training_pairs: tuple[tuple[int, int], ...]
    held_out_pairs: tuple[tuple[int, int], ...]
    seed: int

    def validate(self) -> None:
        """Assert the split is a genuine partition of all 66 pairs.

        Overlap between training and held-out faults would silently convert a
        generalisation claim into a memorisation claim, so it is checked rather
        than assumed.
        """
        training = set(self.training_pairs)
        held_out = set(self.held_out_pairs)
        overlap = training & held_out
        if overlap:
            raise ValueError(
                f"{len(overlap)} actuator pair(s) appear in both splits: {sorted(overlap)}"
            )
        union = training | held_out
        if union != set(ALL_ACTUATOR_PAIRS):
            missing = set(ALL_ACTUATOR_PAIRS) - union
            raise ValueError(f"{len(missing)} actuator pair(s) missing from the split")


def build_degradation_split(
    *, held_out_count: int = 22, seed: int = 0
) -> DegradationSplit:
    """Partition the 66 actuator pairs into training and held-out sets.

    Parameters
    ----------
    held_out_count:
        How many pairs are withheld. The default of 22 leaves 44 for training.
    seed:
        Controls the permutation. Recorded on the result so the split can be
        reproduced exactly from the returned object alone.
    """
    if not 0 < held_out_count < NUMBER_OF_PAIRS:
        raise ValueError(
            f"held_out_count must lie in (0, {NUMBER_OF_PAIRS}), received {held_out_count}"
        )
    generator = np.random.default_rng(seed)
    permutation = generator.permutation(NUMBER_OF_PAIRS)
    held_out_indices = sorted(permutation[:held_out_count].tolist())
    training_indices = sorted(permutation[held_out_count:].tolist())

    split = DegradationSplit(
        training_pairs=tuple(ALL_ACTUATOR_PAIRS[index] for index in training_indices),
        held_out_pairs=tuple(ALL_ACTUATOR_PAIRS[index] for index in held_out_indices),
        seed=int(seed),
    )
    split.validate()
    return split


def sample_training_degradation(
    pairs: Sequence[tuple[int, int]],
    generator: np.random.Generator,
) -> DegradationSample:
    """Draw one episode's degradation condition from the training mixture.

    The pair is fixed for the whole episode. Re-sampling mid-episode would let a
    policy treat degradation as noise to be averaged over rather than a persistent
    condition to be diagnosed and compensated for, which is the behaviour under
    study.
    """
    pair = tuple(pairs[int(generator.integers(len(pairs)))])
    draw = float(generator.random())

    if draw < HEALTHY_EPISODE_FRACTION:
        return DegradationSample(pair=pair, torque_fractions=(1.0, 1.0), regime_label="healthy")

    if draw < HEALTHY_EPISODE_FRACTION + WEAK_EPISODE_FRACTION:
        fractions = tuple(
            float(_log_uniform(generator, WEAK_TORQUE_FRACTION_MINIMUM, WEAK_TORQUE_FRACTION_MAXIMUM))
            for _ in range(2)
        )
        return DegradationSample(pair=pair, torque_fractions=fractions, regime_label="weak")

    return DegradationSample(pair=pair, torque_fractions=(0.0, 0.0), regime_label="dead")


def _log_uniform(generator: np.random.Generator, low: float, high: float) -> float:
    """Sample uniformly in log space between ``low`` and ``high``."""
    if not 0.0 < low < high:
        raise ValueError(f"log-uniform bounds must satisfy 0 < low < high, got {low}, {high}")
    return float(math.exp(generator.uniform(math.log(low), math.log(high))))


def enumerate_evaluation_conditions(
    pairs: Iterable[tuple[int, int]],
    torque_fractions: Sequence[float] = EVALUATION_TORQUE_FRACTIONS,
) -> list[DegradationSample]:
    """Build the full deterministic evaluation grid.

    Every held-out pair is crossed with every torque fraction, applying the same
    fraction to both members of the pair. This is a *symmetric* compound fault;
    it keeps the grid one-dimensional in severity, which is what makes results
    comparable across pairs.

    The list is deterministic and ordered, so two runs evaluate identical
    conditions in identical order and paired comparisons stay aligned.
    """
    conditions: list[DegradationSample] = []
    for pair in pairs:
        for fraction in torque_fractions:
            if fraction >= 1.0:
                label = "healthy"
            elif fraction <= 0.0:
                label = "dead"
            else:
                label = "weak"
            conditions.append(
                DegradationSample(
                    pair=(int(pair[0]), int(pair[1])),
                    torque_fractions=(float(fraction), float(fraction)),
                    regime_label=label,
                )
            )
    return conditions


def apply_torque_scaling(
    nominal_torque_limits: np.ndarray, sample: DegradationSample
) -> np.ndarray:
    """Return degraded torque limits for one episode.

    Parameters
    ----------
    nominal_torque_limits:
        Length-12 array of healthy per-actuator torque ceilings, in newton-metres.
    sample:
        The episode's degradation condition.

    Notes
    -----
    This returns a new array rather than modifying in place. The nominal limits
    are reused for every episode, so mutating them would make degradation
    accumulate across the training run.
    """
    limits = np.asarray(nominal_torque_limits, dtype=np.float32)
    if limits.shape != (NUMBER_OF_JOINTS,):
        raise ValueError(
            f"expected {NUMBER_OF_JOINTS} nominal torque limits, received {limits.shape}"
        )
    return limits * sample.as_torque_scale_vector()


def degradation_summary(split: DegradationSplit) -> str:
    """Human-readable description of a split, for run logs."""
    return (
        f"DegradationSplit(seed={split.seed}): "
        f"{len(split.training_pairs)} training pairs, "
        f"{len(split.held_out_pairs)} held-out pairs, "
        f"{NUMBER_OF_PAIRS} total"
    )


__all__ = [
    "ALL_ACTUATOR_PAIRS",
    "DEAD_EPISODE_FRACTION",
    "DegradationSample",
    "DegradationSplit",
    "EVALUATION_TORQUE_FRACTIONS",
    "HEALTHY_EPISODE_FRACTION",
    "NUMBER_OF_PAIRS",
    "WEAK_EPISODE_FRACTION",
    "apply_torque_scaling",
    "build_degradation_split",
    "degradation_summary",
    "enumerate_evaluation_conditions",
    "sample_training_degradation",
]
