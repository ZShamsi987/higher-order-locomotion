import numpy as np

from holo.eval.robustness import (
    paired_binary_exact,
    paired_sign_flip_pvalue,
    sensitivity_event,
    stratified_paired_bootstrap,
)


def test_paired_binary_exact_retains_zeros_and_pair_direction():
    result = paired_binary_exact([1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0])
    assert result["candidate_successes"] == 2
    assert result["control_successes"] == 1
    assert result["favorable_discordant_pairs"] == 2
    assert result["unfavorable_discordant_pairs"] == 1


def test_contact_sensitivity_requires_consecutive_viable_cycling_checkpoints():
    checkpoints = [
        {"training_step": step, "valid": True, "viability_guard": viable,
         "every_foot_cycles": True, "trot_distance_cycles": distance}
        for step, viable, distance in (
            (0, True, 0.09), (573440, False, 0.09),
            (1146880, True, 0.09), (2293760, True, 0.09),
        )
    ]
    assert sensitivity_event(
        checkpoints, threshold=0.10, persistence=2, training_budget=8192000
    ) == (1146880, True)
    assert sensitivity_event(
        checkpoints, threshold=0.10, persistence=3, training_budget=8192000
    ) == (8192000, False)


def test_stratified_bootstrap_preserves_pairing_and_strata():
    control = np.zeros((2, 5))
    candidate = np.ones((2, 5))
    result = stratified_paired_bootstrap(
        candidate, control, lambda left, right: float(np.mean(left - right)),
        seed=1, samples=100,
    )
    assert result == {"estimate": 1.0, "ci95": [1.0, 1.0]}


def test_paired_sign_flip_detects_uniform_positive_effect():
    assert paired_sign_flip_pvalue(
        np.ones((2, 8)), np.zeros((2, 8)), seed=4, samples=20_000
    ) < 0.001
