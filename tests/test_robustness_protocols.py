import numpy as np

from scripts.train import STRUCTURED_BASELINES
from holo.eval.emergence import (
    DEFAULT_CHECKPOINT_STEPS,
    analyze_emergence_checkpoint,
    emergence_event,
)
from holo.eval.statistics import (
    holm_adjust,
    interquartile_mean,
    kaplan_meier,
    logrank_test,
    wilson_interval,
)
from holo.morphology.symmetry import WRONG_CYCLIC_GROUP


def test_symmetry_network_cells_and_wrong_group_are_explicit():
    required = {
        "eq_joint_mlp_shared", "eq_gnn_shared", "eq_attention_shared",
        "eq_hodge_shared", "wrong_group_joint_mlp_shared",
        "wrong_group_gnn_shared", "wrong_group_attention_shared",
        "wrong_group_hodge_shared",
    }
    assert required.issubset(STRUCTURED_BASELINES)
    assert len(WRONG_CYCLIC_GROUP) == 4
    assert len({tuple(operation.foot_map.items()) for operation in WRONG_CYCLIC_GROUP}) == 4
    assert tuple(operation.name for operation in WRONG_CYCLIC_GROUP) == (
        "identity", "wrong_cycle_1", "wrong_cycle_2", "wrong_cycle_3"
    )


def test_contact_emergence_requires_three_persistent_viable_checkpoints():
    steps = np.arange(400)
    carrier = (steps % 20) < 10
    logs = {
        "contact_FL": carrier,
        "contact_FR": ~carrier,
        "contact_RL": ~carrier,
        "contact_RR": carrier,
        "forward_velocity": np.full(400, 0.4),
        "terminated_by_fall": np.zeros(400),
    }
    rows = [analyze_emergence_checkpoint(logs, training_step=step) for step in DEFAULT_CHECKPOINT_STEPS]
    assert all(row["terminal_gait"] == "trot" for row in rows)
    assert all(row["inside_trot_tolerance"] for row in rows)
    event = emergence_event(rows, training_budget=8_192_000)
    assert event["event_observed"] is True
    assert event["event_step"] == 0
    rows[1]["inside_trot_tolerance"] = False
    event = emergence_event(rows[:4], training_budget=8_192_000)
    assert event["event_observed"] is False
    assert event["right_censored"] is True


def test_robustness_statistics_keep_censoring_and_small_sample_definitions():
    assert interquartile_mean([0, 1, 2, 3]) == 1.5
    lower, upper = wilson_interval(0, 10)
    assert lower == 0.0 and 0.0 < upper < 0.5
    curve = kaplan_meier([1, 2, 2], [True, True, False])
    assert curve[-1]["censored"] == 1
    result = logrank_test({"early": ([1, 2, 3], [True] * 3), "late": ([5, 6, 7], [True] * 3)})
    assert result["chi_square"] > 0
    adjusted = holm_adjust({"a": {"pvalue": 0.01}, "b": {"pvalue": 0.04}})
    assert adjusted["a"] <= adjusted["b"]
