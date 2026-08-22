"""Higher-order morphology priors for quadruped control under actuator degradation.

Tests whether giving a policy explicit rank-2 structure (legs and the trunk as
cells of their own, not only the edges bounding them) helps it coordinate
whole-body compensation when actuators lose torque authority. The five actors
are width-searched toward a shared parameter target and report their realised
counts, all share one privileged critic, and the seed is the unit of analysis.

Modules
-------
``go1_complex``
    12-node / 16-edge / 5-face cell complex with incidence operators ``B1`` and
    ``B2``; checks ``B1 @ B2 == 0`` on construction.
``features``
    Reshapes the flat 48-dimensional observation into ``(12, 20)`` joint features.
``propagation``
    Multi-rank Hodge message passing (Laplacians within a rank, incidence
    operators across ranks, gating, RMS normalisation, residual updates).
``actors``
    MLP-C, MLP-D, GCN, Hodge-L, Hodge-F and the shared privileged critic.
``faults``
    Torque-scaling fault model, the 66 actuator pairs, the disjoint
    training/held-out split, and the evaluation severity grid.
``playground_env``
    MuJoCo Playground adapter, imported lazily so the rest runs without a GPU stack.
``training``
    PPO driver with degradation-aware rollouts and held-out evaluation.
``regimes``
    Healthy/degraded regimes, the four-cell train x evaluate protocol, outcome
    metrics, and seed-paired contrasts.
"""

from holo.degradation.actors import (
    ACTOR_REGISTRY,
    ActorConfiguration,
    BaseActor,
    PrivilegedCritic,
    build_actor,
    build_matched_actor_suite,
    match_hidden_dimension,
)
from holo.degradation.faults import (
    ALL_ACTUATOR_PAIRS,
    DegradationSample,
    DegradationSplit,
    build_degradation_split,
    enumerate_evaluation_conditions,
    sample_training_degradation,
)
from holo.degradation.features import (
    JOINT_FEATURE_DIMENSION,
    OBSERVATION_DIMENSION,
    build_joint_features,
)
from holo.degradation.go1_complex import (
    Go1CellComplex,
    build_go1_cell_complex,
    summarize_complex,
)
from holo.degradation.training import (
    DegradableVectorEnvironment,
    DegradationTrainer,
    TrainingConfiguration,
    evaluate_held_out,
)
from holo.degradation.regimes import (
    FOUR_CELL_PROTOCOL,
    Regime,
    RegimeSummary,
    RolloutOutcome,
    build_results_table,
    paired_seed_differences,
    render_results_table,
    summarise_regime_cell,
)

__all__ = [
    "ACTOR_REGISTRY",
    "DegradableVectorEnvironment",
    "DegradationTrainer",
    "TrainingConfiguration",
    "evaluate_held_out",
    "ALL_ACTUATOR_PAIRS",
    "ActorConfiguration",
    "BaseActor",
    "DegradationSample",
    "DegradationSplit",
    "FOUR_CELL_PROTOCOL",
    "Go1CellComplex",
    "JOINT_FEATURE_DIMENSION",
    "OBSERVATION_DIMENSION",
    "PrivilegedCritic",
    "Regime",
    "RegimeSummary",
    "RolloutOutcome",
    "build_actor",
    "build_degradation_split",
    "build_go1_cell_complex",
    "build_joint_features",
    "build_matched_actor_suite",
    "build_results_table",
    "enumerate_evaluation_conditions",
    "match_hidden_dimension",
    "paired_seed_differences",
    "render_results_table",
    "sample_training_degradation",
    "summarise_regime_cell",
    "summarize_complex",
]
