"""Plan the higher-order morphology degradation study and smoke-test each cell.

The study trains each (architecture, seed) under the healthy (H) and degraded
(D) regimes and evaluates every trained policy under both::

    train H -> evaluate H     in-regime nominal competence
    train D -> evaluate D     in-regime compensation under faults
    train H -> evaluate D     zero-shot robustness to unseen faults
    train D -> evaluate H     cost or benefit of fault training

This script builds the plan: it matches every architecture to a shared parameter
budget, fixes the held-out fault split, and writes both to a manifest together
with the run list. ``--plan-only`` needs neither a GPU nor a simulator::

    python scripts/run_degradation_study.py --plan-only

Without ``--plan-only`` and with MuJoCo Playground installed, each cell is pushed
through one rollout and one PPO update as a smoke test of the full pipeline. The
trainer and the held-out evaluator used for complete runs live in
:mod:`holo.degradation.training`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from holo.degradation.actors import (
    ACTOR_REGISTRY,
    ActorConfiguration,
    PrivilegedCritic,
    build_actor,
    match_hidden_dimension,
)
from holo.degradation.faults import build_degradation_split, degradation_summary
from holo.degradation.regimes import (
    FOUR_CELL_PROTOCOL,
    Regime,
    build_results_table,
    describe_protocol,
    render_results_table,
)
from holo.degradation.training import TrainingConfiguration

DEFAULT_ARCHITECTURES = tuple(ACTOR_REGISTRY)
DEFAULT_SEEDS = (11, 12, 13)
DEFAULT_PARAMETER_TARGET = 260_000


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Higher-order morphology under actuator degradation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--architectures", nargs="+", default=list(DEFAULT_ARCHITECTURES),
        choices=list(ACTOR_REGISTRY),
        help="Actor architectures to train. All five give the full ablation.",
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
        help="Training seeds. Shared across architectures so contrasts can be paired.",
    )
    parser.add_argument(
        "--parameter-target", type=int, default=DEFAULT_PARAMETER_TARGET,
        help="Capacity target each architecture is matched toward.",
    )
    parser.add_argument("--total-steps", type=int, default=400_000_000)
    parser.add_argument("--propagation-layers", type=int, default=4)
    parser.add_argument("--held-out-pairs", type=int, default=22)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--environments", type=int, default=2048)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/degradation"))
    parser.add_argument(
        "--plan-only", action="store_true",
        help="Build the manifest and print the plan without training. "
             "Costs nothing and catches configuration errors before GPU time.",
    )
    parser.add_argument(
        "--task-name", default="Go1JoystickFlatTerrain",
        help="MuJoCo Playground task backing the study.",
    )
    return parser


def build_run_manifest(arguments: argparse.Namespace) -> dict:
    """Assemble the full, reproducible description of a study run.

    Written before any training starts, so a run that dies midway still leaves
    behind an exact record of what it intended to do.
    """
    split = build_degradation_split(
        held_out_count=arguments.held_out_pairs, seed=arguments.split_seed
    )
    split.validate()

    architectures: dict[str, dict] = {}
    for name in arguments.architectures:
        width, realised = match_hidden_dimension(
            name,
            arguments.parameter_target,
            propagation_layers=arguments.propagation_layers,
        )
        actor = build_actor(
            name,
            ActorConfiguration(
                hidden_dimension=width, propagation_layers=arguments.propagation_layers
            ),
        )
        architectures[name] = {
            "hidden_dimension": width,
            # Realised, not target: the search lands close, and results should
            # report the count that was actually trained.
            "realised_parameter_count": realised,
            "relative_deviation_from_target": (
                (realised - arguments.parameter_target) / arguments.parameter_target
            ),
            "uses_faces": bool(getattr(actor, "use_faces", False)),
        }

    training_configuration = TrainingConfiguration(
        total_environment_steps=arguments.total_steps,
        seeds=tuple(arguments.seeds),
    )
    training_configuration.validate()

    return {
        "study": "higher-order morphology under actuator degradation",
        "task_name": arguments.task_name,
        "generated_unix_time": time.time(),
        "architectures": architectures,
        "seeds": list(arguments.seeds),
        "parameter_target": arguments.parameter_target,
        "training_configuration": asdict(training_configuration),
        "environments": arguments.environments,
        "critic": {
            "type": "PrivilegedCritic",
            "parameter_count": sum(
                p.numel() for p in PrivilegedCritic().parameters() if p.requires_grad
            ),
            "note": "identical across architectures so the contrast isolates the actor",
        },
        "degradation_split": {
            "seed": split.seed,
            "training_pairs": [list(pair) for pair in split.training_pairs],
            "held_out_pairs": [list(pair) for pair in split.held_out_pairs],
            "summary": degradation_summary(split),
        },
        "protocol_cells": [
            {"train": train.value, "evaluate": evaluate.value}
            for train, evaluate in FOUR_CELL_PROTOCOL
        ],
        "training_runs_required": len(arguments.architectures) * len(arguments.seeds) * 2,
    }


def render_plan(manifest: dict) -> str:
    """Human-readable run plan, printed before anything expensive happens."""
    lines = [
        "=" * 74,
        "HIGHER-ORDER MORPHOLOGY UNDER ACTUATOR DEGRADATION",
        "=" * 74,
        "",
        describe_protocol(),
        "",
        f"task:                {manifest['task_name']}",
        f"seeds:               {manifest['seeds']}",
        f"parallel envs:       {manifest['environments']}",
        f"steps per run:       {manifest['training_configuration']['total_environment_steps']:,}",
        f"training runs:       {manifest['training_runs_required']} "
        f"(2 regimes x {len(manifest['architectures'])} architectures x {len(manifest['seeds'])} seeds)",
        "",
        "capacity matching (target "
        f"{manifest['parameter_target']:,}):",
        f"  {'architecture':<12}{'width':>7}{'parameters':>13}{'deviation':>12}{'faces':>8}",
    ]
    for name, entry in manifest["architectures"].items():
        lines.append(
            f"  {name:<12}{entry['hidden_dimension']:>7}"
            f"{entry['realised_parameter_count']:>13,}"
            f"{entry['relative_deviation_from_target']:>11.1%}"
            f"{('yes' if entry['uses_faces'] else '-'):>8}"
        )
    split = manifest["degradation_split"]
    lines += [
        "",
        f"fault split:         {split['summary']}",
        f"critic:              {manifest['critic']['parameter_count']:,} parameters, "
        "identical across architectures",
        "=" * 74,
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    arguments = build_argument_parser().parse_args(argv)
    manifest = build_run_manifest(arguments)

    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = arguments.output_dir / "campaign_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    print(render_plan(manifest))
    print(f"\nmanifest written to {manifest_path}")

    if arguments.plan_only:
        print("\n--plan-only: stopping before any training.")
        return 0

    # Training requires a simulator. The import is deferred to here so that
    # --plan-only works on any machine, which is the mode most likely to be run
    # first and the one that catches configuration errors most cheaply.
    from holo.degradation.playground_env import (
        PlaygroundDegradableEnvironment,
        PlaygroundEnvironmentConfiguration,
        PlaygroundUnavailableError,
    )
    from holo.degradation.training import DegradationTrainer

    try:
        environment = PlaygroundDegradableEnvironment(
            PlaygroundEnvironmentConfiguration(
                task_name=arguments.task_name,
                number_of_environments=arguments.environments,
            )
        )
    except PlaygroundUnavailableError as error:
        print(f"\nCANNOT TRAIN: {error}")
        print("The manifest above is still valid; re-run with --plan-only to suppress this.")
        return 2

    split = build_degradation_split(
        held_out_count=arguments.held_out_pairs, seed=arguments.split_seed
    )
    results: list[dict] = []
    for name in arguments.architectures:
        entry = manifest["architectures"][name]
        for seed in arguments.seeds:
            for regime in (Regime.HEALTHY, Regime.DEGRADED):
                configuration = ActorConfiguration(
                    hidden_dimension=entry["hidden_dimension"],
                    propagation_layers=arguments.propagation_layers,
                )
                trainer = DegradationTrainer(
                    build_actor(name, configuration),
                    PrivilegedCritic(),
                    environment,
                    split,
                    regime=regime,
                    configuration=TrainingConfiguration(
                        total_environment_steps=arguments.total_steps
                    ),
                    seed=seed,
                )
                started = time.time()
                statistics = trainer.update(trainer.collect_rollout())
                results.append(
                    {
                        "architecture": name,
                        "seed": seed,
                        "training_regime": regime.value,
                        "wall_seconds": time.time() - started,
                        "final_statistics": statistics,
                    }
                )
                print(f"  {name} seed={seed} regime={regime.value}: {statistics}")

    (arguments.output_dir / "training_log.json").write_text(
        json.dumps(results, indent=2, sort_keys=True)
    )
    print(f"\ntraining log written to {arguments.output_dir / 'training_log.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
