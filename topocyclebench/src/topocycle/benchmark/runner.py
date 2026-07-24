"""Deterministic parameter-sweep benchmark runner and persistence."""

from __future__ import annotations

import itertools
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from topocycle.adapters import AdapterOutput
from topocycle.benchmark.aggregation import aggregate_results
from topocycle.benchmark.manifests import create_manifest, stable_hash
from topocycle.benchmark.metrics import (
    balanced_classification_accuracy,
    basis_alignment_score,
    classification_accuracy,
    coordinate_discontinuity,
    coordinate_mean_squared_error,
    cross_system_coordinate_agreement,
    descriptor_availability,
    memory_use_bytes,
    nearest_centroid_predictions,
    recovery_time,
    transition_detection_latency,
    undefined_output_rate,
)
from topocycle.benchmark.scenarios import build_scenario
from topocycle.decomposition import hodge_decompose
from topocycle.descriptors import (
    AdaptiveHarmonicDescriptor,
    CycleDescriptor,
    DirectDifferenceDescriptor,
    FixedLeastSquaresCycleDescriptor,
)
from topocycle.models.results import BenchmarkResult, HarmonicCoordinate
from topocycle.models.signals import EdgeSignal

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Job:
    trial: int
    seed: int
    parameters: dict[str, Any]
    descriptor: dict[str, Any]


@dataclass
class _JobOutput:
    result: BenchmarkResult
    coordinates: list[np.ndarray]
    defined: np.ndarray
    transitions: list[dict[str, Any]]


def load_benchmark_config(path: str | Path) -> dict[str, Any]:
    """Load and minimally validate a YAML benchmark configuration."""
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Benchmark configuration must be a YAML mapping")
    if "scenario" not in value:
        raise ValueError("Benchmark configuration requires 'scenario'")
    return value


def _expand_sweep(parameters: dict[str, Any], sweep: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if not sweep:
        return [dict(parameters)]
    keys = list(sweep)
    return [
        dict(parameters) | dict(zip(keys, combination, strict=True))
        for combination in itertools.product(*(sweep[key] for key in keys))
    ]


def _normalize_descriptor_config(value: str | dict[str, Any]) -> dict[str, Any]:
    return {"name": value} if isinstance(value, str) else dict(value)


def _descriptor(configuration: dict[str, Any]) -> CycleDescriptor:
    name = str(configuration.get("name", "adaptive_harmonic")).lower().replace("-", "_")
    options = {key: value for key, value in configuration.items() if key != "name"}
    if name in {"adaptive", "adaptive_harmonic", "adaptiveharmonicdescriptor"}:
        return AdaptiveHarmonicDescriptor(**options)
    if name in {"fixed", "fixed_least_squares", "fixedleastsquarescycledescriptor"}:
        return FixedLeastSquaresCycleDescriptor(**options)
    if name in {"direct", "direct_difference", "directdifferencedescriptor"}:
        return DirectDifferenceDescriptor(**options)
    raise ValueError(f"Unknown descriptor {configuration.get('name')!r}")


def _as_results(value: HarmonicCoordinate | list[HarmonicCoordinate]) -> list[HarmonicCoordinate]:
    return value if isinstance(value, list) else [value]


def _clean_signals(dataset: AdapterOutput) -> list[EdgeSignal]:
    clean = np.asarray(dataset.latent.get("clean_edge_values"), dtype=float)
    base_edge_ids = tuple(map(str, dataset.metadata.get("base_edge_ids", ())))
    if clean.ndim != 2 or clean.shape[1] != len(base_edge_ids):
        return dataset.signals
    base_index = {edge_id: index for index, edge_id in enumerate(base_edge_ids)}
    signals = []
    for row, snapshot in zip(clean, dataset.sequence.snapshots, strict=True):
        values = np.array([row[base_index[edge_id]] for edge_id in snapshot.complex.edge_ids])
        signals.append(EdgeSignal.from_array(snapshot.complex, values, {"ground_truth": True}))
    return signals


def _evaluate_job(
    config: dict[str, Any],
    job: _Job,
) -> _JobOutput:
    scenario = str(config["scenario"])
    adapter_name = str(config.get("adapter", "oscillator"))
    construction_start = time.perf_counter()
    dataset = build_scenario(scenario, job.parameters, seed=job.seed, adapter=adapter_name)
    construction_time = time.perf_counter() - construction_start
    clean_signals = _clean_signals(dataset)

    truth_descriptor = _descriptor(job.descriptor)
    truth_descriptor.fit(dataset.sequence)
    try:
        truth = _as_results(truth_descriptor.transform(clean_signals, dataset.sequence))
    except Exception:
        truth = [
            HarmonicCoordinate(np.empty(0), False, reason="truth_descriptor_undefined")
            for _ in clean_signals
        ]

    descriptor = _descriptor(job.descriptor)
    fit_start = time.perf_counter()
    descriptor.fit(dataset.sequence)
    fit_time = time.perf_counter() - fit_start
    transform_start = time.perf_counter()
    try:
        transformed = _as_results(descriptor.transform(dataset.signals, dataset.sequence))
    except Exception as error:
        LOGGER.warning("Descriptor %s failed: %s", descriptor.metadata()["name"], error)
        transformed = [
            HarmonicCoordinate(np.empty(0), False, reason=f"exception:{type(error).__name__}")
            for _ in dataset.signals
        ]
    transform_time = time.perf_counter() - transform_start

    paired_errors = [
        coordinate_mean_squared_error(reference.values, estimate.values)
        if reference.defined and estimate.defined
        else np.nan
        for reference, estimate in zip(truth, transformed, strict=True)
    ]
    finite_errors = np.asarray(paired_errors, dtype=float)
    dimension_mismatches = sum(
        reference.defined and estimate.defined and reference.values.shape != estimate.values.shape
        for reference, estimate in zip(truth, transformed, strict=True)
    )
    projection_errors = np.asarray(
        [
            result.projection_error
            if result.defined and result.projection_error is not None
            else np.nan
            for result in transformed
        ],
        dtype=float,
    )
    transition_indices = [
        transition.current_index
        for transition in dataset.sequence.transitions
        if "topology_unchanged" not in transition.changes
    ]
    detected_indices = [transition.current_index for transition in dataset.sequence.transitions]
    alignment_scores = [
        transition.alignment.score if transition.alignment is not None else None
        for transition in dataset.sequence.transitions
    ]
    predictions = (
        nearest_centroid_predictions(transformed, dataset.labels)
        if dataset.labels is not None
        else np.array([], dtype=str)
    )
    defined = np.asarray([result.defined for result in transformed], dtype=bool)

    boundary_values = [
        snapshot.operator_bundle.boundary_residual for snapshot in dataset.sequence.snapshots
    ]
    hodge_reconstruction = np.nan
    energy_fractions = {"gradient": np.nan, "curl": np.nan, "harmonic": np.nan}
    for signal, snapshot in zip(dataset.signals, dataset.sequence.snapshots, strict=True):
        values = signal.to_array(snapshot.complex)
        if np.all(np.isfinite(values)):
            decomposition = hodge_decompose(snapshot.complex, values)
            hodge_reconstruction = decomposition.reconstruction_error
            energy_fractions = {
                name: decomposition.energy[f"{name}_fraction"]
                for name in ("gradient", "curl", "harmonic")
            }
            break
    metrics: dict[str, float | int | None] = {
        "coordinate_mse": float(np.nanmean(finite_errors))
        if np.any(np.isfinite(finite_errors))
        else np.nan,
        "coordinate_comparable_samples": int(np.isfinite(finite_errors).sum()),
        "coordinate_dimension_mismatches": int(dimension_mismatches),
        "descriptor_availability": descriptor_availability(transformed),
        "undefined_output_rate": undefined_output_rate(transformed),
        "projection_residual": float(np.nanmean(projection_errors))
        if np.any(np.isfinite(projection_errors))
        else np.nan,
        "classification_accuracy": classification_accuracy(dataset.labels, predictions)
        if dataset.labels is not None
        else np.nan,
        "balanced_classification_accuracy": balanced_classification_accuracy(
            dataset.labels, predictions
        )
        if dataset.labels is not None
        else np.nan,
        "transition_detection_latency": transition_detection_latency(
            transition_indices, detected_indices
        ),
        "recovery_time": recovery_time(defined, transition_indices),
        "coordinate_discontinuity": coordinate_discontinuity(transformed, transition_indices),
        "basis_alignment_score": basis_alignment_score(alignment_scores),
        "runtime_per_sample": transform_time / max(len(transformed), 1),
        "operator_construction_time": construction_time + fit_time,
        "memory_use_bytes": memory_use_bytes(
            dataset.signal_batch().values,
            *[snapshot.harmonic_basis.vectors for snapshot in dataset.sequence.snapshots],
        ),
        "boundary_identity_residual": max(boundary_values, default=0.0),
        "hodge_reconstruction_residual": float(hodge_reconstruction),
        "gradient_energy_fraction": float(energy_fractions["gradient"]),
        "curl_energy_fraction": float(energy_fractions["curl"]),
        "harmonic_energy_fraction": float(energy_fractions["harmonic"]),
        "cross_system_coordinate_agreement": (
            cross_system_coordinate_agreement(
                np.concatenate([value.values for value in truth if value.defined]),
                np.concatenate([value.values for value in truth if value.defined]),
            )
            if scenario == "cross_system_reuse"
            and any(value.defined and value.values.size for value in truth)
            else np.nan
        ),
        "topology_mode_count": len(dataset.sequence.topology_modes),
        "topology_transition_count": len(transition_indices),
        "samples": len(transformed),
    }
    scalar_parameters = {
        f"parameter_{key}": value
        for key, value in job.parameters.items()
        if isinstance(value, (str, int, float, bool)) or value is None
    }
    metrics.update(scalar_parameters)
    result = BenchmarkResult(
        scenario,
        descriptor.metadata()["name"],
        job.trial,
        job.seed,
        metrics,
        job.parameters,
        {
            "descriptor": descriptor.metadata(),
            "missing_policy": descriptor.metadata().get("missing_policy"),
            "topology_changed": dataset.sequence.topology_changed,
            "topology_modes": list(dataset.sequence.topology_modes),
            "undefined_reasons": [result.reason for result in transformed if not result.defined],
            "rebasing_reports": [
                transition.to_dict()
                for transition in dataset.sequence.transitions
                if "topology_unchanged" not in transition.changes
            ],
        },
    )
    return _JobOutput(
        result,
        [result.values for result in transformed],
        defined,
        [transition.to_dict() for transition in dataset.sequence.transitions],
    )


class BenchmarkRunner:
    """Run sweeps, persist raw/summary results, plots, and reproducible reports."""

    def __init__(self, *, workers: int = 1) -> None:
        self.workers = max(1, int(workers))

    def run(
        self,
        configuration: dict[str, Any] | str | Path,
        *,
        output_directory: str | Path | None = None,
    ) -> Path:
        """Execute a benchmark configuration and return its result directory."""
        config = (
            load_benchmark_config(configuration)
            if isinstance(configuration, (str, Path))
            else dict(configuration)
        )
        if "scenario" not in config:
            raise ValueError("Benchmark configuration requires 'scenario'")
        experiment_id = str(
            config.get("experiment_id")
            or f"{config['scenario']}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        )
        result_directory = Path(output_directory or config.get("output", "results"))
        if result_directory.name != experiment_id and output_directory is None:
            result_directory = result_directory / experiment_id
        for name in ("arrays", "figures", "tables"):
            (result_directory / name).mkdir(parents=True, exist_ok=True)

        parameters = dict(config.get("parameters", {}))
        parameter_sets = _expand_sweep(parameters, dict(config.get("sweep", {})))
        trials = int(config.get("trials", 1))
        base_seed = int(config.get("seed", 0))
        descriptor_configs = [
            _normalize_descriptor_config(value)
            for value in config.get(
                "descriptors",
                [
                    {"name": "adaptive_harmonic", "missing_policy": "masked_least_squares"},
                    {"name": "fixed_least_squares", "missing_policy": "masked_least_squares"},
                    {"name": "direct_difference", "missing_policy": "drop_sample"},
                ],
            )
        ]
        jobs: list[_Job] = []
        for parameter_index, parameter_values in enumerate(parameter_sets):
            for trial in range(trials):
                seed = base_seed + parameter_index * 100_003 + trial
                for descriptor_config in descriptor_configs:
                    jobs.append(_Job(trial, seed, parameter_values, descriptor_config))
        if self.workers == 1:
            outputs = [_evaluate_job(config, job) for job in jobs]
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                outputs = list(executor.map(lambda job: _evaluate_job(config, job), jobs))

        raw_records = []
        for index, output in enumerate(outputs):
            record = output.result.to_record()
            record["configuration"] = json.dumps(output.result.configuration, sort_keys=True)
            record["metadata"] = json.dumps(output.result.metadata, sort_keys=True)
            raw_records.append(record)
            object_coordinates = np.empty(len(output.coordinates), dtype=object)
            object_coordinates[:] = output.coordinates
            np.savez_compressed(
                result_directory / "arrays" / f"run-{index:04d}.npz",
                coordinates=object_coordinates,
                defined=output.defined,
            )
            (result_directory / "arrays" / f"run-{index:04d}-transitions.json").write_text(
                json.dumps(output.transitions, indent=2), encoding="utf-8"
            )
        raw = pd.DataFrame(raw_records)
        group_columns = ["scenario", "descriptor"] + [
            column for column in raw.columns if column.startswith("parameter_")
        ]
        summary = aggregate_results(raw, group_by=group_columns)
        raw.to_parquet(result_directory / "raw_results.parquet", index=False)
        summary.to_csv(result_directory / "summary.csv", index=False)
        (result_directory / "summary.json").write_text(
            summary.to_json(orient="records", indent=2), encoding="utf-8"
        )
        summary.to_csv(result_directory / "tables" / "summary.csv", index=False)
        (result_directory / "tables" / "summary.tex").write_text(
            summary.to_latex(index=False, float_format=lambda value: f"{value:.4g}"),
            encoding="utf-8",
        )

        manifest = create_manifest(
            experiment_id,
            config,
            descriptor_configs,
            sorted({job.seed for job in jobs}),
            repository_path=Path.cwd(),
            input_dataset_hash=stable_hash(
                {
                    "scenario": config["scenario"],
                    "adapter": config.get("adapter", "oscillator"),
                    "parameter_sets": parameter_sets,
                    "seeds": sorted({job.seed for job in jobs}),
                }
            ),
        )
        (result_directory / "manifest.yaml").write_text(
            yaml.safe_dump(manifest.to_dict(), sort_keys=False), encoding="utf-8"
        )
        (result_directory / "environment.json").write_text(
            json.dumps(manifest.environment, indent=2), encoding="utf-8"
        )

        from topocycle.reporting import generate_report
        from topocycle.visualization import generate_standard_figures

        generate_standard_figures(raw, summary, result_directory / "figures")
        generate_report(result_directory)
        return result_directory


def compare_results(result_directories: list[str | Path], output_directory: str | Path) -> Path:
    """Combine raw results from existing experiments and regenerate summaries/reports."""
    destination = Path(output_directory)
    for name in ("arrays", "figures", "tables"):
        (destination / name).mkdir(parents=True, exist_ok=True)
    frames = [pd.read_parquet(Path(path) / "raw_results.parquet") for path in result_directories]
    raw = pd.concat(frames, ignore_index=True)
    summary = aggregate_results(raw)
    raw.to_parquet(destination / "raw_results.parquet", index=False)
    summary.to_csv(destination / "summary.csv", index=False)
    summary.to_csv(destination / "tables" / "summary.csv", index=False)
    (destination / "summary.json").write_text(
        summary.to_json(orient="records", indent=2), encoding="utf-8"
    )
    manifest = {
        "experiment_id": destination.name,
        "comparison_sources": [str(Path(path).resolve()) for path in result_directories],
        "created_at": datetime.now(UTC).isoformat(),
    }
    (destination / "manifest.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    from topocycle.benchmark.manifests import environment_metadata

    (destination / "environment.json").write_text(
        json.dumps(environment_metadata(), indent=2), encoding="utf-8"
    )
    from topocycle.reporting import generate_report
    from topocycle.visualization import generate_standard_figures

    generate_standard_figures(raw, summary, destination / "figures")
    generate_report(destination)
    return destination
