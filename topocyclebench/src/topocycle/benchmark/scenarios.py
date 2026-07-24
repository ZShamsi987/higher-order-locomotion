"""Deterministic built-in benchmark scenario construction."""

from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np

from topocycle.adapters import AdapterOutput, QuadrupedGaitAdapter, SyntheticOscillatorAdapter

SCENARIOS = (
    "clean_fixed_topology",
    "additive_noise",
    "missing_edges",
    "dynamic_face_filling",
    "abrupt_topology_transitions",
    "cross_system_reuse",
    "topology_changing_transfer",
)


def _oscillator_graph(parameters: dict[str, Any]) -> SyntheticOscillatorAdapter:
    node_count = int(parameters.get("nodes", 6))
    cycle_count = max(1, int(parameters.get("cycles", 1)))
    nodes = [f"n{index}" for index in range(node_count)]
    edges: list[tuple[str, str]] = [
        (nodes[index], nodes[(index + 1) % node_count]) for index in range(node_count)
    ]
    candidate_chords = [
        pair
        for pair in combinations(nodes, 2)
        if pair not in edges and tuple(reversed(pair)) not in edges
    ]
    edges.extend(
        candidate_chords[: max(0, cycle_count - 1) + int(parameters.get("redundant_edges", 0))]
    )
    return SyntheticOscillatorAdapter(nodes, edges, metadata=parameters.get("system_metadata", {}))


def build_scenario(
    name: str,
    parameters: dict[str, Any] | None = None,
    *,
    seed: int = 0,
    adapter: str = "oscillator",
) -> AdapterOutput:
    """Build one of the required controlled scenarios."""
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario {name!r}; choose {', '.join(SCENARIOS)}")
    values = dict(parameters or {})
    steps = int(values.get("steps", values.get("samples", 200)))
    if adapter == "quadruped":
        quadruped = QuadrupedGaitAdapter(
            values.get("foot_names", ("front-left", "front-right", "rear-left", "rear-right")),
            robot_metadata=values.get("robot_metadata", {}),
        )
        common = {
            "gait": values.get("gait", "trot"),
            "steps": steps,
            "cycles": float(values.get("cycle_repetitions", 6.0)),
            "phase_noise": float(values.get("phase_noise", 0.0)),
            "measurement_noise": float(values.get("noise", 0.0)),
            "duty_factor": float(values.get("duty_factor", 0.6)),
            "mask_contact_edges": bool(values.get("mask_contact_edges", False)),
            "fill_contact_faces": bool(
                values.get(
                    "fill_contact_faces",
                    name
                    in {
                        "dynamic_face_filling",
                        "abrupt_topology_transitions",
                        "missing_edges",
                    },
                )
            ),
            "unavailable_feet": values.get("unavailable_feet"),
            "seed": seed,
        }
        if name == "additive_noise":
            common["measurement_noise"] = float(values.get("noise", 0.1))
        if name == "abrupt_topology_transitions":
            common["gait"] = "trot_to_pace"
        if name == "missing_edges":
            common["mask_contact_edges"] = bool(
                values.get("mask_contact_edges", values.get("unavailable_feet") is None)
            )
        if name == "topology_changing_transfer":
            disabled_name = str(values.get("disabled_foot", quadruped.foot_names[-1]))
            start = int(values.get("transition_index", steps // 2))
            common["disabled_feet"] = {index: [disabled_name] for index in range(start, steps)}
            common["fill_contact_faces"] = bool(values.get("fill_contact_faces", False))
        output = quadruped.generate(**common)
        output.metadata.update(scenario=name, parameters=values)
        if name == "cross_system_reuse":
            output.latent["transfer_edge_values"] = output.latent["clean_edge_values"].copy()
            output.metadata["transfer_systems"] = [
                values.get("source_geometry", {"model": "source", "scale": 1.0}),
                values.get("target_geometry", {"model": "target", "scale": 1.4}),
            ]
            output.metadata["same_combinatorial_structure"] = True
            output.metadata["semantic_generator_reused"] = True
        return output

    graph_values = dict(values)
    if name in {"dynamic_face_filling", "abrupt_topology_transitions"}:
        graph_values["cycles"] = max(2, int(graph_values.get("cycles", 1)))
    oscillator = _oscillator_graph(graph_values)
    common_oscillator: dict[str, Any] = {
        "steps": steps,
        "dt": float(values.get("dt", 0.02)),
        "natural_frequencies": values.get("natural_frequencies", 1.0),
        "coupling": float(values.get("coupling", 0.0)),
        "state": values.get("state", "traveling_wave"),
        "phase_noise": float(values.get("phase_noise", 0.0)),
        "measurement_noise": 0.0,
        "signal_amplitude": float(values.get("signal_amplitude", 1.0)),
        "seed": seed,
    }
    if name == "additive_noise":
        common_oscillator["measurement_noise"] = float(values.get("noise", 0.1))
    elif name == "missing_edges":
        rng = np.random.default_rng(seed)
        fraction = float(values.get("missing_fraction", 0.2))
        duration = int(values.get("missing_duration", 1))
        schedule: dict[int, list[str]] = {}
        edge_ids = oscillator.base_complex.edge_ids
        if values.get("contiguous", False):
            starts = rng.random((steps, len(edge_ids))) < fraction / max(duration, 1)
            for time_index, edge_index in np.argwhere(starts):
                for active_time in range(time_index, min(steps, time_index + duration)):
                    schedule.setdefault(int(active_time), []).append(edge_ids[int(edge_index)])
        else:
            hidden = rng.random((steps, len(edge_ids))) < fraction
            for time_index in range(steps):
                schedule[time_index] = [edge_ids[i] for i in np.flatnonzero(hidden[time_index])]
        common_oscillator["missing_edges"] = schedule
    elif name in {"dynamic_face_filling", "abrupt_topology_transitions"}:
        nodes = oscillator.base_complex.node_ids
        face = [nodes[0], nodes[1], nodes[2]]
        start = int(values.get("transition_index", steps // 3))
        finish = int(values.get("return_index", 2 * steps // 3))
        common_oscillator["face_schedule"] = {index: [face] for index in range(start, finish)}
    elif name == "topology_changing_transfer":
        start = int(values.get("transition_index", steps // 2))
        edge_id = str(values.get("removed_edge", oscillator.base_complex.edge_ids[0]))
        common_oscillator["edge_removals"] = {index: [edge_id] for index in range(start, steps)}
    output = oscillator.generate(**common_oscillator)
    output.metadata.update(scenario=name, parameters=values)
    if name == "cross_system_reuse":
        output.latent["transfer_edge_values"] = output.latent["clean_edge_values"].copy()
        output.metadata["transfer_systems"] = [
            values.get("source_geometry", {"scale": 1.0}),
            values.get("target_geometry", {"scale": 2.0}),
        ]
        output.metadata["same_combinatorial_structure"] = True
        output.metadata["semantic_generator_reused"] = True
    return output
