"""Edge signal and signal-batch persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from topocycle.models.complex import CellComplex
from topocycle.models.signals import EdgeSignal, SignalBatch


def load_edge_signal(path: str | Path, complex_: CellComplex) -> EdgeSignal:
    """Load one signal from JSON, NumPy, CSV, or TSV."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".json":
        value = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(value, dict) and isinstance(value.get("values"), list):
            if value["values"] and isinstance(value["values"][0], dict):
                return EdgeSignal.from_dict(value)
            return EdgeSignal.from_array(complex_, value["values"], value.get("metadata", {}))
        if isinstance(value, dict):
            return EdgeSignal.from_mapping(value)
        return EdgeSignal.from_array(complex_, value)
    if suffix in {".npy", ".npz"}:
        loaded = np.load(source)
        values = loaded if suffix == ".npy" else loaded["values"]
        return EdgeSignal.from_array(complex_, np.asarray(values).reshape(-1))
    separator = "\t" if suffix == ".tsv" else ","
    frame = pd.read_csv(source, sep=separator)
    if {"source", "target", "value"} <= set(frame.columns):
        return EdgeSignal.from_mapping(
            {(row.source, row.target): row.value for row in frame.itertuples(index=False)}
        )
    return EdgeSignal.from_array(complex_, frame.iloc[0].to_numpy(dtype=float))


def save_edge_signal(signal: EdgeSignal, path: str | Path) -> Path:
    """Save one edge signal to JSON."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(signal.to_dict(), indent=2), encoding="utf-8")
    return destination


def save_signal_batch(batch: SignalBatch, path: str | Path) -> Path:
    """Save large signal arrays as compressed NumPy data."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    assert batch.observation_masks is not None
    timestamps = batch.timestamps if batch.timestamps is not None else np.empty(0, dtype=float)
    np.savez_compressed(
        destination,
        values=batch.values,
        edge_ids=np.asarray(batch.edge_ids, dtype=str),
        timestamps=timestamps,
        has_timestamps=np.asarray(batch.timestamps is not None),
        observation_masks=batch.observation_masks,
    )
    return destination


def load_signal_batch(path: str | Path) -> SignalBatch:
    """Load a compressed signal batch created by :func:`save_signal_batch`."""
    value = np.load(Path(path), allow_pickle=False)
    timestamps = value["timestamps"] if bool(value["has_timestamps"]) else None
    return SignalBatch(
        value["values"],
        tuple(value["edge_ids"].astype(str)),
        timestamps,
        value["observation_masks"],
    )
