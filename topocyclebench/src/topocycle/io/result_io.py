"""Adapter-output and numerical-result persistence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from topocycle.adapters.base import AdapterOutput
from topocycle.io.signal_io import save_signal_batch


def save_adapter_output(output: AdapterOutput, directory: str | Path) -> Path:
    """Save generated data with arrays separate from JSON metadata."""
    destination = Path(directory)
    arrays = destination / "arrays"
    arrays.mkdir(parents=True, exist_ok=True)
    save_signal_batch(output.signal_batch(), arrays / "edge_signals.npz")
    for name, value in output.latent.items():
        np.savez_compressed(arrays / f"{name}.npz", values=np.asarray(value))
    (destination / "metadata.json").write_text(
        json.dumps(output.to_metadata_dict(), indent=2), encoding="utf-8"
    )
    (destination / "sequence.json").write_text(
        json.dumps(output.sequence.to_dict(), indent=2), encoding="utf-8"
    )
    if output.labels is not None:
        (destination / "labels.json").write_text(
            json.dumps(output.labels.tolist(), indent=2), encoding="utf-8"
        )
    return destination
