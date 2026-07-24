"""JSON/YAML cell-complex persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from topocycle.models.complex import CellComplex


def load_complex(path: str | Path) -> CellComplex:
    """Load a concise or fully serialized complex from JSON or YAML."""
    source = Path(path)
    text = source.read_text(encoding="utf-8")
    value: Any = (
        yaml.safe_load(text) if source.suffix.lower() in {".yaml", ".yml"} else json.loads(text)
    )
    if not isinstance(value, dict):
        raise ValueError("Complex file must contain a mapping")
    return CellComplex.from_dict(value)


def save_complex(complex_: CellComplex, path: str | Path) -> Path:
    """Save a complex as JSON or YAML according to the file suffix."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    value = complex_.to_dict()
    if destination.suffix.lower() in {".yaml", ".yml"}:
        destination.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    else:
        destination.write_text(json.dumps(value, indent=2), encoding="utf-8")
    return destination
