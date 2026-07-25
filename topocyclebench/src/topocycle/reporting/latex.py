"""LaTeX table fragment export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_latex_table(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a booktabs-compatible LaTeX table fragment."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        frame.to_latex(index=False, float_format=lambda value: f"{value:.4g}"),
        encoding="utf-8",
    )
    return destination
