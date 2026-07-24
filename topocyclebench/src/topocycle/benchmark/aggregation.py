"""Failure-aware benchmark aggregation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def aggregate_results(
    raw: pd.DataFrame,
    *,
    group_by: Sequence[str] = ("scenario", "descriptor"),
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Aggregate numeric metrics with mean/std/median/CI/count and missing count."""
    if raw.empty:
        return pd.DataFrame(columns=list(group_by))
    missing_groups = [column for column in group_by if column not in raw.columns]
    if missing_groups:
        raise ValueError(f"Aggregation columns not present: {missing_groups}")
    z_score = 1.96 if confidence == 0.95 else 1.96
    numeric = [
        column
        for column in raw.select_dtypes(include=[np.number]).columns
        if column not in {*group_by, "trial", "seed"}
    ]
    rows: list[dict[str, object]] = []
    grouped = raw.groupby(list(group_by), dropna=False, sort=True)
    for keys, frame in grouped:
        key_values = keys if isinstance(keys, tuple) else (keys,)
        record: dict[str, object] = dict(zip(group_by, key_values, strict=True))
        record["runs"] = len(frame)
        for metric in numeric:
            values = pd.to_numeric(frame[metric], errors="coerce")
            finite = values[np.isfinite(values)]
            count = int(len(finite))
            record[f"{metric}_count"] = count
            record[f"{metric}_undefined_count"] = int(len(values) - count)
            record[f"{metric}_mean"] = float(finite.mean()) if count else np.nan
            record[f"{metric}_std"] = (
                float(finite.std(ddof=1)) if count > 1 else 0.0 if count else np.nan
            )
            record[f"{metric}_median"] = float(finite.median()) if count else np.nan
            sem = float(finite.std(ddof=1) / np.sqrt(count)) if count > 1 else 0.0
            record[f"{metric}_ci_low"] = float(finite.mean() - z_score * sem) if count else np.nan
            record[f"{metric}_ci_high"] = float(finite.mean() + z_score * sem) if count else np.nan
        rows.append(record)
    return pd.DataFrame(rows)
