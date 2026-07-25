"""Markdown and self-contained HTML experiment reporting."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from topocycle.reporting.latex import write_latex_table


def _metadata(raw: pd.DataFrame) -> list[dict[str, Any]]:
    values = []
    for value in raw.get("metadata", []):
        try:
            values.append(json.loads(value) if isinstance(value, str) else dict(value))
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    return values


def _tie_statement(summary: pd.DataFrame, tolerance: float = 1e-8) -> str:
    column = "coordinate_mse_mean"
    if column not in summary or "descriptor" not in summary:
        return "A harmonic-versus-least-squares tie could not be assessed from this experiment."
    adaptive = summary[summary["descriptor"].str.contains("Adaptive", case=False, na=False)]
    fixed = summary[summary["descriptor"].str.contains("Fixed", case=False, na=False)]
    if adaptive.empty or fixed.empty:
        return "A harmonic-versus-least-squares tie could not be assessed because one method is absent."
    left, right = float(adaptive.iloc[0][column]), float(fixed.iloc[0][column])
    if not np.isfinite(left) or not np.isfinite(right):
        return (
            "The tie comparison is undefined because comparable coordinate errors were unavailable."
        )
    tied = abs(left - right) <= tolerance * max(1.0, abs(left), abs(right))
    return (
        f"Adaptive harmonic and fixed least squares {'tied' if tied else 'did not tie'} "
        f"under the configured tolerance ({left:.4g} versus {right:.4g})."
    )


def _data_uri(path: Path) -> str:
    mime = "image/png" if path.suffix.lower() == ".png" else "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _concise_summary(summary: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "scenario",
        "descriptor",
        "runs",
        "coordinate_mse_mean",
        "descriptor_availability_mean",
        "undefined_output_rate_mean",
        "coordinate_discontinuity_mean",
        "runtime_per_sample_mean",
    ]
    parameter_columns = [
        column
        for column in summary
        if column.startswith("parameter_")
        and not column.endswith(("_count", "_mean", "_std", "_median", "_low", "_high"))
    ]
    columns = [
        column
        for column in [*preferred[:2], *parameter_columns, *preferred[2:]]
        if column in summary
    ]
    return summary[columns] if columns else summary


def _markdown_table(frame: pd.DataFrame) -> str:
    """Render a compact Markdown table without an optional tabulate dependency."""
    display = frame.copy()
    for column in display.columns:
        display[column] = display[column].map(
            lambda value: (
                "" if pd.isna(value) else f"{value:.5g}" if isinstance(value, float) else str(value)
            )
        )
    headers = [str(column) for column in display.columns]
    rows = [[str(value).replace("|", "\\|") for value in row] for row in display.to_numpy()]
    return "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(row) + " |" for row in rows),
        ]
    )


def generate_report(result_directory: str | Path) -> tuple[Path, Path]:
    """Generate the required Markdown and self-contained HTML reports."""
    directory = Path(result_directory)
    raw = pd.read_parquet(directory / "raw_results.parquet")
    summary = pd.read_csv(directory / "summary.csv")
    manifest_path = directory / "manifest.yaml"
    manifest = (
        yaml.safe_load(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    metadata = _metadata(raw)
    topology_changed = any(bool(value.get("topology_changed")) for value in metadata)
    topology_modes = sorted(
        {mode for value in metadata for mode in value.get("topology_modes", [])}
    )
    policies = sorted(
        {str(value.get("missing_policy")) for value in metadata if value.get("missing_policy")}
    )
    undefined = int(
        round(float(raw["undefined_output_rate"].fillna(0).mul(raw["samples"].fillna(0)).sum()))
    )
    alignment = "Consecutive equal-dimensional bases used sign/orthogonal Procrustes alignment; dimension changes were reported as undefined comparisons."
    tie = _tie_statement(summary)
    figures = sorted((directory / "figures").glob("*.png"))

    lines = [
        f"# TopoCycleBench report: {manifest.get('experiment_id', directory.name)}",
        "",
        "## Experiment contract",
        "",
        f"- Topology modes observed: {len(topology_modes)}.",
        f"- Topology keys: {', '.join(topology_modes) if topology_modes else 'not recorded'}.",
        f"- Topology changed during the experiment: {'yes' if topology_changed else 'no'}.",
        f"- Missing-data policies: {', '.join(policies) if policies else 'not recorded'}.",
        f"- Basis alignment: {alignment}",
        f"- Estimated undefined descriptor samples: {undefined}; these remain visible in raw and aggregate results.",
        f"- Clean-case comparison: {tie}",
        "",
        "## Summary",
        "",
        _markdown_table(_concise_summary(summary)),
        "",
        "## Figures",
        "",
    ]
    for figure in figures:
        lines.extend(
            (
                f"### {figure.stem.replace('-', ' ').title()}",
                "",
                f"![{figure.stem}](figures/{figure.name})",
                "",
            )
        )
    lines.extend(
        (
            "## Reproducibility",
            "",
            "See `manifest.yaml` for configuration, descriptors, seeds, dataset hash, dependency versions, timestamp, and Git commit. "
            "Large coordinate arrays are stored in `arrays/`; they are not embedded in JSON.",
            "",
            "Undefined runs are not removed from `raw_results.parquet`. Aggregate columns include finite and undefined counts.",
        )
    )
    markdown = directory / "report.md"
    markdown.write_text("\n".join(lines), encoding="utf-8")

    table_html = _concise_summary(summary).to_html(index=False, border=0, classes="summary")
    figure_html = "".join(
        f"<section><h3>{html.escape(figure.stem.replace('-', ' ').title())}</h3>"
        f'<img src="{_data_uri(figure)}" alt="{html.escape(figure.stem)}"></section>'
        for figure in figures
    )
    html_document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>TopoCycleBench report</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 1100px; margin: 2rem auto; padding: 0 1rem; color: #172033; }}
h1,h2,h3 {{ color: #243b64; }} table {{ border-collapse: collapse; font-size: .82rem; width: 100%; overflow-x: auto; display: block; }}
th,td {{ border: 1px solid #d7dce5; padding: .35rem .5rem; text-align: right; }} th {{ background: #eef2f8; }}
img {{ max-width: 100%; height: auto; }} .contract {{ background: #f5f7fa; border-left: 4px solid #4c78a8; padding: 1rem 1.25rem; }}
</style></head><body>
<h1>TopoCycleBench report: {html.escape(str(manifest.get("experiment_id", directory.name)))}</h1>
<div class="contract"><h2>Experiment contract</h2><ul>
<li>Topology modes observed: {len(topology_modes)}.</li>
<li>Topology keys: {html.escape(", ".join(topology_modes) if topology_modes else "not recorded")}.</li>
<li>Topology changed: {"yes" if topology_changed else "no"}.</li>
<li>Missing-data policies: {html.escape(", ".join(policies) if policies else "not recorded")}.</li>
<li>Basis alignment: {html.escape(alignment)}</li>
<li>Estimated undefined descriptor samples: {undefined}.</li>
<li>{html.escape(tie)}</li></ul></div>
<h2>Summary</h2>{table_html}<h2>Figures</h2>{figure_html}
<h2>Reproducibility</h2><p>Configuration and environment metadata are in <code>manifest.yaml</code> and <code>environment.json</code>. Raw failures remain in <code>raw_results.parquet</code>.</p>
</body></html>"""
    html_path = directory / "report.html"
    html_path.write_text(html_document, encoding="utf-8")
    write_latex_table(summary, directory / "tables" / "summary.tex")
    return markdown, html_path
