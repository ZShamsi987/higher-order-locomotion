import json
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from topocycle.benchmark import BenchmarkRunner
from topocycle.cli import app


def test_complete_benchmark_report_workflow(tmp_path):
    result = BenchmarkRunner().run(
        {
            "experiment_id": "integration",
            "scenario": "clean_fixed_topology",
            "adapter": "oscillator",
            "seed": 2,
            "trials": 1,
            "parameters": {"nodes": 4, "steps": 10},
            "descriptors": [
                {"name": "adaptive_harmonic", "missing_policy": "error"},
                {"name": "fixed_least_squares", "missing_policy": "error"},
            ],
        },
        output_directory=tmp_path / "results",
    )
    required = [
        "manifest.yaml",
        "environment.json",
        "raw_results.parquet",
        "summary.csv",
        "summary.json",
        "report.md",
        "report.html",
        "tables/summary.tex",
    ]
    assert all((result / path).exists() for path in required)
    raw = pd.read_parquet(result / "raw_results.parquet")
    assert set(raw["descriptor"]) == {
        "AdaptiveHarmonicDescriptor",
        "FixedLeastSquaresCycleDescriptor",
    }
    report = (result / "report.md").read_text()
    assert "tied" in report
    assert "undefined" in report


def test_cli_validate_inspect_decompose_and_generate(tmp_path):
    runner = CliRunner()
    fixtures = Path(__file__).parents[1] / "fixtures"
    validated = runner.invoke(app, ["validate", str(fixtures / "one_cycle.yaml")])
    assert validated.exit_code == 0
    assert json.loads(validated.stdout)["valid"]
    inspected = runner.invoke(app, ["inspect", str(fixtures / "filled_triangle.yaml")])
    assert inspected.exit_code == 0
    assert json.loads(inspected.stdout)["betti_1"] == 0
    decomposed = runner.invoke(
        app,
        ["decompose", str(fixtures / "one_cycle.yaml"), str(fixtures / "circulation_signal.json")],
    )
    assert decomposed.exit_code == 0
    assert json.loads(decomposed.stdout)["reconstruction_error"] < 1e-10
    generated = runner.invoke(
        app,
        [
            "generate",
            "quadruped",
            "--gait",
            "trot",
            "--steps",
            "8",
            "--output",
            str(tmp_path / "gait"),
        ],
    )
    assert generated.exit_code == 0
    assert (tmp_path / "gait" / "arrays" / "edge_signals.npz").exists()
