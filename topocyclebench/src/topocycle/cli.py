"""Typed ``topocycle`` command-line interface."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from topocycle import __version__
from topocycle.adapters import QuadrupedGaitAdapter, SyntheticOscillatorAdapter
from topocycle.benchmark import BenchmarkRunner, compare_results
from topocycle.decomposition import hodge_decompose
from topocycle.io import load_complex, load_edge_signal, save_adapter_output
from topocycle.reporting import generate_report
from topocycle.topology import (
    first_betti_number,
    harmonic_basis,
    hodge_laplacians,
    validate_complex,
)
from topocycle.visualization import generate_standard_figures

app = typer.Typer(
    name="topocycle",
    help="Topology-adaptive cyclic coordination analysis and benchmarking.",
    no_args_is_help=True,
)
generate_app = typer.Typer(help="Generate reproducible example datasets.", no_args_is_help=True)
benchmark_app = typer.Typer(
    help="Run and compare controlled descriptor benchmarks.", no_args_is_help=True
)
app.add_typer(generate_app, name="generate")
app.add_typer(benchmark_app, name="benchmark")


def _version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show package version."),
    ] = False,
) -> None:
    """Analyze cyclic edge signals on fixed or changing complexes."""


@app.command("validate")
def validate_command(
    complex_file: Annotated[Path, typer.Argument(exists=True, readable=True)],
    tolerance: Annotated[float, typer.Option(help="Boundary residual tolerance.")] = 1e-12,
) -> None:
    """Validate cells, orientations, and the B1 @ B2 = 0 identity."""
    try:
        report = validate_complex(load_complex(complex_file), tolerance)
        typer.echo(json.dumps(report.to_dict(), indent=2))
    except Exception as error:
        typer.echo(f"Validation failed: {error}", err=True)
        raise typer.Exit(1) from error


@app.command("inspect")
def inspect_command(
    complex_file: Annotated[Path, typer.Argument(exists=True, readable=True)],
) -> None:
    """Inspect complex dimensions, Betti-1, basis, and operator shapes."""
    try:
        complex_ = load_complex(complex_file)
        operators = hodge_laplacians(complex_)
        basis = harmonic_basis(complex_)
        output = {
            "nodes": len(complex_.nodes),
            "edges": len(complex_.edges),
            "faces": len(complex_.faces),
            "betti_1": first_betti_number(complex_),
            "topology_key": complex_.topology_key,
            "operator_shapes": {
                name: list(getattr(operators, name).shape)
                for name in ("b1", "b2", "l0", "l1", "l2")
            },
            "basis": basis.to_dict(),
        }
        typer.echo(json.dumps(output, indent=2))
    except Exception as error:
        typer.echo(f"Inspection failed: {error}", err=True)
        raise typer.Exit(1) from error


@app.command("decompose")
def decompose_command(
    complex_file: Annotated[Path, typer.Argument(exists=True, readable=True)],
    signal_file: Annotated[Path, typer.Argument(exists=True, readable=True)],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    tolerance: Annotated[float, typer.Option(help="Numerical decomposition tolerance.")] = 1e-10,
) -> None:
    """Hodge-decompose one edge signal and optionally save JSON output."""
    try:
        complex_ = load_complex(complex_file)
        signal = load_edge_signal(signal_file, complex_)
        result = hodge_decompose(complex_, signal, tolerance=tolerance)
        value = json.dumps(result.to_dict(), indent=2)
        if output is None:
            typer.echo(value)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(value, encoding="utf-8")
            typer.echo(str(output))
    except Exception as error:
        typer.echo(f"Decomposition failed: {error}", err=True)
        raise typer.Exit(1) from error


@generate_app.command("oscillator")
def generate_oscillator(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output dataset directory.")
    ] = Path("data/oscillator"),
    nodes: Annotated[int, typer.Option(min=3)] = 6,
    steps: Annotated[int, typer.Option(min=1)] = 500,
    state: Annotated[
        str, typer.Option(help="synchronized, traveling_wave, clustered, or random")
    ] = "traveling_wave",
    coupling: Annotated[float, typer.Option()] = 0.5,
    noise: Annotated[
        float, typer.Option(min=0.0, help="Edge measurement noise standard deviation.")
    ] = 0.0,
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """Generate a coupled-oscillator edge-signal dataset."""
    try:
        data = SyntheticOscillatorAdapter(nodes).generate(
            steps=steps, state=state, coupling=coupling, measurement_noise=noise, seed=seed
        )
        typer.echo(str(save_adapter_output(data, output)))
    except Exception as error:
        typer.echo(f"Generation failed: {error}", err=True)
        raise typer.Exit(1) from error


@generate_app.command("quadruped")
def generate_quadruped(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output dataset directory.")
    ] = Path("data/quadruped"),
    gait: Annotated[str, typer.Option(help="trot, pace, bound, walk, or trot_to_pace")] = "trot",
    steps: Annotated[int, typer.Option(min=1)] = 500,
    noise: Annotated[float, typer.Option(min=0.0, help="Phase-noise standard deviation.")] = 0.0,
    measurement_noise: Annotated[float, typer.Option(min=0.0)] = 0.0,
    duty_factor: Annotated[float, typer.Option(min=0.0, max=1.0)] = 0.6,
    mask_contact_edges: Annotated[
        bool, typer.Option(help="Mark stance-adjacent phase edges unavailable.")
    ] = False,
    seed: Annotated[int, typer.Option()] = 0,
) -> None:
    """Generate contact-aware synthetic quadruped gait data."""
    try:
        data = QuadrupedGaitAdapter().generate(
            gait=gait,
            steps=steps,
            phase_noise=noise,
            measurement_noise=measurement_noise,
            duty_factor=duty_factor,
            mask_contact_edges=mask_contact_edges,
            seed=seed,
        )
        typer.echo(str(save_adapter_output(data, output)))
    except Exception as error:
        typer.echo(f"Generation failed: {error}", err=True)
        raise typer.Exit(1) from error


@benchmark_app.command("run")
def benchmark_run(
    config_file: Annotated[Path, typer.Argument(exists=True, readable=True)],
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    workers: Annotated[int, typer.Option(min=1)] = 1,
) -> None:
    """Run a YAML benchmark and write its complete experiment directory."""
    try:
        destination = BenchmarkRunner(workers=workers).run(config_file, output_directory=output)
        typer.echo(str(destination))
    except Exception as error:
        typer.echo(f"Benchmark failed: {error}", err=True)
        raise typer.Exit(1) from error


@benchmark_app.command("compare")
def benchmark_compare(
    results: Annotated[list[Path], typer.Argument(help="Two or more result directories.")],
    output: Annotated[Path, typer.Option("--output", "-o")] = Path("reports/comparison"),
) -> None:
    """Combine completed experiments into one comparison report."""
    try:
        if len(results) < 2:
            raise ValueError("benchmark compare requires at least two result directories")
        typer.echo(str(compare_results(results, output)))
    except Exception as error:
        typer.echo(f"Comparison failed: {error}", err=True)
        raise typer.Exit(1) from error


@app.command("visualize")
def visualize_command(
    result_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
) -> None:
    """Regenerate all applicable static PNG/PDF benchmark figures."""
    try:
        raw = pd.read_parquet(result_directory / "raw_results.parquet")
        summary = pd.read_csv(result_directory / "summary.csv")
        generated = generate_standard_figures(raw, summary, result_directory / "figures")
        typer.echo(f"Generated {len(generated)} figure set(s) in {result_directory / 'figures'}")
    except Exception as error:
        typer.echo(f"Visualization failed: {error}", err=True)
        raise typer.Exit(1) from error


@app.command("report")
def report_command(
    result_directory: Annotated[Path, typer.Argument(exists=True, file_okay=False)],
) -> None:
    """Regenerate Markdown, self-contained HTML, and LaTeX reporting artifacts."""
    try:
        markdown, html_path = generate_report(result_directory)
        typer.echo(f"{markdown}\n{html_path}")
    except Exception as error:
        typer.echo(f"Report generation failed: {error}", err=True)
        raise typer.Exit(1) from error


if __name__ == "__main__":
    app()
