"""Benchmark scenarios, metrics, aggregation, and experiment runner."""

from topocycle.benchmark.aggregation import aggregate_results
from topocycle.benchmark.runner import BenchmarkRunner, compare_results, load_benchmark_config
from topocycle.benchmark.scenarios import SCENARIOS, build_scenario

__all__ = [
    "BenchmarkRunner",
    "SCENARIOS",
    "aggregate_results",
    "build_scenario",
    "compare_results",
    "load_benchmark_config",
]
