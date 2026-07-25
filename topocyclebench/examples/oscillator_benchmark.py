"""Run a small oscillator missing-edge benchmark."""

from topocycle.benchmark import BenchmarkRunner

result = BenchmarkRunner().run(
    {
        "experiment_id": "example-oscillator",
        "scenario": "missing_edges",
        "adapter": "oscillator",
        "seed": 42,
        "trials": 2,
        "parameters": {"nodes": 6, "cycles": 2, "steps": 100},
        "sweep": {"missing_fraction": [0.0, 0.2]},
    }
)
print(result)
