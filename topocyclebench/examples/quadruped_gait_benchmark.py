"""Generate all canonical gaits and run a contact-transition comparison."""

from pathlib import Path

from topocycle.adapters import QuadrupedGaitAdapter
from topocycle.benchmark import BenchmarkRunner
from topocycle.io import save_adapter_output

adapter = QuadrupedGaitAdapter(robot_metadata={"model": "example-quadruped"})
for gait in ("trot", "pace", "walk", "bound"):
    output = adapter.generate(gait=gait, steps=100, fill_contact_faces=False, seed=5)
    destination = save_adapter_output(output, Path("data/example_gaits") / gait)
    print(gait, destination)

result = BenchmarkRunner().run(
    {
        "experiment_id": "example-quadruped-transition",
        "scenario": "abrupt_topology_transitions",
        "adapter": "quadruped",
        "seed": 7,
        "trials": 1,
        "parameters": {"gait": "trot_to_pace", "steps": 120, "fill_contact_faces": True},
    }
)
print(result)
