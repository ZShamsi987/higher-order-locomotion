# Higher-Order Locomotion

Policies that see a quadruped as more than a graph of joints. Each leg and the
hip girdle become objects of their own in a cell complex, and the question is
whether that structure helps a robot keep walking when its motors start to fail.

**Zafir Shamsi** · Summer 2026 · CAB Lab, Princeton University (Laboratory Learning Program)

[![tests](https://github.com/ZShamsi987/higher-order-locomotion/actions/workflows/tests.yml/badge.svg)](https://github.com/ZShamsi987/higher-order-locomotion/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

<p align="center">
  <img src="docs/media/obstacle_course.gif" width="100%" alt="Go2 policy navigating a four-waypoint obstacle course, shown from a fixed camera, a chase camera, and a top-down trace">
</p>
<p align="center"><sub>A cell-complex policy on a Unitree Go2 working through the four-waypoint course in MJX. It threads the gap between the low bars, goes around the tall block, and leaves through the aperture. Panels: fixed camera, chase camera, top-down trace.</sub></p>

**In this repository**

- [Workshop paper](#workshop-paper): accepted at the BLPC Workshop at IROS 2026
- [Extension](#extension-go2-mjx-and-an-obstacle-course): Go2, GPU training in MJX, a five-tier obstacle course
- [TopoCycleBench](#topocyclebench): a toolkit for gait cycles on changing topologies
- [Getting started](#getting-started)

## The idea

Morphology-aware policies usually describe a robot as a graph: joints are nodes
and links are edges. That says which joints are connected, but a leg is more than
three connected joints. Where the foot lands depends on all three at once, so if
one motor weakens the other two have to make up for it. The four hips sit in a
fixed rectangle on the trunk. A graph contains the edges around these structures
but has nothing that stands for the structure itself.

A cell complex adds that missing piece. It keeps the nodes and edges and promotes
chosen closed loops of edges to faces. For a 12-joint quadruped this gives 12
nodes, 16 edges and 5 faces: one triangle per leg (closed by a virtual hip-to-knee
edge) and one face for the hip ring. Features live on all three ranks and move
between them through the boundary matrices $B_1$ and $B_2$:

$$
L_k = B_k^\top B_k + B_{k+1} B_{k+1}^\top, \qquad
S_k = L_k H_k, \qquad
C_k = B_k^\top H_{k-1} + B_{k+1} H_{k+1}
$$

$$
H_k \leftarrow H_k + \mathrm{RMSNorm}\big(g_k(\alpha_k S_k + (1-\alpha_k)\, C_k)\big)
$$

$S_k$ lets cells of the same rank talk through shared boundaries and cofaces,
$C_k$ passes information up and down between joints, couplings and limbs, and a
learned $\alpha_k$ decides how much of each to use. After a few layers, each
joint's node feature is decoded into its own action.

<p align="center">
  <img src="docs/media/cell_complex.png" width="48%" alt="The Go1 cell complex: twelve joints, sixteen edges, five faces">
</p>
<p align="center">
  <img src="docs/media/hodge_actor.png" width="100%" alt="Node-edge-face Hodge actor architecture">
</p>

## Workshop paper

**Higher-Order Morphology Priors for Quadruped Reinforcement Learning Under Actuator Degradation**<br>
Derek You\*, Zafir Shamsi\*, Keqin Wang\*, Christine Allen-Blanchette<br>
BLPC Workshop, IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS) 2026<br>
<sub>\*Equal contribution</sub>

We trained five actors with matched parameter counts on Unitree Go1 velocity
tracking in MuJoCo Playground: a centralized MLP (MLP-C), a per-joint MLP with no
communication (MLP-D), a graph convolutional network (GCN), a node-edge Hodge
actor (Hodge-L), and the full node-edge-face actor (Hodge-F). Every actor shared
the same critic, reward, randomization and budget (400M steps, 3 seeds).

Actuator degradation scales a motor's torque limit, $\tau^{\max}_i = \rho_i\, \tau^{\max,\mathrm{nom}}_i$
with $\rho_i \in [0, 1]$. In the degraded regime two motors fail at once. The 66
possible pairs are split into 44 for training and 22 held out for testing, so the
evaluation asks about fault combinations the policy has never seen.

| Actor | Degraded → degraded<br>return | survival | velocity RMSE | Degraded → healthy<br>return |
|:--|:-:|:-:|:-:|:-:|
| MLP-C | 19.98 ± 0.50 | 0.88 | 0.324 | 24.85 ± 0.21 |
| MLP-D | 18.15 ± 1.09 | 0.83 | 0.320 | 24.74 ± 0.32 |
| GCN | 15.35 ± 0.21 | 0.73 | 0.339 | 23.83 ± 0.18 |
| Hodge-L | 18.61 ± 1.79 | 0.83 | 0.325 | 24.87 ± 0.31 |
| **Hodge-F** | **22.40 ± 0.63** | **0.94** | **0.252** | **27.17 ± 1.73** |

Trained with faults and tested on the held-out pairs, Hodge-F had the highest
return, the highest survival rate and the lowest velocity error. The two ablations
explain where that comes from: MLP-D shows the per-joint layout alone is not
enough, and GCN shows a plain graph is not enough. Trained with faults and tested
on a healthy robot, Hodge-F again had the highest return, ahead of the centralized
MLP. With healthy training the centralized MLP remains a strong baseline, and the
faces pay off exactly where the policy has to learn compensation.

<p align="center">
  <img src="docs/media/poster.jpg" width="80%" alt="Workshop poster">
</p>

`holo/degradation/` is a standalone PyTorch implementation of the pieces described
in the paper: the Go1 cell complex with its oriented incidence matrices (checked
for $B_1 B_2 = 0$ when it is built), the joint feature layout, multi-rank Hodge
propagation, the five capacity-matched actors, the fault sampler with its disjoint
train and held-out split, and the PPO trainer with a held-out evaluator.
`scripts/run_degradation_study.py` builds the study plan (capacity matching, the
fault split, the run list) and smoke-tests every cell end to end.

## Extension: Go2, MJX, and an obstacle course

Most of the code here goes beyond the workshop paper. It moves to the Unitree Go2,
trains thousands of environments in parallel with MJX and Brax, and asks a harder
question: does the structure still help once the robot has to navigate, turn, and
deal with obstacles?

<p align="center">
  <img src="docs/media/degraded_knee.gif" width="46%" alt="Go2 walking with its front-left knee motor at 30 percent torque">
</p>
<p align="center"><sub>A Go2 cell-complex policy with the front-left knee capped at 30% of its rated torque (red). It was trained only on a healthy robot and still keeps a steady walk, covering 3.8 m in 12 s without falling.</sub></p>

**What is built**

- A GPU velocity-tracking environment for the Go1, Go2 and ANYmal-C with a shared
  canonical joint order and sign convention, so a policy trained on one body can be
  evaluated on another (`holo/sim/mjx_velocity_env.py`).
- Policy encoders with matched parameter counts: a per-joint MLP, a GNN, attention,
  the Hodge cell-complex encoder, and versions constrained to the robot's
  left/right and front/back symmetries (`holo/encoders/`).
- Fault and stress injection: torque-limit scaling, limp joints, disabled legs,
  action latency, sensor noise, contact-estimator dropout, payloads, and procedural
  terrain (sand, rocks, hills, steps).
- A five-tier challenge suite (`holo/course/`) that runs on frozen checkpoints:

| Tier | Task | Swept variable |
|:--|:--|:--|
| C1 | straight waypoint | distance, 1 to 6 m |
| C2 | diagonal waypoint | turn angle, ±15° to ±90° |
| C3 | bypass or climb | bar height and gap width |
| C4 | gauntlet | clutter density and aperture |
| C5 | cross-terrain | training terrain × test terrain |

Two choices shape how the suite is scored. First, success is gait-gated: reaching
the goal only counts if the robot gets there with a legal gait (limits on flight
time, foot slip, body tilt and actuator saturation), because a policy that bounds
or skids to the waypoint would not survive on hardware. Second, every layout is
checked for geometric solvability before it is scored, so a course that no body
of the Go2's size could pass is reported as a broken instrument instead of a
failed policy.

**Results**

Across a full evaluation (22,300 rollouts: 4 encoders × 10 training seeds ×
4 tiers) all four encoders reached their goals at similar rates, but they got
there in very different ways. The Hodge encoder walked with an almost continuous
trot: its median flight fraction was 0.003, about 28 times lower than the
per-joint MLP, which tends to bound its way to the goal. Scored on gait-gated
success, the Hodge encoder ranked first on every tier, and its pooled advantage
over the MLP held in 7 of 10 training seeds with none lost (sign test,
p = 0.008). Against the GNN the advantage points the same way, and a few more
seeds would settle it.

**Where to take it next**

The policies route around barriers rather than stepping over them, since the
training reward never asked for foot clearance. A swing-foot clearance term is
already in the reward (`foot_clearance_weight` in `holo/tasks/velocity.py`, off by
default), so switching it on and training with obstacles present is the natural
next experiment. The gait gate reads contact through the onboard estimator, which
detects lift-off slightly late; re-scoring with geometric contact is a small,
self-contained follow-up.

**Why it matters**

Fault tolerance in legged robots usually means detecting the fault and switching
to a different controller. If the right description of the body makes
compensation easier to learn, robustness becomes a property of the policy itself
rather than an extra module, which matters most for robots that work far from a
repair bench: inspection, search and rescue, planetary exploration. The obstacle
course adds a methodological point. Reaching the goal and walking well are
different measurements, and reporting only the first can reverse which
architecture looks best.

**Picking this up**

Everything above is in place and tested: the MJX environment, the matched
encoders, fault and terrain injection, the five-tier course with its solvability
checks, and gait-gated scoring. Whoever continues this work starts from a solid,
validated base and can go straight to new experiments, with the results here as
the baseline to beat.

## TopoCycleBench

<p align="center">
  <img src="docs/media/topocycle_gait.gif" width="90%" alt="A trot-to-pace gait with a lost leg, analysed as a changing cell complex">
</p>

[`topocyclebench/`](topocyclebench/) is a separate Python toolkit I wrote alongside
the locomotion work. It measures cyclic coordination (gaits, coupled oscillators)
on cell complexes whose topology changes over time: faces fill in when feet are in
stance, nodes disappear when a leg is lost, and the harmonic part of the signal has
to be tracked across those changes. It includes a stable Hodge decomposition,
harmonic and least-squares descriptors with explicit missing-data policies,
oscillator and quadruped adapters, a deterministic benchmark runner, a CLI, and
self-contained HTML reports. The animation above comes from
[`examples/gait_topology_animation.py`](topocyclebench/examples/gait_topology_animation.py):
a trot blends into a pace, the rear-right foot is removed, and every frame is
decomposed while the first Betti number follows the contact pattern.

## Getting started

```bash
git clone https://github.com/ZShamsi987/higher-order-locomotion.git
cd higher-order-locomotion
python -m venv .venv && source .venv/bin/activate
pip install -e ".[sim,dev]"
bash scripts/fetch_robot_models.sh      # Unitree and ANYmal models from MuJoCo Menagerie
pytest                                  # CPU only; the MJX tests take a while to compile
```

Build the paper's cell complex and the five matched actors:

```python
from holo.degradation import build_go1_cell_complex, build_matched_actor_suite, summarize_complex

print(summarize_complex(build_go1_cell_complex()))
for name, (actor, parameters) in build_matched_actor_suite(260_000).items():
    print(f"{name:8s} {parameters:,} parameters")
```

Plan the degradation study without a GPU. With MuJoCo Playground installed
(`pip install playground`), dropping `--plan-only` runs one rollout and PPO update
through every cell as a smoke test:

```bash
python scripts/run_degradation_study.py --plan-only
```

Train a Go2 velocity-tracking policy with the Hodge encoder (sized for a single
CUDA GPU; `--baseline monolithic_mlp` trains the centralized MLP instead):

```bash
python scripts/train.py --robot go2 --baseline hodge_shared --seed 0 \
    --num-timesteps 50000000 --num-envs 2048 --batch-size 2048 \
    --policy-hidden-size 80 --include-angular-velocity --include-contacts \
    --output-dir runs/go2_hodge
```

TopoCycleBench installs on its own:

```bash
cd topocyclebench
pip install -e ".[dev]"
pytest
python examples/gait_topology_animation.py --output gait_topology.gif
```

## Repository layout

```
holo/
  morphology/     cell complexes, incidence and Hodge operators, homology, symmetry groups
  encoders/       per-joint MLP, GNN, attention, Hodge and equivariant Hodge encoders
  policies/       gait commands, CPG baseline, joint-type parameter sharing
  sim/            MJX environment, robot mappings, terrain, randomization, obstacle geometry
  tasks/          velocity tracking and reward profiles, standing, one-leg and single-joint tasks
  course/         obstacle-course layouts, metrics, solvability, statistics, rendering
  rl/             PPO and MAPPO utilities
  eval/           gait readouts, phase readouts, robustness statistics
  deployment/     contact estimator, action filter, observation contract, sensor feedback
  degradation/    the workshop paper: Go1 complex, Hodge actors, fault model, protocol
scripts/          training, the degradation study, robot-model fetch
tests/            44 test modules, CPU only
topocyclebench/   standalone gait-topology toolkit with its own tests and docs
docs/media/       figures and animations used in this README
```

## Citation

```bibtex
@inproceedings{you2026higher,
  title     = {Higher-Order Morphology Priors for Quadruped Reinforcement Learning
               Under Actuator Degradation},
  author    = {You, Derek and Shamsi, Zafir and Wang, Keqin and Allen-Blanchette, Christine},
  booktitle = {BLPC Workshop, IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2026}
}
```

## Acknowledgments

This work was done through the Princeton Laboratory Learning Program in the CAB
Lab at Princeton University. Thank you to Professor Christine Allen-Blanchette for
hosting me and for her guidance, to Keqin Wang for mentoring me through the
project day to day, and to Derek You, my co-first author on the workshop paper.
Robot models come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

## License

MIT for this repository. TopoCycleBench is released under the BSD 3-Clause License.
