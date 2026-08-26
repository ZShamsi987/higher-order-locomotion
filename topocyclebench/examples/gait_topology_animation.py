"""Animate a quadruped gait as a dynamic cell complex.

The four feet are the nodes of an oriented K4. Each edge carries the relative
phase between its two feet. Whenever three feet are in stance at once, the
triangle they span is filled as a 2-cell, so the first Betti number changes with
the contact pattern. Halfway through, the gait blends from trot to pace, and in
the last third the rear-right foot is removed to mimic a lost leg.

Each frame is decomposed into gradient, curl, and harmonic parts with
``hodge_decompose``; the right-hand panels track beta_1 and the harmonic energy
fraction over time.

    python examples/gait_topology_animation.py --output gait_topology.gif
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

from topocycle.adapters import QuadrupedGaitAdapter  # noqa: E402
from topocycle.decomposition import hodge_decompose  # noqa: E402

FEET = ("front-left", "front-right", "rear-left", "rear-right")
POSITION = {
    "front-left": (-1.0, 1.0),
    "front-right": (1.0, 1.0),
    "rear-left": (-1.0, -1.0),
    "rear-right": (1.0, -1.0),
}
SHORT = {"front-left": "FL", "front-right": "FR", "rear-left": "RL", "rear-right": "RR"}
INK = "#1d2330"
FACE = "#e9862b"


def build_sequence(steps: int, seed: int):
    adapter = QuadrupedGaitAdapter()
    phases, labels = adapter.synthesize_phases("trot_to_pace", steps=steps, cycles=9.0, seed=seed)
    contacts = adapter.contacts_from_phases(phases, duty_factor=0.62)
    lost = range(2 * steps // 3, steps)
    output = adapter.from_arrays(
        phases,
        contacts,
        labels=labels,
        fill_contact_faces=True,
        disabled_feet={t: ["rear-right"] for t in lost},
        seed=seed,
    )
    return output, contacts, set(lost)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("gait_topology.gif"))
    parser.add_argument("--steps", type=int, default=270)
    parser.add_argument("--fps", type=int, default=18)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    output, contacts, lost = build_sequence(args.steps, args.seed)
    snapshots = output.sequence.snapshots
    results = [hodge_decompose(s.complex, sig) for s, sig in zip(snapshots, output.signals)]
    betti = np.array([s.beta_1 for s in snapshots])
    harmonic = np.array([r.energy["harmonic_fraction"] for r in results])
    gradient = np.array([r.energy["gradient_fraction"] for r in results])
    time = np.arange(len(snapshots))
    worst = max(r.reconstruction_error for r in results)
    print(f"{len(snapshots)} snapshots, max reconstruction error {worst:.2e}")

    cmap = plt.get_cmap("twilight_shifted")
    frames_dir = Path(tempfile.mkdtemp(prefix="gait_frames_"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    for frame, t in enumerate(range(0, len(snapshots), 2)):
        snapshot, signal = snapshots[t], output.signals[t]
        fig = plt.figure(figsize=(9.0, 4.2), dpi=110)
        grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.25], hspace=0.55, wspace=0.18,
                                left=0.03, right=0.97, top=0.88, bottom=0.12)
        ax = fig.add_subplot(grid[:, 0])
        ax.set_xlim(-1.75, 1.75)
        ax.set_ylim(-1.75, 1.75)
        ax.set_aspect("equal")
        ax.axis("off")

        for face in snapshot.complex.faces:
            corners = [POSITION[str(node)] for node in face.nodes]
            ax.add_patch(Polygon(corners, closed=True, facecolor=FACE, alpha=0.18,
                                 edgecolor="none", zorder=1))
        values = signal.to_array(snapshot.complex)
        for edge, value in zip(snapshot.complex.edges, values):
            (x0, y0), (x1, y1) = POSITION[str(edge.source)], POSITION[str(edge.target)]
            colour = cmap((value + np.pi) / (2 * np.pi))
            ax.plot([x0, x1], [y0, y1], color=colour, lw=5.5, solid_capstyle="round", zorder=2)
        for foot in FEET:
            x, y = POSITION[foot]
            if foot == "rear-right" and t in lost:
                ax.plot(x, y, marker="x", ms=16, mew=3, color="#b23a3a", zorder=4)
                ax.text(x, y - 0.36, "lost", ha="center", color="#b23a3a", fontsize=9)
                continue
            stance = bool(contacts[t, FEET.index(foot)])
            ax.plot(x, y, "o", ms=19, mfc=INK if stance else "white", mec=INK, mew=2.2, zorder=3)
            ax.text(x, y + (0.34 if y > 0 else -0.42), SHORT[foot], ha="center",
                    color=INK, fontsize=10, fontweight="bold")
        label = str(output.labels[t]) if output.labels is not None else ""
        faces = len(snapshot.complex.faces)
        ax.set_title(f"{label}   |   {faces} filled face{'s' if faces != 1 else ''}   |   "
                     f"β₁ = {betti[t]}", fontsize=10.5, color=INK)
        ax.text(0.0, -1.68, "edge colour: relative phase    shaded: three feet in stance",
                ha="center", fontsize=8, color="#5a6070")

        top = fig.add_subplot(grid[0, 1])
        top.step(time, betti, where="post", color=INK, lw=1.6)
        top.axvline(t, color=FACE, lw=2)
        top.set_ylabel("β₁")
        top.set_ylim(-0.3, 3.4)
        top.set_yticks([0, 1, 2, 3])
        top.set_xlim(0, len(time) - 1)
        top.set_xticklabels([])
        top.axvspan(min(lost), len(time) - 1, color="#b23a3a", alpha=0.07)
        top.set_title("first Betti number of the contact complex", fontsize=10, color=INK)

        bottom = fig.add_subplot(grid[1, 1])
        bottom.fill_between(time, 0, gradient, color="#7f9cc4", alpha=0.85, lw=0, label="gradient")
        bottom.fill_between(time, gradient, gradient + harmonic, color=FACE, alpha=0.85, lw=0,
                            label="harmonic")
        bottom.fill_between(time, gradient + harmonic, 1.0, color="#cfd4dc", lw=0, label="curl")
        bottom.axvline(t, color=INK, lw=2)
        bottom.set_xlim(0, len(time) - 1)
        bottom.set_ylim(0, 1)
        bottom.set_xlabel("time step")
        bottom.set_ylabel("energy")
        bottom.legend(loc="upper right", ncol=3, fontsize=8, framealpha=0.92, edgecolor="none")
        bottom.set_title("Hodge decomposition of the relative-phase signal", fontsize=10,
                         color=INK)
        fig.suptitle("Trot → pace with a lost leg, read as a changing cell complex",
                     fontsize=12, fontweight="bold", color=INK)
        fig.savefig(frames_dir / f"f_{frame:04d}.png")
        plt.close(fig)

    if shutil.which("ffmpeg") is None:
        raise SystemExit(f"frames written to {frames_dir}; install ffmpeg to assemble the GIF")
    palette = ("split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
               "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
                    "-i", str(frames_dir / "f_%04d.png"), "-vf", palette, "-loop", "0",
                    str(args.output)], check=True)
    shutil.rmtree(frames_dir)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
