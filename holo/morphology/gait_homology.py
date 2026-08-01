# Exact, morphology-independent gait coordinates on the open foot complex, and a
# record of which part of them the harmonic subspace can carry.
#
# Two facts, both computed exactly in `readout_validity_report()`:
#
#   1. The open foot K4 has beta_1 = 3. The third independent cycle is the
#      fore-aft (bound) loop, so the harmonic flow space has three cycle
#      generators associated with trot, pace, and bound. This does not imply that
#      physical gait signals are valid antisymmetric flows.
#
#   2. A physical rollout does not produce an edge flow. It produces the
#      phase-coherence signal s_ij = cos(phi_j - phi_i), because trot, pace and
#      bound differ in which legs are in phase, which is a symmetric relation.
#      Projecting that signal onto the harmonic (antisymmetric, divergence-free)
#      subspace is rank-deficient on the gait set: the pace generator flow is
#      orthogonal to every pure gait, pace reads out as negative trot, and bound
#      is indistinguishable from pronk. Synthetic signals built as linear
#      combinations of the generator flows cannot expose this.
#
# Gait is therefore read on the three-dimensional gait subspace spanned by the
# pure-gait coherence patterns, which represents all four gait families exactly.
# The contact-adaptive complex decides which gait coordinates remain identifiable
# when stance feet have no swing phase and their coherence edges are unobservable.
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from holo.morphology.cell_complex import (
    FOOT_NAMES,
    FULL_FOOT_EDGES,
    PACE_CYCLE,
    TROT_CYCLE,
    CellComplex,
    make_homology_aware_foot_complex,
)
from holo.morphology.homology import (
    betti_numbers,
    edge_flow_from_cycle,
    harmonic_projector,
    matrix_rank,
)


# The three Hamiltonian cycles of K4, one per perfect matching of the feet. The
# omitted matching names the gait: the trot loop omits the fore-aft pairs, the
# pace loop omits the diagonal pairs, the bound loop omits the lateral pairs.
BOUND_CYCLE = ("FL", "FR", "RL", "RR")
GAIT_CYCLES: dict[str, tuple[str, ...]] = {
    "trot": TROT_CYCLE,
    "pace": PACE_CYCLE,
    "bound": BOUND_CYCLE,
}
GAIT_NAMES: tuple[str, ...] = tuple(GAIT_CYCLES)

# Each gait assigns every leg to one of the two half-cycles. `pronk` is the
# degenerate all-in-phase pattern; it is not a homology generator but it must be
# representable, otherwise a standing or hopping robot is silently read as bound.
LEG_PAIRING_SIGNS: dict[str, dict[str, int]] = {
    "trot": {"FL": 1, "FR": -1, "RL": -1, "RR": 1},
    "pace": {"FL": 1, "FR": -1, "RL": 1, "RR": -1},
    "bound": {"FL": 1, "FR": 1, "RL": -1, "RR": -1},
    "pronk": {"FL": 1, "FR": 1, "RL": 1, "RR": 1},
}
PURE_GAIT_NAMES: tuple[str, ...] = tuple(LEG_PAIRING_SIGNS)

# Radian phase offset of each leg for a pure gait, used by the command interface
# and by the CPG comparison. This is a combinatorial table: no link length, mass,
# or joint limit appears, so the command is the same across quadruped morphologies.
LEG_PHASE_PATTERNS: dict[str, dict[str, float]] = {
    name: {leg: 0.0 if sign > 0 else float(np.pi) for leg, sign in signs.items()}
    for name, signs in LEG_PAIRING_SIGNS.items()
}

# The three foot-pair families. Each gait synchronizes exactly one of them.
PAIR_FAMILIES: dict[str, tuple[tuple[str, str], ...]] = {
    "trot": (("FL", "RR"), ("FR", "RL")),
    "pace": (("FL", "RL"), ("FR", "RR")),
    "bound": (("FL", "FR"), ("RL", "RR")),
}


@dataclass(frozen=True)
class GaitBasis:
    """The two gait coordinate systems.

    ``harmonic_flows`` are the homology generators: an orthogonal basis of
    ker(L1) on the open foot K4. ``coherence_patterns`` are the pure-gait
    phase-coherence signals a real rollout produces. They span different
    subspaces of the edge space; :func:`readout_validity_report` quantifies the
    difference.
    """

    names: tuple[str, ...]
    harmonic_flows: np.ndarray
    coherence_patterns: np.ndarray
    edges: tuple[tuple[str, str], ...]


def gait_generator_flows() -> dict[str, np.ndarray]:
    """Return the three harmonic homology generators of the open foot complex."""
    return {
        name: edge_flow_from_cycle(FULL_FOOT_EDGES, cycle)
        for name, cycle in GAIT_CYCLES.items()
    }


def coherence_pattern(gait: str) -> np.ndarray:
    """Return the phase-coherence edge signal of one pure gait.

    For legs held at phase 0 or pi, ``cos(phi_j - phi_i)`` equals the product of
    the two legs' half-cycle signs, so the pattern is exact and integer-valued.
    """
    try:
        signs = LEG_PAIRING_SIGNS[gait]
    except KeyError as exc:
        raise ValueError(
            f"unknown gait {gait!r}; available: {PURE_GAIT_NAMES}"
        ) from exc
    return np.asarray(
        [float(signs[source] * signs[target]) for source, target in FULL_FOOT_EDGES],
        dtype=float,
    )


def gait_coherence_patterns() -> dict[str, np.ndarray]:
    """Return the coherence pattern of every pure gait, including pronk."""
    return {name: coherence_pattern(name) for name in PURE_GAIT_NAMES}


def gait_basis() -> GaitBasis:
    """Return both bases side by side, in the canonical trot/pace/bound order."""
    flows = gait_generator_flows()
    return GaitBasis(
        names=GAIT_NAMES,
        harmonic_flows=np.column_stack([flows[name] for name in GAIT_NAMES]),
        coherence_patterns=np.column_stack(
            [coherence_pattern(name) for name in GAIT_NAMES]
        ),
        edges=FULL_FOOT_EDGES,
    )


def gait_design_matrix() -> np.ndarray:
    """Return the 6x3 design matrix that gait coordinates are read against."""
    return gait_basis().coherence_patterns


def gait_plane(coordinates: np.ndarray) -> np.ndarray:
    """Project out the duty-factor axis, leaving only the leg pairing.

    A gait is which legs pair up, not how long they spend on the ground, and a
    raw coordinate confuses the two. A trot with a 0.65 duty factor spends part of
    every cycle with all four feet planted; during that part every foot pair
    agrees, which drags the coordinate toward pronk. Algebraically a trot at duty
    ``d`` reads as ``a * pronk + b * trot`` with ``a`` fixed entirely by ``d``.

    Pronk sits at ``(-1, -1, -1)``, so that contamination lies exactly along
    ``(1, 1, 1)``. Removing the mean deletes it, puts pronk at the origin ("no
    gait"), and leaves trot, pace, and bound as three symmetric directions 120
    degrees apart, independent of duty factor. The projected magnitude still
    changes with duty, so Euclidean matching to a 50% duty target mildly prefers
    that duration. Readers classify by direction and are not affected.
    """
    values = np.asarray(coordinates, dtype=float)
    return values - float(np.mean(values))


def gait_plane_directions() -> dict[str, np.ndarray]:
    """Unit directions of the three real gaits on the gait plane."""
    solver = np.linalg.pinv(gait_design_matrix())
    directions = {}
    for gait in GAIT_NAMES:
        projected = gait_plane(solver @ coherence_pattern(gait))
        directions[gait] = projected / np.linalg.norm(projected)
    return directions


def _validated_feet(feet) -> frozenset[str]:
    if feet is None:
        return frozenset()
    if isinstance(feet, dict):
        selected = {foot for foot, active in feet.items() if active}
    else:
        selected = set(feet)
    unknown = selected.difference(FOOT_NAMES)
    if unknown:
        raise ValueError(f"unknown feet: {sorted(unknown)!r}")
    return frozenset(selected)


def observed_edge_mask(silent_feet) -> np.ndarray:
    """Return which foot-pair coherence edges are readable this window.

    ``silent_feet`` are feet whose gait phase is undefined over the window: a
    foot that never lifts (planted, stuck, or disabled) or never lands has no
    cycle from which to estimate a phase, so every edge touching it is dropped.
    Adaptive and baseline readers receive the same silent-feet information; the
    adaptive reader may drop edges, but it never sees a value a baseline lacks.
    """
    silent = _validated_feet(silent_feet)
    return np.asarray(
        [
            source not in silent and target not in silent
            for source, target in FULL_FOOT_EDGES
        ],
        dtype=bool,
    )


def contact_complex(stance_feet) -> CellComplex:
    """Return the contact-adaptive complex for a given stance set.

    Stance feet bound a support polygon, which is filled as a 2-cell and removes
    its cycle from homology. This is the mechanism by which the complex, its
    Betti number, and the harmonic basis follow the robot's own contact mode.
    """
    return make_homology_aware_foot_complex(stance_feet)


@dataclass(frozen=True)
class Identifiability:
    """Which gait coordinates survive the current contact and observation mode."""

    observed_edges: int
    rank: int
    identifiable: bool
    beta1: int
    condition_number: float | None


def identifiability(silent_feet=None, stance_feet=None) -> Identifiability:
    """Report the rank of the gait design matrix restricted to readable edges.

    Losing one leg's phase still leaves three readable edges, and the gait design
    matrix restricted to them is still rank 3, so all three gait coordinates
    remain identifiable. A fixed three-edge cycle readout that uses the lost leg
    breaks.
    """
    mask = observed_edge_mask(silent_feet)
    design = gait_design_matrix()[mask]
    rank = matrix_rank(design)
    condition: float | None = None
    if design.size and rank == design.shape[1]:
        singular = np.linalg.svd(design, compute_uv=False)
        condition = float(singular.max() / singular.min())
    return Identifiability(
        observed_edges=int(np.sum(mask)),
        rank=rank,
        identifiable=bool(rank == len(GAIT_NAMES)),
        beta1=betti_numbers(contact_complex(stance_feet)).beta1,
        condition_number=condition,
    )


def readout_validity_report() -> dict[str, object]:
    """Compute exactly, without any RNG, what each readout can represent.

    Every number here is an algebraic identity on a 6x3 integer matrix, so it is
    reproducible to machine precision.
    """
    basis = gait_basis()
    complex_ = contact_complex(None)
    betti = betti_numbers(complex_)
    projector = harmonic_projector(complex_)
    flows = basis.harmonic_flows
    coherence = basis.coherence_patterns
    patterns = gait_coherence_patterns()

    harmonic_coordinates: dict[str, list[float]] = {}
    gait_coordinates: dict[str, list[float]] = {}
    gait_residuals: dict[str, float] = {}
    for gait, signal in patterns.items():
        harmonic, *_ = np.linalg.lstsq(flows, projector @ signal, rcond=None)
        exact, *_ = np.linalg.lstsq(coherence, signal, rcond=None)
        harmonic_coordinates[gait] = [round(float(value), 12) for value in harmonic]
        gait_coordinates[gait] = [round(float(value), 12) for value in exact]
        gait_residuals[gait] = float(np.linalg.norm(signal - coherence @ exact))

    pure_signals = np.column_stack([patterns[name] for name in PURE_GAIT_NAMES])
    harmonic_rank = matrix_rank(projector @ pure_signals)
    coherence_rank = matrix_rank(pure_signals)
    pace_flow_is_blind = bool(
        np.allclose(flows[:, GAIT_NAMES.index("pace")] @ pure_signals, 0.0, atol=1e-12)
    )
    bound_collides_with_pronk = bool(
        np.allclose(
            harmonic_coordinates["bound"], harmonic_coordinates["pronk"], atol=1e-12
        )
    )

    return {
        "complex": {
            "nodes": list(complex_.nodes),
            "edges": [list(edge) for edge in complex_.edges],
            "betti": {"beta0": betti.beta0, "beta1": betti.beta1, "beta2": betti.beta2},
            "harmonic_generator_names": list(GAIT_NAMES),
            "harmonic_generators_are_harmonic": bool(
                np.allclose(projector @ flows, flows, atol=1e-12)
            ),
            "harmonic_generator_gram": (flows.T @ flows).astype(int).tolist(),
            "harmonic_generators_orthogonal": bool(
                np.allclose(flows.T @ flows, 4.0 * np.eye(3), atol=1e-12)
            ),
        },
        "harmonic_only_readout": {
            "description": (
                "the literal-span reader: project the phase-coherence signal onto "
                "ker(L1) and read the generator amplitudes"
            ),
            "coordinates_per_pure_gait": harmonic_coordinates,
            "rank_over_the_four_pure_gaits": harmonic_rank,
            "pace_generator_orthogonal_to_every_pure_gait": pace_flow_is_blind,
            "bound_collides_with_pronk": bound_collides_with_pronk,
            "separates_all_four_pure_gaits": bool(
                harmonic_rank == 3 and not bound_collides_with_pronk
            ),
        },
        "gait_subspace_readout": {
            "description": (
                "the harmonic reader: project the phase-coherence signal onto the "
                "span of the pure-gait coherence patterns (gradient and harmonic "
                "content together)"
            ),
            "coordinates_per_pure_gait": gait_coordinates,
            "max_reconstruction_residual": float(max(gait_residuals.values())),
            "rank_over_the_four_pure_gaits": coherence_rank,
            "gram": (coherence.T @ coherence).astype(int).tolist(),
            "pronk_is_minus_the_sum_of_the_three_generators": bool(
                np.allclose(patterns["pronk"], -coherence.sum(axis=1), atol=1e-12)
            ),
            "separates_all_four_pure_gaits": bool(
                coherence_rank == 3
                and max(gait_residuals.values()) < 1e-9
                and len({tuple(np.round(v, 6)) for v in gait_coordinates.values()}) == 4
            ),
        },
        "contact_adaptive_identifiability": {
            "all_phases_readable": _identifiability_row((), ()),
            "one_leg_phase_lost": _identifiability_row(("FL",), ("FL",)),
            "two_leg_phases_lost": _identifiability_row(("FL", "RR"), ("FL", "RR")),
            "three_leg_phases_lost": _identifiability_row(
                ("FL", "FR", "RL"), ("FL", "FR", "RL")
            ),
        },
        "conclusion": (
            "beta_1 = 3, so the open foot complex carries three gait classes, not "
            "two. Under the phase-coherence signal that physical rollouts produce, "
            "the harmonic-only readout is rank-2 on the four pure gaits: the pace "
            "generator is orthogonal to all of them and bound is indistinguishable "
            "from pronk. The gait-subspace readout represents all four exactly. "
            "The contact-adaptive complex remains load-bearing because it decides "
            "which gait coordinates stay identifiable as feet plant and lift."
        ),
    }


def _identifiability_row(silent_feet, stance_feet) -> dict[str, object]:
    result = identifiability(silent_feet, stance_feet)
    return {
        "silent_feet": list(silent_feet),
        "stance_feet": list(stance_feet),
        "observed_edges": result.observed_edges,
        "gait_coordinate_rank": result.rank,
        "fully_identifiable": result.identifiable,
        "beta1_of_contact_complex": result.beta1,
    }


__all__ = [
    "BOUND_CYCLE",
    "GAIT_CYCLES",
    "GAIT_NAMES",
    "GaitBasis",
    "Identifiability",
    "LEG_PAIRING_SIGNS",
    "LEG_PHASE_PATTERNS",
    "PAIR_FAMILIES",
    "PURE_GAIT_NAMES",
    "coherence_pattern",
    "contact_complex",
    "gait_basis",
    "gait_coherence_patterns",
    "gait_design_matrix",
    "gait_generator_flows",
    "identifiability",
    "observed_edge_mask",
    "readout_validity_report",
]
