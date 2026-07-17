"""Shared four-foot force-contact estimator for MJX, PhysX, and deployment.

Backends may obtain the raw normal-load signal differently, but policy contacts
always pass through this exact causal filter, hysteresis, ordering, noise/dropout,
and latency contract.  Privileged kinematic foot height is never a policy input.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class ContactEstimatorSpec:
    protocol_version: str = "four-foot-force-contact-v1"
    foot_order: tuple[str, ...] = ("FL", "FR", "RL", "RR")
    force_on_threshold_n: float = 5.0
    force_off_threshold_n: float = 3.0
    low_pass_alpha: float = 0.5
    latency_steps: int = 1
    force_noise_std_n: float = 0.0
    dropout_probability: float = 0.0

    def __post_init__(self) -> None:
        if self.foot_order != ("FL", "FR", "RL", "RR"):
            raise ValueError("contact estimator foot order must be FL/FR/RL/RR")
        if not 0.0 <= self.force_off_threshold_n <= self.force_on_threshold_n:
            raise ValueError("contact hysteresis thresholds are invalid")
        if not 0.0 < self.low_pass_alpha <= 1.0:
            raise ValueError("contact low-pass alpha must lie in (0, 1]")
        if self.latency_steps < 0 or self.force_noise_std_n < 0.0:
            raise ValueError("contact latency/noise must be non-negative")
        if not 0.0 <= self.dropout_probability <= 1.0:
            raise ValueError("contact dropout probability must lie in [0, 1]")

    def digest(self) -> str:
        encoded = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def initial_contact_state(batch_shape: tuple[int, ...], spec: ContactEstimatorSpec):
    filtered = np.zeros((*batch_shape, 4), dtype=np.float32)
    contacts = np.zeros((*batch_shape, 4), dtype=np.float32)
    history = np.zeros((*batch_shape, spec.latency_steps + 1, 4), dtype=np.float32)
    return filtered, contacts, history


def initialize_contact_estimate_from_force(
    raw_normal_force_n: np.ndarray, spec: ContactEstimatorSpec
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Initialize a measured-contact reset without consuming stochastic noise.

    Reset differs from a causal runtime update: MJX and PhysX both seed the
    filter, hysteresis state, observed contact, and every latency slot from
    their measured post-reset force.  Applying noise or dropout here would
    create a backend-specific first-frame transient.
    """
    raw = np.asarray(raw_normal_force_n, dtype=np.float32)
    if raw.shape[-1:] != (4,) or not np.isfinite(raw).all():
        raise ValueError("contact reset requires a finite four-foot force sample")
    filtered = np.maximum(raw, 0.0).astype(np.float32)
    current = (filtered >= spec.force_on_threshold_n).astype(np.float32)
    observed = current.copy()
    history = np.repeat(
        observed[..., None, :], spec.latency_steps + 1, axis=-2
    ).astype(np.float32)
    return observed, filtered, current, history


def initialize_contact_estimate_from_force_jax(raw_normal_force_n, spec: ContactEstimatorSpec):
    """JAX reset counterpart of :func:`initialize_contact_estimate_from_force`."""
    import jax.numpy as jnp

    raw = jnp.asarray(raw_normal_force_n, dtype=jnp.float32)
    filtered = jnp.maximum(raw, 0.0)
    current = (filtered >= spec.force_on_threshold_n).astype(jnp.float32)
    observed = current
    history = jnp.repeat(observed[..., None, :], spec.latency_steps + 1, axis=-2)
    return observed, filtered, current, history


def update_contact_estimate(
    raw_normal_force_n: np.ndarray,
    previous_filtered_force_n: np.ndarray,
    previous_contact: np.ndarray,
    contact_history: np.ndarray,
    spec: ContactEstimatorSpec,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Update one or a batch of causal contact estimates in canonical order."""
    raw = np.asarray(raw_normal_force_n, dtype=np.float32)
    filtered0 = np.asarray(previous_filtered_force_n, dtype=np.float32)
    previous = np.asarray(previous_contact, dtype=np.float32)
    history = np.asarray(contact_history, dtype=np.float32)
    if raw.shape[-1:] != (4,) or filtered0.shape != raw.shape or previous.shape != raw.shape:
        raise ValueError("contact force/filter/state shapes must end in four feet")
    if history.shape != (*raw.shape[:-1], spec.latency_steps + 1, 4):
        raise ValueError("contact latency history shape disagrees with estimator spec")
    if rng is None and (spec.force_noise_std_n or spec.dropout_probability):
        raise ValueError("stochastic contact estimator requires an explicit persistent RNG")
    generator = rng or np.random.default_rng(0)
    noisy = raw
    if spec.force_noise_std_n:
        noisy = noisy + generator.normal(0.0, spec.force_noise_std_n, raw.shape)
    noisy = np.maximum(noisy, 0.0)
    filtered = (
        spec.low_pass_alpha * noisy
        + (1.0 - spec.low_pass_alpha) * filtered0
    ).astype(np.float32)
    current = np.where(
        previous > 0.5,
        filtered >= spec.force_off_threshold_n,
        filtered >= spec.force_on_threshold_n,
    ).astype(np.float32)
    observed = current
    if spec.dropout_probability:
        observed = current * generator.binomial(
            1, 1.0 - spec.dropout_probability, current.shape
        )
    next_history = np.concatenate((history[..., 1:, :], observed[..., None, :]), axis=-2)
    return next_history[..., 0, :], filtered, current, next_history


def update_contact_estimate_jax(
    raw_normal_force_n,
    previous_filtered_force_n,
    previous_contact,
    contact_history,
    spec: ContactEstimatorSpec,
    rng,
):
    import jax
    import jax.numpy as jnp

    noise_rng, dropout_rng = jax.random.split(rng)
    noisy = jnp.maximum(
        raw_normal_force_n
        + spec.force_noise_std_n * jax.random.normal(noise_rng, raw_normal_force_n.shape),
        0.0,
    )
    filtered = (
        spec.low_pass_alpha * noisy
        + (1.0 - spec.low_pass_alpha) * previous_filtered_force_n
    )
    current = jnp.where(
        previous_contact > 0.5,
        filtered >= spec.force_off_threshold_n,
        filtered >= spec.force_on_threshold_n,
    ).astype(jnp.float32)
    keep = jax.random.bernoulli(
        dropout_rng, 1.0 - spec.dropout_probability, current.shape
    ).astype(jnp.float32)
    observed = current * keep
    next_history = jnp.concatenate(
        (contact_history[..., 1:, :], observed[..., None, :]), axis=-2
    )
    return next_history[..., 0, :], filtered, current, next_history


__all__ = [
    "ContactEstimatorSpec",
    "initial_contact_state",
    "initialize_contact_estimate_from_force",
    "initialize_contact_estimate_from_force_jax",
    "update_contact_estimate",
    "update_contact_estimate_jax",
]
