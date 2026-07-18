"""Vectorized MJX domain randomization of friction, mass, PD gains, motors, and contacts."""

# A single fixed MuJoCo model is not a sufficient deployment distribution, so
# physics parameters are sampled per environment from ranges fixed in advance.

from __future__ import annotations

from dataclasses import asdict, dataclass


def actuator_force_limits_from_range(actuator_forcerange):
    """Absolute per-actuator force limits from the system, including any randomized scale."""
    try:
        import jax.numpy as jnp
        return jnp.max(jnp.abs(actuator_forcerange), axis=-1)
    except ModuleNotFoundError:  # pragma: no cover - CPU-only tests.
        import numpy as np
        return np.max(np.abs(actuator_forcerange), axis=-1)


@dataclass(frozen=True)
class DomainRandomizationConfig:
    enabled: bool = False
    friction_min: float = 0.55
    friction_max: float = 1.35
    mass_scale_min: float = 0.80
    mass_scale_max: float = 1.20
    kp_scale_min: float = 0.50
    kp_scale_max: float = 1.25
    kd_scale_min: float = 0.70
    kd_scale_max: float = 1.40
    motor_force_scale_min: float = 0.80
    motor_force_scale_max: float = 1.05
    contact_time_constant_min: float = 0.010
    contact_time_constant_max: float = 0.035
    contact_damping_ratio_min: float = 0.70
    contact_damping_ratio_max: float = 1.40

    def validate(self) -> None:
        pairs = {
            "friction": (self.friction_min, self.friction_max),
            "mass_scale": (self.mass_scale_min, self.mass_scale_max),
            "kp_scale": (self.kp_scale_min, self.kp_scale_max),
            "kd_scale": (self.kd_scale_min, self.kd_scale_max),
            "motor_force_scale": (
                self.motor_force_scale_min,
                self.motor_force_scale_max,
            ),
            "contact_time_constant": (
                self.contact_time_constant_min,
                self.contact_time_constant_max,
            ),
            "contact_damping_ratio": (
                self.contact_damping_ratio_min,
                self.contact_damping_ratio_max,
            ),
        }
        for name, (lower, upper) in pairs.items():
            if lower <= 0.0 or upper < lower:
                raise ValueError(
                    f"invalid {name} randomization range [{lower}, {upper}]"
                )

    def to_dict(self) -> dict[str, float | bool]:
        return asdict(self)


def make_domain_randomization_fn(config: DomainRandomizationConfig):
    """Return a Brax-compatible batched MJX system randomizer."""

    config.validate()
    if not config.enabled:
        return None

    try:
        import jax
        import jax.numpy as jnp
    except ModuleNotFoundError as exc:  # pragma: no cover - GPU-only dependency.
        raise ModuleNotFoundError(
            "domain randomization requires the JAX simulation stack"
        ) from exc

    def randomize(sys, rng):
        @jax.vmap
        def sample(key):
            keys = jax.random.split(key, 7)
            friction = jax.random.uniform(
                keys[0], (), minval=config.friction_min, maxval=config.friction_max
            )
            mass_scale = jax.random.uniform(
                keys[1],
                (),
                minval=config.mass_scale_min,
                maxval=config.mass_scale_max,
            )
            kp_scale = jax.random.uniform(
                keys[2], (), minval=config.kp_scale_min, maxval=config.kp_scale_max
            )
            kd_scale = jax.random.uniform(
                keys[3], (), minval=config.kd_scale_min, maxval=config.kd_scale_max
            )
            force_scale = jax.random.uniform(
                keys[4],
                (),
                minval=config.motor_force_scale_min,
                maxval=config.motor_force_scale_max,
            )
            time_constant = jax.random.uniform(
                keys[5],
                (),
                minval=config.contact_time_constant_min,
                maxval=config.contact_time_constant_max,
            )
            damping_ratio = jax.random.uniform(
                keys[6],
                (),
                minval=config.contact_damping_ratio_min,
                maxval=config.contact_damping_ratio_max,
            )

            geom_friction = sys.geom_friction.at[:, 0].set(friction)
            body_mass = sys.body_mass * mass_scale
            body_inertia = sys.body_inertia * mass_scale
            actuator_gainprm = sys.actuator_gainprm.at[:, 0].set(
                sys.actuator_gainprm[:, 0] * kp_scale
            )
            actuator_biasprm = sys.actuator_biasprm.at[:, 1].set(
                sys.actuator_biasprm[:, 1] * kp_scale
            )
            actuator_biasprm = actuator_biasprm.at[:, 2].set(
                sys.actuator_biasprm[:, 2] * kd_scale
            )
            actuator_forcerange = sys.actuator_forcerange * force_scale
            geom_solref = sys.geom_solref.at[:, 0].set(time_constant)
            geom_solref = geom_solref.at[:, 1].set(damping_ratio)
            return (
                geom_friction,
                body_mass,
                body_inertia,
                actuator_gainprm,
                actuator_biasprm,
                actuator_forcerange,
                geom_solref,
            )

        values = sample(rng)
        names = (
            "geom_friction",
            "body_mass",
            "body_inertia",
            "actuator_gainprm",
            "actuator_biasprm",
            "actuator_forcerange",
            "geom_solref",
        )
        replacements = dict(zip(names, values, strict=True))
        in_axes = jax.tree.map(lambda _: None, sys)
        in_axes = in_axes.tree_replace({name: 0 for name in names})
        return sys.tree_replace(replacements), in_axes

    return randomize
