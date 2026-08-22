"""MuJoCo Playground adapter exposing a degradable vectorised quadruped task.

This is the only module in :mod:`holo.degradation` that knows about a simulator,
and it satisfies :class:`holo.degradation.training.DegradableVectorEnvironment`.
Playground and JAX are imported lazily in the constructor, so importing this
module never fails and the rest of the package can be tested without a GPU stack.

A fault scales each actuator's torque ceiling, ``tau_max_i <- rho_i *
tau_max_nominal_i`` (MuJoCo's ``actuator_forcerange``), symmetrically about zero,
and leaves gear ratios, joint limits, damping, the controller, and the
observation unchanged. Zeroing the action would keep full torque authority (a
command fault), locking the joint would change the kinematics, and adding damping
would change the passive dynamics. Limits are always derived from the nominal
range captured at construction, so degradation cannot compound across episodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from holo.degradation.go1_complex import NUMBER_OF_JOINTS

# Default Playground task. Flat terrain keeps terrain variation from confounding
# the actuator-authority manipulation.
DEFAULT_TASK_NAME = "Go1JoystickFlatTerrain"

# Observation widths asserted against the task at construction, so a Playground
# version change that alters the observation cannot silently reshape the inputs
# a trained policy expects.
EXPECTED_OBSERVATION_DIMENSION = 48
EXPECTED_PRIVILEGED_DIMENSION = 123


class PlaygroundUnavailableError(RuntimeError):
    """Raised when the optional MuJoCo Playground dependency is not installed."""


@dataclass
class PlaygroundEnvironmentConfiguration:
    """Construction parameters for the adapter."""

    task_name: str = DEFAULT_TASK_NAME
    number_of_environments: int = 2048
    episode_length: int = 1000
    action_repeat: int = 1
    seed: int = 0
    # Assert the observation contract unless a caller knowingly opts out, e.g.
    # when experimenting with a modified task.
    enforce_observation_contract: bool = True
    task_overrides: dict[str, Any] = field(default_factory=dict)


def _import_playground() -> tuple[Any, Any, Any]:
    """Import Playground, JAX, and the JAX-to-torch bridge, or explain why not.

    Kept in a function so the failure is raised where it can be handled and
    reported, rather than at module import where it would break unrelated tests.
    """
    try:
        import jax  # noqa: F401
        import jax.numpy as jax_numpy  # noqa: F401
        from mujoco_playground import registry  # noqa: F401
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise PlaygroundUnavailableError(
            "MuJoCo Playground and JAX are required to construct "
            "PlaygroundDegradableEnvironment. Install them with "
            "`pip install mujoco-playground jax[cuda12]`, or drive the study "
            "with any other object satisfying DegradableVectorEnvironment."
        ) from error
    import jax
    import jax.numpy as jax_numpy
    from mujoco_playground import registry

    return jax, jax_numpy, registry


class PlaygroundDegradableEnvironment:
    """Vectorised Playground task with per-environment actuator degradation.

    Satisfies :class:`~holo.degradation.training.DegradableVectorEnvironment`.

    Notes
    -----
    Tensors crossing the JAX/torch boundary are converted through DLPack where
    available and via NumPy otherwise. The conversion is the main per-step cost of
    this adapter; a fully JAX-native trainer would avoid it, at the price of not
    being able to reuse the torch actors defined in this package.
    """

    def __init__(self, configuration: PlaygroundEnvironmentConfiguration | None = None) -> None:
        self.configuration = configuration or PlaygroundEnvironmentConfiguration()
        jax, jax_numpy, registry = _import_playground()
        self._jax = jax
        self._jax_numpy = jax_numpy

        self._environment = registry.load(
            self.configuration.task_name,
            config_overrides=self.configuration.task_overrides or None,
        )

        self.number_of_environments = int(self.configuration.number_of_environments)
        self.action_dimension = NUMBER_OF_JOINTS
        self.observation_dimension = int(
            getattr(self._environment, "observation_size", EXPECTED_OBSERVATION_DIMENSION)
        )
        self.privileged_observation_dimension = EXPECTED_PRIVILEGED_DIMENSION

        if self.configuration.enforce_observation_contract:
            self._assert_observation_contract()

        # Immutable baseline. Every episode's limits derive from this copy, never
        # from the currently applied limits, so degradation cannot compound.
        model = self._underlying_model()
        self._nominal_force_range = np.array(model.actuator_forcerange, copy=True)

        self._reset_fn = jax.jit(jax.vmap(self._environment.reset))
        self._step_fn = jax.jit(jax.vmap(self._environment.step))
        self._rng = jax.random.PRNGKey(self.configuration.seed)
        self._state = None

    # -- contract -----------------------------------------------------------

    def _assert_observation_contract(self) -> None:
        """Fail loudly if the task's observation width is not what actors expect.

        Observation drift is otherwise hard to spot, because the network keeps
        emitting plausible actions.
        """
        if self.observation_dimension != EXPECTED_OBSERVATION_DIMENSION:
            raise ValueError(
                f"task {self.configuration.task_name!r} exposes "
                f"{self.observation_dimension} observation features, but the actors "
                f"in holo.degradation expect {EXPECTED_OBSERVATION_DIMENSION}. "
                "Retrain against the new contract or pass "
                "enforce_observation_contract=False deliberately."
            )

    def _underlying_model(self) -> Any:
        """Return the MuJoCo model regardless of how the task wraps it."""
        for attribute in ("mj_model", "model", "_mj_model", "sys"):
            model = getattr(self._environment, attribute, None)
            if model is not None and hasattr(model, "actuator_forcerange"):
                return model
        raise AttributeError(
            "could not locate a MuJoCo model exposing actuator_forcerange on "
            f"task {self.configuration.task_name!r}"
        )

    # -- degradation --------------------------------------------------------

    def set_torque_scale(self, torque_scale: Any) -> None:
        """Apply per-environment, per-actuator torque-ceiling multipliers.

        Parameters
        ----------
        torque_scale:
            Shape ``(number_of_environments, 12)``, each entry in ``[0, 1]``.

        Notes
        -----
        The scale multiplies the nominal force range captured at construction,
        symmetrically about zero so that a degraded actuator loses authority
        equally in both directions. An asymmetric fault would be a different
        intervention and is not what the study models.
        """
        scale = np.asarray(
            torque_scale.detach().cpu().numpy() if hasattr(torque_scale, "detach") else torque_scale,
            dtype=np.float64,
        )
        if scale.shape != (self.number_of_environments, self.action_dimension):
            raise ValueError(
                f"torque scale must have shape "
                f"({self.number_of_environments}, {self.action_dimension}), "
                f"received {scale.shape}"
            )
        if np.any(scale < 0.0) or np.any(scale > 1.0):
            raise ValueError("torque scale entries must lie in [0, 1]")

        # (environments, actuators, 2): lower and upper bounds scaled together.
        self._per_environment_force_range = (
            self._nominal_force_range[None, :, :] * scale[:, :, None]
        )

        # Computing the degraded range does not apply it. The stepped model is
        # closed over by ``jax.jit(jax.vmap(self._environment.step))`` at
        # construction, so nothing written here reaches the simulator: a
        # per-environment ``actuator_forcerange`` has to be carried as a batched
        # ``sys`` field with a matching ``in_axes`` tree, as
        # ``holo.sim.domain_randomization`` does. Until that exists, any degraded
        # scale is refused, because accepting it would silently train and
        # evaluate the degraded regime at full torque authority.
        if not np.allclose(scale, 1.0):
            raise NotImplementedError(
                "PlaygroundDegradableEnvironment cannot yet apply a degraded "
                "torque ceiling: the jitted step function closes over an "
                "unbatched MuJoCo model, so per-environment actuator_forcerange "
                "never reaches the simulator and every fault would silently be a "
                "no-op. Plumb a batched `sys` field plus `in_axes` (see "
                "holo.sim.domain_randomization.domain_randomize) before running "
                "the degraded regime, or drive the study with another "
                "DegradableVectorEnvironment implementation."
            )

    def nominal_force_range(self) -> np.ndarray:
        """Immutable copy of the healthy per-actuator torque limits."""
        return np.array(self._nominal_force_range, copy=True)

    # -- rollout ------------------------------------------------------------

    def _to_torch(self, array: Any) -> Any:
        """Convert a JAX array to torch without a host round-trip where possible."""
        import torch

        try:  # pragma: no cover - depends on the installed JAX/torch build
            from torch.utils import dlpack as torch_dlpack

            return torch_dlpack.from_dlpack(array)
        except Exception:
            return torch.from_numpy(np.asarray(array))

    def reset(self) -> tuple[Any, Any]:
        """Reset every environment and return ``(observation, privileged)``."""
        self._rng, subkey = self._jax.random.split(self._rng)
        keys = self._jax.random.split(subkey, self.number_of_environments)
        self._state = self._reset_fn(keys)
        return self._observations(self._state)

    def step(self, action: Any) -> tuple[Any, Any, Any, Any, dict]:
        """Advance one control step for every environment."""
        if self._state is None:
            raise RuntimeError("reset() must be called before step()")
        jax_action = self._jax_numpy.asarray(
            action.detach().cpu().numpy() if hasattr(action, "detach") else action
        )
        self._state = self._step_fn(self._state, jax_action)
        observation, privileged = self._observations(self._state)
        reward = self._to_torch(self._state.reward)
        done = self._to_torch(self._state.done)
        return observation, privileged, reward, done, self._info(self._state)

    def _observations(self, state: Any) -> tuple[Any, Any]:
        """Extract policy and privileged observations from a task state."""
        observation = state.obs
        if isinstance(observation, dict):
            # Playground tasks with asymmetric actor/critic inputs return a dict.
            policy_observation = observation.get("state", observation.get("policy"))
            privileged_observation = observation.get(
                "privileged_state", observation.get("privileged", policy_observation)
            )
        else:
            policy_observation = observation
            privileged_observation = observation
        return self._to_torch(policy_observation), self._to_torch(privileged_observation)

    def _info(self, state: Any) -> dict:
        """Assemble the metric fields the trainer's outcome record requires."""
        metrics = getattr(state, "metrics", {}) or {}
        info = getattr(state, "info", {}) or {}

        fell = info.get("fell", metrics.get("fell"))
        if fell is None:
            # Fall back to the termination flag: a Playground locomotion task
            # terminates on loss of balance, so `done` before the time limit is a
            # fall. This is a fallback, not a substitute for an explicit signal.
            fell = state.done
        commanded = info.get("command", info.get("commanded_velocity"))
        realised = info.get("realised_velocity", metrics.get("realised_velocity"))

        return {
            "fell": self._to_torch(fell),
            "commanded_velocity": self._to_torch(commanded) if commanded is not None else None,
            "realised_velocity": self._to_torch(realised) if realised is not None else None,
            "raw_metrics": metrics,
        }


__all__ = [
    "DEFAULT_TASK_NAME",
    "EXPECTED_OBSERVATION_DIMENSION",
    "PlaygroundDegradableEnvironment",
    "PlaygroundEnvironmentConfiguration",
    "PlaygroundUnavailableError",
]
