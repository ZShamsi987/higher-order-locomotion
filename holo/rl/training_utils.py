"""Small shared utilities for numerically sound training runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np


# Brax owns these fields. They must retain the just-finished transition until
# PPO has consumed its termination/truncation and episode aggregates. Every
# other environment field is recurrent simulator/controller state and must be
# restored at an automatic reset.
BRAX_EPISODE_INFO_FIELDS = frozenset(
    {"steps", "truncation", "episode_done", "episode_metrics"}
)

# No recurrent environment field is carried across an episode boundary. A
# fresh reset is sampled from the terminal state's advanced RNG, so its own
# post-reset RNG, command, pose, latency, noise scale, histories, and controller
# state become the next episode's complete reset state. The empty constant stays
# public for callers and tests that import it.
AUTORESET_CARRY_FIELDS = frozenset()


@dataclass(frozen=True)
class BraxCurriculumPlan:
    """An exact two-phase plan in Brax PPO's indivisible update units."""

    requested_total_timesteps: int
    step_quantum: int
    warmup_timesteps: int
    course_timesteps: int
    warmup_evals: int
    course_evals: int
    warmup_training_epochs: int
    course_training_epochs: int

    @property
    def effective_warmup_fraction(self) -> float:
        return self.warmup_timesteps / self.requested_total_timesteps

    def to_dict(self) -> dict[str, int | float]:
        return {
            **asdict(self),
            "effective_warmup_fraction": self.effective_warmup_fraction,
        }


def brax_step_quantum(
    *,
    batch_size: int,
    unroll_length: int,
    num_minibatches: int,
    action_repeat: int = 1,
) -> int:
    """Environment steps executed by one Brax PPO training update."""
    values = {
        "batch_size": batch_size,
        "unroll_length": unroll_length,
        "num_minibatches": num_minibatches,
        "action_repeat": action_repeat,
    }
    invalid = {name: value for name, value in values.items() if value <= 0}
    if invalid:
        raise ValueError(f"Brax step-quantum inputs must be positive: {invalid}")
    return batch_size * unroll_length * num_minibatches * action_repeat


def _compatible_num_evals(update_count: int, requested_evals: int) -> int:
    """Choose a nearby eval count that cannot make Brax round the budget up.

    Brax runs ``num_evals - 1`` equal-sized training epochs (with one initial
    evaluation).  That epoch count must divide the number of PPO updates if the
    advertised environment-step budget is to remain exact.
    """
    if update_count <= 0:
        raise ValueError("each curriculum phase needs at least one PPO update")
    if requested_evals < 2:
        raise ValueError("curriculum phases require at least two evaluations")
    candidates = [
        epochs + 1
        for epochs in range(1, update_count + 1)
        if update_count % epochs == 0
    ]
    # Prefer fewer evaluations on an equal-distance tie: evaluation compiles
    # and simulates full episodes but contributes no learning samples.
    return min(candidates, key=lambda value: (abs(value - requested_evals), value))


def plan_exact_brax_curriculum(
    *,
    total_timesteps: int,
    warmup_fraction: float,
    total_evals: int,
    batch_size: int,
    unroll_length: int,
    num_minibatches: int,
    action_repeat: int = 1,
) -> BraxCurriculumPlan:
    """Split a budget without Brax silently adding steps to either phase.

    ``ppo.train`` rounds each phase up to a whole number of equally sized
    epochs.  Planning in update quanta and selecting compatible epoch counts
    keeps both the requested total and the 25/75 semantics exact.
    """
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be positive")
    if not np.isfinite(warmup_fraction) or not 0.0 < warmup_fraction < 1.0:
        raise ValueError("warmup_fraction must be finite and lie in (0, 1)")
    if total_evals < 2:
        raise ValueError("total_evals must be at least 2")
    quantum = brax_step_quantum(
        batch_size=batch_size,
        unroll_length=unroll_length,
        num_minibatches=num_minibatches,
        action_repeat=action_repeat,
    )
    if total_timesteps % quantum:
        lower = total_timesteps // quantum * quantum
        upper = lower + quantum
        raise ValueError(
            "num_timesteps must be divisible by the Brax PPO step quantum "
            f"{quantum}; nearest exact budgets are {lower} and {upper}"
        )
    total_updates = total_timesteps // quantum
    warmup_updates_float = total_updates * warmup_fraction
    warmup_updates = round(warmup_updates_float)
    if not np.isclose(warmup_updates, warmup_updates_float, rtol=0.0, atol=1e-12):
        raise ValueError(
            "warmup_fraction does not select a whole PPO update: "
            f"{warmup_updates_float} updates at quantum {quantum}"
        )
    course_updates = total_updates - warmup_updates
    if warmup_updates <= 0 or course_updates <= 0:
        raise ValueError("each curriculum phase needs at least one PPO update")

    target_warmup_evals = max(2, round(total_evals * warmup_fraction))
    target_course_evals = max(2, total_evals - target_warmup_evals)
    warmup_evals = _compatible_num_evals(warmup_updates, target_warmup_evals)
    course_evals = _compatible_num_evals(course_updates, target_course_evals)
    return BraxCurriculumPlan(
        requested_total_timesteps=total_timesteps,
        step_quantum=quantum,
        warmup_timesteps=warmup_updates * quantum,
        course_timesteps=course_updates * quantum,
        warmup_evals=warmup_evals,
        course_evals=course_evals,
        warmup_training_epochs=warmup_evals - 1,
        course_training_epochs=course_evals - 1,
    )


def full_state_training_wrap(
    env,
    *,
    episode_length: int,
    action_repeat: int,
    randomization_fn=None,
):
    """Brax training wrapper that resets all recurrent environment state.

    Brax 0.14's stock ``AutoResetWrapper`` restores only ``pipeline_state`` and
    ``obs``. These environments also carry controller, contact-filter,
    action-latency, observation-history, waypoint, and RNG state in
    ``State.info``. Leaving those values at their terminal-episode values creates
    an impossible hybrid state after every fall or time limit.

    Imports are local so CPU-only report and test environments do not need the
    GPU JAX/Brax stack.
    """
    import jax
    from jax import numpy as jp
    from brax.envs.base import Wrapper
    from brax.envs.wrappers import training

    if randomization_fn is None:
        wrapped = training.VmapWrapper(env)
    else:
        wrapped = training.DomainRandomizationVmapWrapper(env, randomization_fn)
    wrapped = training.EpisodeWrapper(wrapped, episode_length, action_repeat)

    class FullStateAutoResetWrapper(Wrapper):
        """Restore the reset state while retaining PPO's terminal bookkeeping."""

        def reset(self, rng):
            state = self.env.reset(rng)
            base_info = {
                key: value
                for key, value in state.info.items()
                if key not in BRAX_EPISODE_INFO_FIELDS
            }
            state.info["holo_first_pipeline_state"] = state.pipeline_state
            state.info["holo_first_obs"] = state.obs
            state.info["holo_first_reward"] = state.reward
            state.info["holo_first_metrics"] = state.metrics
            state.info["holo_first_base_info"] = base_info
            return state

        @staticmethod
        def _where_done(done, reset_value, current_value):
            mask = done
            if mask.shape and mask.shape[0] != reset_value.shape[0]:
                return current_value
            if mask.shape:
                mask = jp.reshape(
                    mask,
                    [reset_value.shape[0]]
                    + [1] * (len(reset_value.shape) - 1),
                )
            return jp.where(mask, reset_value, current_value)

        def _restore_before_step(self, state):
            done = state.done
            def select(reset, current):
                return self._where_done(done, reset, current)

            initial_info = state.info["holo_first_base_info"]
            restored_info = dict(state.info)
            for key, reset_value in initial_info.items():
                if key in AUTORESET_CARRY_FIELDS:
                    continue
                restored_info[key] = jax.tree.map(
                    select, reset_value, state.info[key]
                )
            if "steps" in restored_info:
                restored_info["steps"] = jp.where(
                    done, jp.zeros_like(restored_info["steps"]), restored_info["steps"]
                )
            return state.replace(
                pipeline_state=jax.tree.map(
                    select,
                    state.info["holo_first_pipeline_state"],
                    state.pipeline_state,
                ),
                obs=jax.tree.map(
                    select, state.info["holo_first_obs"], state.obs
                ),
                reward=jax.tree.map(
                    select, state.info["holo_first_reward"], state.reward
                ),
                done=jp.zeros_like(done),
                metrics=jax.tree.map(
                    select, state.info["holo_first_metrics"], state.metrics
                ),
                info=restored_info,
            )

        def step(self, state, action):
            state = self._restore_before_step(state)
            state = self.env.step(state, action)
            done = state.done
            def select(reset, current):
                return self._where_done(done, reset, current)

            # Brax's stock autoreset replays the first reset forever. That is
            # wrong here because command, start pose, action latency, and
            # observation-noise scale are episode-level random variables. Reset
            # from the env's already-advanced RNG and keep the fresh state only
            # for completed vector elements. JAX evaluates the batched reset for
            # every element; the select below makes the state transition exact
            # and deterministic for the completed ones.
            fresh = self.env.reset(state.info["rng"])
            fresh_base_info = {
                key: value
                for key, value in fresh.info.items()
                if key not in BRAX_EPISODE_INFO_FIELDS
            }
            next_info = dict(state.info)
            next_info["holo_first_pipeline_state"] = jax.tree.map(
                select,
                fresh.pipeline_state,
                state.info["holo_first_pipeline_state"],
            )
            next_info["holo_first_obs"] = jax.tree.map(
                select, fresh.obs, state.info["holo_first_obs"]
            )
            next_info["holo_first_reward"] = jax.tree.map(
                select, fresh.reward, state.info["holo_first_reward"]
            )
            next_info["holo_first_metrics"] = jax.tree.map(
                select, fresh.metrics, state.info["holo_first_metrics"]
            )
            next_info["holo_first_base_info"] = jax.tree.map(
                select,
                fresh_base_info,
                state.info["holo_first_base_info"],
            )
            # The transition keeps terminal reward/metrics/info for PPO. Only
            # the next policy observation and physical state become the reset
            # state; recurrent info is restored at the next call to ``step``.
            return state.replace(
                pipeline_state=jax.tree.map(
                    select,
                    fresh.pipeline_state,
                    state.pipeline_state,
                ),
                obs=jax.tree.map(
                    select, fresh.obs, state.obs
                ),
                info=next_info,
            )

    return FullStateAutoResetWrapper(wrapped)


def moving_average(
    values: list[float],
    window: int = 10,
) -> np.ndarray:
    """Trailing moving average with output aligned to every episode."""
    if window <= 0:
        raise ValueError("moving-average window must be positive")
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return array
    result = np.empty_like(array)
    cumulative = np.cumsum(array)
    for index in range(array.size):
        start = max(0, index - window + 1)
        total = cumulative[index]
        if start:
            total -= cumulative[start - 1]
        result[index] = total / (index - start + 1)
    return result
