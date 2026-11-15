"""GPU interaction and outer JIT boundaries using current continuous IPPO equations.

The step and update-finish bodies are copied explicitly from IPPOLearner;
paired checks compare the complete state and metrics with the public learner.
No production source is patched and no inner scan is replaced globally.
"""

from functools import partial
import time

from flax import struct
import jax
import jax.numpy as jnp

from sageflex.agents.batching import flatten_group_actions, group_observations, group_rngs
from sageflex.algorithms.api import TrainingMetrics
from sageflex.algorithms.ippo import IPPOTransition, _apply_policy
from sageflex.algorithms.primal_dual import reward_penalties, update_multipliers
from sageflex.algorithm_tools.rollout import (
    episode_next_time_indices, select_environment_rows, slice_episode_step, zero_inactive_rows,
)


def prepare_rollout(learner, learner_state, episode_batch):
    after_rollout_rng, rollout_rng = jax.random.split(learner_state.rng)
    next_rng, update_rng = jax.random.split(after_rollout_rng)
    rollout_state = learner._initialize_rollout_state(rollout_rng, episode_batch)
    penalties = reward_penalties(learner.constraint_schedule, learner_state.constraint_multipliers)
    return next_rng, update_rng, rollout_state, penalties


@struct.dataclass
class PolicyStepOutput:
    next_rng: jax.Array
    step_rng: jax.Array
    observations: dict[str, jax.Array]
    values: dict[str, jax.Array]
    actions: dict[str, jax.Array]
    log_probabilities: dict[str, jax.Array]
    environment_actions: jax.Array


def evaluate_and_sample_policy(learner, params, rollout_state):
    """Evaluate policies and sample actions with the original rollout RNG order."""
    current_rollout_state = rollout_state
    next_rng, sample_rng, step_rng = jax.random.split(
        current_rollout_state.rng, 3
    )
    active = current_rollout_state.active  # bool (B,)
    policy_obs = {
        group.key: zero_inactive_rows(
            current_rollout_state.observations[group.key],
            active,
            env_axis=1,
        )
        for group in learner.execution_groups
    }
    policy_output = {
        group.key: _apply_policy(
            network,
            params[group.key],
            policy_obs[group.key],
            group.parameter_set_indices,
        )
        for group, network in zip(
            learner.execution_groups,
            learner.networks,
            strict=True,
        )
    }
    values = {
        group.key: zero_inactive_rows(
            policy_output[group.key][1],
            active,
            env_axis=1,
        )
        for group in learner.execution_groups
    }
    sample_keys = group_rngs(sample_rng, len(learner.execution_groups))
    sampled = {
        group.key: learner._sample_actions(
            policy_output[group.key],
            group_key,
        )
        for group, group_key in zip(
            learner.execution_groups,
            sample_keys,
            strict=True,
        )
    }
    actions = {
        group.key: zero_inactive_rows(
            sampled[group.key][0],
            active,
            env_axis=1,
        )
        for group in learner.execution_groups
    }
    log_probabilities = {
        group.key: zero_inactive_rows(
            sampled[group.key][1],
            active,
            env_axis=1,
        )
        for group in learner.execution_groups
    }
    env_actions = flatten_group_actions(actions, learner.action_component_indices)

    return PolicyStepOutput(
        next_rng=next_rng, step_rng=step_rng, observations=policy_obs,
        values=values, actions=actions, log_probabilities=log_probabilities,
        environment_actions=env_actions,
    )

def advance_environment(learner, rollout_state, policy_output, episode_batch,
                        constraint_penalties, next_time_index, *, record_solver_status=False):
    """Advance physics and assemble the original IPPO transition on device."""
    agent_constraint_penalties = constraint_penalties[:learner.agent_constraint_count]
    global_constraint_penalties = constraint_penalties[learner.agent_constraint_count:]
    current_rollout_state = rollout_state
    active = current_rollout_state.active
    step_keys = jax.random.split(policy_output.step_rng, int(learner.config.num_parallel_envs))
    next_episode_steps = slice_episode_step(
        episode_batch,
        next_time_index,
    )
    candidate_state, time_step, converged = learner._step_environments(
        step_keys,
        current_rollout_state.env_state,
        policy_output.environment_actions,
        next_episode_steps,
    )

    # ``env.step`` remains vectorised for a static scan. Rows that ended
    # earlier retain their terminal state and emit zero-valued filler.
    next_env_state = select_environment_rows(
        active,
        candidate_state,
        current_rollout_state.env_state,
    )
    candidate_obs = group_observations(
        time_step.observations, learner.observation_component_indices,
    )
    ended = time_step.terminated | time_step.truncated
    continuing = active & ~ended
    next_observations = {
        group.key: jnp.where(
            continuing[None, :, None],
            candidate_obs[group.key],
            current_rollout_state.observations[group.key],
        )
        for group in learner.execution_groups
    }

    base_reward = jnp.swapaxes(time_step.rewards, 0, 1)
    constraint_penalty, all_vio = learner._constraint_penalty_and_violations(
        time_step,
        agent_constraint_penalties,
        global_constraint_penalties,
    )

    reward_stack = jax.lax.stop_gradient(
        base_reward - jnp.swapaxes(constraint_penalty, 0, 1) / 1000.0
    )
    valid_stack = jnp.broadcast_to(active[None, :], reward_stack.shape)
    reward_stack = jnp.where(valid_stack, reward_stack, 0.0)
    discount_stack = jnp.broadcast_to(
        time_step.discount[None, :], reward_stack.shape
    )
    discount_stack = jnp.where(valid_stack, discount_stack, 0.0)
    step_cost = jnp.sum(
        jnp.asarray(time_step.costs.raw_agent, dtype=jnp.float32),
        axis=-1,
    ) + jnp.asarray(time_step.costs.raw_global_extra, dtype=jnp.float32)
    step_cost = jnp.where(active, step_cost, 0.0)
    all_vio = jnp.where(active[:, None], all_vio, 0.0)

    grouped_rewards = {
        group.key: reward_stack[
            jnp.asarray(group.agent_indices, dtype=jnp.int32)
        ]
        for group in learner.execution_groups
    }
    grouped_valid = {
        group.key: valid_stack[
            jnp.asarray(group.agent_indices, dtype=jnp.int32)
        ]
        for group in learner.execution_groups
    }
    grouped_discounts = {
        group.key: discount_stack[
            jnp.asarray(group.agent_indices, dtype=jnp.int32)
        ]
        for group in learner.execution_groups
    }
    transition = IPPOTransition(
        discount=grouped_discounts,
        valid=grouped_valid,
        action=policy_output.actions,
        value=policy_output.values,
        reward=grouped_rewards,
        log_prob=policy_output.log_probabilities,
        obs=policy_output.observations,
        info={
            "cost": step_cost,
            "all_vio": all_vio,
        },
    )
    next_rollout_state = current_rollout_state.replace(
        env_state=next_env_state,
        observations=next_observations,
        active=continuing,
        rng=policy_output.next_rng,
    )
    if record_solver_status:
        return next_rollout_state, (transition, converged, active)
    return next_rollout_state, transition


def rollout_step(learner, params, rollout_state, episode_batch, constraint_penalties, next_time_index,
                 *, record_solver_status=False):
    policy_output = evaluate_and_sample_policy(learner, params, rollout_state)
    return advance_environment(
        learner, rollout_state, policy_output, episode_batch, constraint_penalties,
        next_time_index, record_solver_status=record_solver_status,
    )


def final_policy_values(learner, params, final_rollout_state):
    final_policy_obs = {
        group.key: zero_inactive_rows(
            final_rollout_state.observations[group.key],
            final_rollout_state.active,
            env_axis=1,
        )
        for group in learner.execution_groups
    }
    final_values = {
        group.key: zero_inactive_rows(
            _apply_policy(
                network,
                params[group.key],
                final_policy_obs[group.key],
                group.parameter_set_indices,
            )[1],
            final_rollout_state.active,
            env_axis=1,
        )
        for group, network in zip(
            learner.execution_groups,
            learner.networks,
            strict=True,
        )
    }
    return final_values


def learn_from_rollout(learner, learner_state, next_rng, update_rng, trajectory, final_values):
    mean_cost = jnp.mean(jnp.sum(trajectory.info["cost"], axis=0))
    reward_stack = jnp.concatenate(
        tuple(trajectory.reward[group.key] for group in learner.execution_groups),
        axis=1,
    )
    mean_episode_return = jnp.mean(jnp.sum(reward_stack, axis=0))
    mean_violations = jnp.mean(
        jnp.sum(trajectory.info["all_vio"], axis=0),
        axis=0,
    )
    mean_violations = mean_violations / learner.constraint_denoms
    advantages, targets = learner._compute_advantages(
        trajectory,
        final_values,
    )
    agent_batch, agent_advantages, agent_targets = learner._prepare_agent_batches(
        trajectory, advantages, targets
    )
    params, opt_state, update_metrics = learner._update_epochs(
        learner_state.params,
        learner_state.opt_state,
        update_rng,
        agent_batch,
        agent_advantages,
        agent_targets,
    )
    update_count = learner_state.update_count + jnp.asarray(1, dtype=jnp.int32)
    next_multipliers = update_multipliers(
        learner.constraint_schedule,
        learner_state.constraint_multipliers,
        mean_violations,
        update_count,
    )
    next_state = learner_state.replace(
        params=params,
        opt_state=opt_state,
        constraint_multipliers=next_multipliers,
        rng=next_rng,
        update_count=update_count,
    )
    learning_metrics = (
        update_metrics["actor_loss"],
        update_metrics["critic_loss"],
        update_metrics["entropy"],
        update_metrics["ratio"],
        update_metrics["approx_kl"],
        update_metrics["clip_fraction"],
        *((update_metrics["policy_std_mean"],) if not learner.is_discrete else ()),
    )
    base_metrics = jnp.stack(
        (
            mean_episode_return,
            mean_cost,
            jnp.sum(mean_violations),
            *learning_metrics,
        )
    ).astype(jnp.float32)
    metric_parts = [base_metrics, mean_violations]
    if learner.constraint_schedule.mode == "hard":
        metric_parts.append(learner_state.constraint_multipliers)
    return next_state, TrainingMetrics(metric_values=jnp.concatenate(metric_parts))


def collect_rollout(learner, learner_state, episode_batch):
    next_rng, update_rng, rollout_state, penalties = prepare_rollout(learner, learner_state, episode_batch)
    indices = episode_next_time_indices(
        num_steps=learner.config.steps_per_environment_per_update,
        episode_length=learner.env.episode_length,
    )
    step = lambda carry, index: rollout_step(learner, learner_state.params, carry, episode_batch, penalties, index)
    final_state, trajectory = jax.lax.scan(step, rollout_state, indices)
    values = final_policy_values(learner, learner_state.params, final_state)
    return next_rng, update_rng, trajectory, values


def train_chunk(learner, state, profiles):
    return jax.lax.scan(learner._update, state, profiles)


def diagnose_training(learner, state, profiles):
    """Replay complete training outside timing and count active successful steps."""
    def update(state, batch):
        next_rng, update_rng, carry, penalties = prepare_rollout(learner, state, batch)
        indices = episode_next_time_indices(
            num_steps=learner.config.steps_per_environment_per_update,
            episode_length=learner.env.episode_length,
        )
        def step(carry, index):
            return rollout_step(learner, state.params, carry, batch, penalties, index,
                                record_solver_status=True)
        final, (trajectory, converged, active) = jax.lax.scan(step, carry, indices)
        values = final_policy_values(learner, state.params, final)
        state, metrics = learn_from_rollout(learner, state, next_rng, update_rng, trajectory, values)
        checks = {"active_steps": jnp.sum(active, axis=0),
                  "converged_steps": jnp.sum(active & converged, axis=0),
                  "failed_active_steps": jnp.sum(active & ~converged, axis=0)}
        return state, (metrics, checks)
    return jax.lax.scan(update, state, profiles)


def stack_transitions(transitions):
    return jax.tree.map(lambda *steps: jnp.stack(steps), *transitions)


def compile_boundary(learner, boundary, initial_state, example_profiles, trainer_updates):
    """Compile the selected programs; host loops remain ordinary Python."""
    durations = {}

    def compile_program(name, function, *arguments):
        started = time.perf_counter()
        executable = jax.jit(function).lower(*arguments).compile()
        durations[name] = time.perf_counter() - started
        return executable

    if boundary == "trainer":
        profile_specs = jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct((trainer_updates, *leaf.shape), leaf.dtype),
            example_profiles,
        )
        executable = compile_program("trainer", partial(train_chunk, learner), initial_state, profile_specs)
        return lambda state, batches, stacked: executable(state, stacked), durations

    if boundary == "update":
        update = compile_program("update", learner._update, initial_state, example_profiles)
    else:
        next_rng, update_rng, carry, penalties = jax.eval_shape(
            partial(prepare_rollout, learner), initial_state, example_profiles,
        )
        transition_carry, transition = jax.eval_shape(
            partial(rollout_step, learner), initial_state.params, carry,
            example_profiles, penalties, jax.ShapeDtypeStruct((), jnp.int32),
        )
        values = jax.eval_shape(partial(final_policy_values, learner), initial_state.params, transition_carry)
        trajectory = jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(
                (learner.config.steps_per_environment_per_update, *leaf.shape), leaf.dtype,
            ), transition,
        )
        learn = compile_program("learning", partial(learn_from_rollout, learner),
                                initial_state, next_rng, update_rng, trajectory, values)
        if boundary == "rollout":
            collect = compile_program("rollout", partial(collect_rollout, learner), initial_state, example_profiles)

            def update(state, profiles):
                return learn(state, *collect(state, profiles))
        elif boundary in ("step", "split_device", "host_bridge"):
            prepare = compile_program("reset", partial(prepare_rollout, learner), initial_state, example_profiles)
            index_spec = jax.ShapeDtypeStruct((), jnp.int32)
            if boundary == "step":
                interact = compile_program("step", partial(rollout_step, learner), initial_state.params,
                                           carry, example_profiles, penalties, index_spec)
            else:
                policy_output = jax.eval_shape(
                    partial(evaluate_and_sample_policy, learner), initial_state.params, carry,
                )
                policy = compile_program("policy", partial(evaluate_and_sample_policy, learner),
                                         initial_state.params, carry)
                environment = compile_program("environment", partial(advance_environment, learner),
                                              carry, policy_output, example_profiles, penalties, index_spec)
                if boundary == "split_device":
                    def interact(params, carry, profiles, penalties, index):
                        policy_output = policy(params, carry)
                        return environment(carry, policy_output, profiles, penalties, index)
                else:
                    device = initial_state.rng.device

                    def interact(params, carry, profiles, penalties, index):
                        policy_output = policy(params, carry)
                        host_actions = jax.device_get(policy_output.environment_actions)
                        policy_output = policy_output.replace(
                            environment_actions=jax.device_put(host_actions, device),
                        )
                        carry, transition = environment(carry, policy_output, profiles, penalties, index)
                        host_observations = jax.device_get(carry.observations)
                        carry = carry.replace(observations=jax.device_put(host_observations, device))
                        return carry, transition

            finish_values = compile_program("final_values", partial(final_policy_values, learner), initial_state.params, carry)
            assemble = compile_program("assemble_trajectory", stack_transitions,
                                       tuple(transition for _ in range(learner.config.steps_per_environment_per_update)))
            indices = [jnp.asarray(min(index + 1, learner.env.episode_length - 1), dtype=jnp.int32)
                       for index in range(learner.config.steps_per_environment_per_update)]

            def update(state, profiles):
                next_rng, update_rng, carry, penalties = prepare(state, profiles)
                transitions = []
                for index in indices:
                    carry, transition = interact(state.params, carry, profiles, penalties, index)
                    transitions.append(transition)
                trajectory = assemble(tuple(transitions))
                values = finish_values(state.params, carry)
                return learn(state, next_rng, update_rng, trajectory, values)

    def python_trainer(state, batches, stacked):
        metrics = []
        for profiles in batches:
            state, update_metrics = update(state, profiles)
            metrics.append(update_metrics)
        return state, jax.tree.map(lambda *updates: jnp.stack(updates), *metrics)

    return python_trainer, durations
