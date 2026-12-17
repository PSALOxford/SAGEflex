"""Complete numerical training under six explicit compilation boundaries."""

from functools import partial
import time
from flax import struct
import jax
import jax.numpy as jnp
from sageflex.agents.batching import (
    flatten_group_actions,
    group_observations,
    group_rngs,
)
from sageflex.algorithms.api import TrainingMetrics
from sageflex.algorithms.ippo import IPPOTransition, _apply_policy
from sageflex.algorithms.primal_dual import reward_penalties, update_multipliers
from sageflex.algorithm_tools.rollout import (
    episode_next_time_indices,
    select_environment_rows,
    slice_episode_step,
    zero_inactive_rows,
)
import hashlib
import json
from pathlib import Path
import sys
from flax import serialization
import numpy as np
from sageflex import build_experiment
from sageflex.algorithms.ippo import IPPO, IPPOLearner, TrainingConfig
from sageflex.envs import HEMS, DistNetEnv, TransDistNetEnv
from sageflex.envs.trans_distnet_env import (
    DistributionFeeder,
    EnvironmentParameters as CoupledParameters,
)
from sageflex.envs.distnet_env import EnvironmentParameters
import csv
from datetime import datetime, timezone
import os
import shutil
import signal
import subprocess
from collections import defaultdict

from benchmarks.case_study_1.run import (
    ROOT,
    capture_source,
    hardware_metadata,
    source_hashes,
)


def prepare_rollout(learner, learner_state, episode_batch):
    after_rollout_rng, rollout_rng = jax.random.split(learner_state.rng)
    next_rng, update_rng = jax.random.split(after_rollout_rng)
    rollout_state = learner._initialize_rollout_state(rollout_rng, episode_batch)
    penalties = reward_penalties(
        learner.constraint_schedule, learner_state.constraint_multipliers
    )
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
    next_rng, sample_rng, step_rng = jax.random.split(current_rollout_state.rng, 3)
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
        next_rng=next_rng,
        step_rng=step_rng,
        observations=policy_obs,
        values=values,
        actions=actions,
        log_probabilities=log_probabilities,
        environment_actions=env_actions,
    )


def advance_environment(
    learner,
    rollout_state,
    policy_output,
    episode_batch,
    constraint_penalties,
    next_time_index,
    *,
    record_solver_status=False,
):
    """Advance physics and assemble the original IPPO transition on device."""
    agent_constraint_penalties = constraint_penalties[: learner.agent_constraint_count]
    global_constraint_penalties = constraint_penalties[learner.agent_constraint_count :]
    current_rollout_state = rollout_state
    active = current_rollout_state.active
    step_keys = jax.random.split(
        policy_output.step_rng, int(learner.config.num_parallel_envs)
    )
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
        time_step.observations,
        learner.observation_component_indices,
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
    discount_stack = jnp.broadcast_to(time_step.discount[None, :], reward_stack.shape)
    discount_stack = jnp.where(valid_stack, discount_stack, 0.0)
    step_cost = jnp.sum(
        jnp.asarray(time_step.costs.raw_agent, dtype=jnp.float32),
        axis=-1,
    ) + jnp.asarray(time_step.costs.raw_global_extra, dtype=jnp.float32)
    step_cost = jnp.where(active, step_cost, 0.0)
    all_vio = jnp.where(active[:, None], all_vio, 0.0)

    grouped_rewards = {
        group.key: reward_stack[jnp.asarray(group.agent_indices, dtype=jnp.int32)]
        for group in learner.execution_groups
    }
    grouped_valid = {
        group.key: valid_stack[jnp.asarray(group.agent_indices, dtype=jnp.int32)]
        for group in learner.execution_groups
    }
    grouped_discounts = {
        group.key: discount_stack[jnp.asarray(group.agent_indices, dtype=jnp.int32)]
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


def rollout_step(
    learner,
    params,
    rollout_state,
    episode_batch,
    constraint_penalties,
    next_time_index,
    *,
    record_solver_status=False,
):
    policy_output = evaluate_and_sample_policy(learner, params, rollout_state)
    return advance_environment(
        learner,
        rollout_state,
        policy_output,
        episode_batch,
        constraint_penalties,
        next_time_index,
        record_solver_status=record_solver_status,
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


def learn_from_rollout(
    learner, learner_state, next_rng, update_rng, trajectory, final_values
):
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
    next_rng, update_rng, rollout_state, penalties = prepare_rollout(
        learner, learner_state, episode_batch
    )
    _, trajectory, values = learner._collect_trajectories(
        learner_state.params,
        rollout_state,
        episode_batch,
        penalties,
    )
    return next_rng, update_rng, trajectory, values


def diagnose_update(learner, state, batch):
    """Replay one complete update and count active successful physics steps."""
    next_rng, update_rng, carry, penalties = prepare_rollout(learner, state, batch)
    indices = episode_next_time_indices(
        num_steps=learner.config.steps_per_environment_per_update,
        episode_length=learner.env.episode_length,
    )
    step = partial(
        rollout_step,
        learner,
        state.params,
        episode_batch=batch,
        constraint_penalties=penalties,
        record_solver_status=True,
    )
    final, (trajectory, converged, active) = jax.lax.scan(
        lambda carry, index: step(carry, next_time_index=index), carry, indices
    )
    values = final_policy_values(learner, state.params, final)
    state, metrics = learn_from_rollout(
        learner, state, next_rng, update_rng, trajectory, values
    )
    checks = {
        "active_steps": jnp.sum(active, axis=0),
        "converged_steps": jnp.sum(active & converged, axis=0),
        "failed_active_steps": jnp.sum(active & ~converged, axis=0),
    }
    return state, (metrics, checks)


def compile_program(durations, name, function, *arguments):
    started = time.perf_counter()
    executable = jax.jit(function).lower(*arguments).compile()
    durations[name] = time.perf_counter() - started
    return executable


def split_interaction(
    params, carry, profiles, penalties, index, *, policy, environment, host_bridge
):
    policy_output = policy(params, carry)
    device = policy_output.next_rng.device
    if host_bridge:
        host_actions = jax.device_get(policy_output.environment_actions)
        policy_output = policy_output.replace(
            environment_actions=jax.device_put(host_actions, device)
        )
    carry, transition = environment(carry, policy_output, profiles, penalties, index)
    if host_bridge:
        host_observations = jax.device_get(carry.observations)
        carry = carry.replace(observations=jax.device_put(host_observations, device))
    return carry, transition


def step_update(
    state, profiles, *, prepare, interact, indices, assemble, finish_values, learn
):
    next_rng, update_rng, carry, penalties = prepare(state, profiles)
    transitions = []
    for index in indices:
        carry, transition = interact(state.params, carry, profiles, penalties, index)
        transitions.append(transition)
    trajectory = assemble(tuple(transitions))
    values = finish_values(state.params, carry)
    return learn(state, next_rng, update_rng, trajectory, values)


def python_trainer(state, batches, stacked, *, update):
    metrics = []
    for profiles in batches:
        state, update_metrics = update(state, profiles)
        metrics.append(update_metrics)
    return state, jax.tree.map(lambda *updates: jnp.stack(updates), *metrics)


def compile_boundary(
    learner, boundary, initial_state, example_profiles, trainer_updates
):
    """Compile the selected programs; host loops remain ordinary Python."""
    durations = {}

    compile_stage = partial(compile_program, durations)

    if boundary == "trainer":
        profile_specs = jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(
                (trainer_updates, *leaf.shape), leaf.dtype
            ),
            example_profiles,
        )
        executable = compile_stage(
            "trainer",
            partial(jax.lax.scan, learner._update),
            initial_state,
            profile_specs,
        )
        return lambda state, batches, stacked: executable(state, stacked), durations

    if boundary == "update":
        update = compile_stage(
            "update", learner._update, initial_state, example_profiles
        )
    else:
        next_rng, update_rng, carry, penalties = jax.eval_shape(
            partial(prepare_rollout, learner),
            initial_state,
            example_profiles,
        )
        transition_carry, transition = jax.eval_shape(
            partial(rollout_step, learner),
            initial_state.params,
            carry,
            example_profiles,
            penalties,
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        values = jax.eval_shape(
            partial(final_policy_values, learner),
            initial_state.params,
            transition_carry,
        )
        trajectory = jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(
                (learner.config.steps_per_environment_per_update, *leaf.shape),
                leaf.dtype,
            ),
            transition,
        )
        learn = compile_stage(
            "learning",
            partial(learn_from_rollout, learner),
            initial_state,
            next_rng,
            update_rng,
            trajectory,
            values,
        )
        if boundary == "rollout":
            collect = compile_stage(
                "rollout",
                partial(collect_rollout, learner),
                initial_state,
                example_profiles,
            )
            update = lambda state, profiles: learn(state, *collect(state, profiles))
        elif boundary in ("step", "split_device", "host_bridge"):
            prepare = compile_stage(
                "reset",
                partial(prepare_rollout, learner),
                initial_state,
                example_profiles,
            )
            index_spec = jax.ShapeDtypeStruct((), jnp.int32)
            if boundary == "step":
                interact = compile_stage(
                    "step",
                    partial(rollout_step, learner),
                    initial_state.params,
                    carry,
                    example_profiles,
                    penalties,
                    index_spec,
                )
            else:
                policy_output = jax.eval_shape(
                    partial(evaluate_and_sample_policy, learner),
                    initial_state.params,
                    carry,
                )
                policy = compile_stage(
                    "policy",
                    partial(evaluate_and_sample_policy, learner),
                    initial_state.params,
                    carry,
                )
                environment = compile_stage(
                    "environment",
                    partial(advance_environment, learner),
                    carry,
                    policy_output,
                    example_profiles,
                    penalties,
                    index_spec,
                )
                interact = partial(
                    split_interaction,
                    policy=policy,
                    environment=environment,
                    host_bridge=boundary == "host_bridge",
                )

            finish_values = compile_stage(
                "final_values",
                partial(final_policy_values, learner),
                initial_state.params,
                carry,
            )
            assemble = compile_stage(
                "assemble_trajectory",
                lambda transitions: jax.tree.map(
                    lambda *steps: jnp.stack(steps), *transitions
                ),
                tuple(
                    transition
                    for _ in range(learner.config.steps_per_environment_per_update)
                ),
            )
            indices = [
                jnp.asarray(
                    min(index + 1, learner.env.episode_length - 1), dtype=jnp.int32
                )
                for index in range(learner.config.steps_per_environment_per_update)
            ]

            update = partial(
                step_update,
                prepare=prepare,
                interact=interact,
                indices=indices,
                assemble=assemble,
                finish_values=finish_values,
                learn=learn,
            )
    return partial(python_trainer, update=update), durations


class BenchmarkHEMS(HEMS):
    """Keep failed network status visible in the benchmark cost diagnostic."""

    def costs(
        self,
        previous_state,
        actions,
        device_output,
        agent_metrics,
        power_flow_output,
        next_state,
    ):
        costs = super().costs(
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
        )
        return costs.replace(
            raw_global_extra=jnp.where(
                power_flow_output.status.converged,
                costs.raw_global_extra,
                jnp.nan,
            )
        )


class BenchmarkDistNetEnv(DistNetEnv):
    """Expose failed power flow as invalid benchmark cost in every boundary."""

    def costs(
        self,
        previous_state,
        actions,
        device_output,
        agent_metrics,
        power_flow_output,
        next_state,
    ):
        costs = super().costs(
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
        )
        return costs.replace(
            raw_global_extra=jnp.where(
                power_flow_output.status.converged,
                costs.raw_global_extra,
                jnp.nan,
            )
        )


class BenchmarkTransDistNetEnv(TransDistNetEnv):
    """Flag a failed solve at either voltage level in the timing diagnostics."""

    def costs(
        self, previous_state, actions, device_output, agent_metrics,
        power_flow_output, next_state,
    ):
        costs = super().costs(
            previous_state, actions, device_output, agent_metrics,
            power_flow_output, next_state,
        )
        return costs.replace(
            raw_global_extra=jnp.where(
                power_flow_output.status.converged, costs.raw_global_extra, jnp.nan
            )
        )


JIT_ENVIRONMENTS = {
    "HEMS": BenchmarkHEMS,
    "DistNetEnv": BenchmarkDistNetEnv,
    "TransDistNetEnv": BenchmarkTransDistNetEnv,
}

# Ten positive-load PQ buses spaced along the case118 bus list.
CONNECTION_BUSES = (2, 14, 23, 41, 50, 60, 83, 95, 106, 118)


def training_config(job):
    """Build the fixed per-environment fleet and policy for every boundary."""
    capacities = (8.0, 9.0, 7.5, 8.5, 10.0)
    powers = (3.5, 4.0, 3.2, 3.7, 4.4)
    agents = [
        dict(
            agent_name=f"battery_{index}",
            devices=[
                dict(
                    type="battery",
                    device_name="battery",
                    capacity=capacities[index % 5],
                    max_power=powers[index % 5],
                    end_soc_target=0.5 * capacities[index % 5],
                ),
                dict(type="demand", device_name="demand", peak_power_kW=4.0),
                dict(type="solar", device_name="solar", peak_power_kW=3.0),
            ],
        )
        for index in range(job["num_agents"])
    ]
    environment = job["environment"]
    options = {"network_seed": 42}
    assignments = {}
    penalties = {"soc_step": 50.0, "soc_end": 50.0}
    if environment == "HEMS":
        penalties["substation"] = 50.0
    else:
        assignments["distribution_demand"] = "shared"
        distribution = dict(
            feeder_base_load_scale=0.2,
            distribution_power_flow="explicit_zbus",
            distribution_linear_solver="native_bicgstab",
            distribution_derivative="implicit",
        )
        if environment == "DistNetEnv":
            penalties["voltage"] = 50.0
            options["environment_parameters"] = EnvironmentParameters(**distribution)
        else:
            assignments["transmission_demand"] = "shared"
            buses = job["connection_buses"]
            count = job["num_agents"] // len(buses)
            penalties.update(
                distribution_voltage=50.0,
                transmission_voltage=50.0,
                transmission_lineflow=50.0,
            )
            options.update(
                environment_parameters=CoupledParameters(
                    **distribution,
                    # Match the 100-agent IEEE123 scale on each distribution grid.
                    capacity_scale=15.0,
                    transmission_linear_solver="native_lu",
                    transmission_line_mva_limit=2500.0,
                ),
                distribution_feeders=tuple(
                    DistributionFeeder(
                        name=f"grid_{bus}",
                        agents=tuple(
                            agent["agent_name"]
                            for agent in agents[index * count : (index + 1) * count]
                        ),
                        transmission_bus=bus,
                        network_name=job["network"],
                    )
                    for index, bus in enumerate(buses)
                ),
                transmission_case=job["transmission_case"],
                transmission_max_iterations=100,
                transmission_tolerance=1e-8,
            )
    return TrainingConfig(
        algorithm=IPPO,
        environment=JIT_ENVIRONMENTS[environment],
        network_name=job["network"],
        data_path="cs1-jit",
        action_type="continuous",
        seed=job["seed"],
        hours=24,
        dt=0.25,
        agent_configs=agents,
        num_parallel_envs=job["num_envs"],
        steps_per_environment_per_update=job["episode_steps"],
        training_updates=job["trainer_updates"],
        hidden_dims=tuple(job["hidden_dims"]),
        activation="tanh",
        initial_log_std=0.0,
        learning_rate=3e-4,
        ppo_epochs=job["ppo_epochs"],
        num_minibatches=1,
        gamma=0.9999,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coefficient=0.002,
        value_loss_coefficient=0.25,
        max_gradient_norm=0.5,
        anneal_learning_rate=False,
        tracking_mode="disabled",
        selection_strategy="final",
        validation_fraction=0.0,
        validation_seeds=(),
        test_fraction=0.25,
        profile_assignments={
            "assignment": {
                "agents": "shared",
                "devices": {"demand": "shared", "solar": "shared"},
                "network": assignments,
            },
            "assignment_seed": 42,
        },
        constraint_penalties=penalties,
        environment_options=options,
    )


def preload_training(runtime, job):
    """Load one complete training sequence, reused by each timing repetition."""
    iterator = runtime.episode_provider.batches(
        split="train",
        batch_size=job["num_envs"],
        seed=job["seed"] + 1000,
        shuffle=True,
        repeat=True,
    )
    batches, episode_ids = [], []
    try:
        for _ in range(job["trainer_updates"]):
            batch = next(iterator)
            batches.append(jax.device_put(batch.profiles))
            episode_ids.append([episode.source_block_id for episode in batch.metadata])
        stacked = jax.tree.map(lambda *updates: jnp.stack(updates), *batches)
        jax.block_until_ready((batches, stacked))
    finally:
        iterator.close()
    return tuple(batches), stacked, episode_ids


def tree_digest(tree):
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(tree):
        array = np.asarray(leaf)
        digest.update(str(array.shape).encode())
        digest.update(str(array.dtype).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def write_progress(path, document):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def compare_learner_states(actual_state, reference_state):
    """Report long-training float differences; RNG/counters must remain exact."""
    comparison = {}
    for name, actual_tree, reference_tree in (
        ("params", actual_state.params, reference_state.params),
        ("opt_state", actual_state.opt_state, reference_state.opt_state),
        (
            "constraint_multipliers",
            actual_state.constraint_multipliers,
            reference_state.constraint_multipliers,
        ),
        ("rng", actual_state.rng, reference_state.rng),
        ("update_count", actual_state.update_count, reference_state.update_count),
    ):
        leaves = []
        for (path, actual), reference in zip(
            jax.tree_util.tree_flatten_with_path(actual_tree)[0],
            jax.tree.leaves(reference_tree),
            strict=True,
        ):
            actual, reference = np.asarray(actual), np.asarray(reference)
            assert np.isfinite(actual).all() and np.isfinite(reference).all()
            if actual.dtype.kind in "biu":
                np.testing.assert_array_equal(actual, reference)
            absolute = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
            leaves.append(
                {
                    "path": str(path),
                    "max_absolute_difference": float(absolute.max(initial=0)),
                    "within_short_regression_tolerance": bool(
                        np.allclose(actual, reference, rtol=3e-5, atol=3e-6)
                    ),
                }
            )
        comparison[name] = {
            "max_absolute_difference": max(
                (leaf["max_absolute_difference"] for leaf in leaves), default=0
            ),
            "within_short_regression_tolerance": all(
                leaf["within_short_regression_tolerance"] for leaf in leaves
            ),
            "leaves": leaves,
        }
    return comparison


def verify_complete_training(
    job,
    learner,
    public_learner,
    initial,
    batches,
    profiles,
    final_state,
    final_metrics,
    profile_digest,
):
    """Certify complete physical work and report comparisons with public IPPO."""
    scientific_job = {
        name: content
        for name, content in job.items()
        if name
        not in {
            "id",
            "boundary",
            "boundary_definition",
            "interaction_host_materialization",
            "repetitions",
            "verification_dir",
        }
    }
    identity = {
        "scientific_job": scientific_job,
        "initial_state_sha256": tree_digest(initial),
        "profiles_sha256": profile_digest,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    directory = Path(job["verification_dir"])
    directory.mkdir(exist_ok=True)
    record_path = directory / f"{digest}.json"
    state_path = directory / f"{digest}.state.msgpack"
    if record_path.exists():
        verification = json.loads(record_path.read_text())
        reference = serialization.from_bytes(final_state, state_path.read_bytes())
    else:
        reference, reference_metrics = initial, []
        for batch in batches:
            reference, metrics = public_learner.update(reference, batch)
            reference_metrics.append(metrics.metric_values)
        jax.block_until_ready((reference, reference_metrics))
        reference_metrics = np.stack(reference_metrics)
        assert np.isfinite(reference_metrics).all()
        diagnostic_state, (diagnostic_metrics, checks) = jax.jit(
            partial(jax.lax.scan, partial(diagnose_update, learner))
        )(initial, profiles)
        jax.block_until_ready((diagnostic_state, diagnostic_metrics, checks))
        assert np.isfinite(np.asarray(diagnostic_metrics.metric_values)).all()
        assert np.all(np.asarray(checks["active_steps"]) == job["episode_steps"])
        assert np.all(np.asarray(checks["converged_steps"]) == job["episode_steps"])
        assert np.all(np.asarray(checks["failed_active_steps"]) == 0)
        verification = {
            "identity": identity,
            "sha256": digest,
            "status": "passed",
            "status_scope": "Complete physical work counts from an independent diagnostic replay; finite-cost markers certify successful active steps in timed runs. Long floatstate equality is not asserted.",
            "counts_by_update_and_environment": jax.tree.map(
                lambda array: np.asarray(array).tolist(), checks
            ),
            "reference_metrics": reference_metrics.tolist(),
            "reference": "Ordinary public IPPO update calls, not the solver-diagnostic program.",
            "diagnostic_state_difference": compare_learner_states(
                diagnostic_state, reference
            ),
            "state_sha256": tree_digest(reference),
            "state_path": str(state_path),
        }
        state_path.write_bytes(serialization.to_bytes(jax.device_get(reference)))
        record_path.write_text(json.dumps(verification, indent=2) + "\n")
    metric_difference = np.asarray(final_metrics) - np.asarray(
        verification["reference_metrics"]
    )
    return {
        "record": str(record_path),
        "identity_sha256": digest,
        "status": "passed",
        "status_scope": "Complete96-step converged physical work, finite states and exact RNG/counters; long-training float equality is reported separately.",
        "state_difference_from_public": compare_learner_states(final_state, reference),
        "max_metric_difference_from_public": float(
            np.abs(metric_difference).max(initial=0)
        ),
        "metrics_within_short_regression_tolerance": bool(
            np.allclose(
                final_metrics, verification["reference_metrics"], rtol=3e-5, atol=3e-6
            )
        ),
    }


def payload_spec(array):
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "bytes": int(np.prod(array.shape)) * np.dtype(array.dtype).itemsize,
    }


def run_worker(job, progress_path):
    progress = {
        "completed_updates": 0,
        "trainer_seconds": [],
        "metrics": [],
        "backend": jax.default_backend(),
        "devices": [str(device) for device in jax.devices()],
    }
    started = time.perf_counter()
    with build_experiment(
        training_config(job), purpose="training", data_path=job["dataset_path"]
    ) as runtime:
        learner = IPPOLearner(runtime.config, runtime.environment)
        initial = learner.initialize(jax.random.PRNGKey(job["seed"]))
        progress["initial_state_sha256"] = tree_digest(initial)
        initial_path = progress_path.with_suffix(".initial.msgpack")
        initial_path.write_bytes(serialization.to_bytes(jax.device_get(initial)))
        progress["initial_state_path"] = str(initial_path)
        if job["environment"] != "HEMS":
            network = runtime.environment.network
            if job["environment"] == "TransDistNetEnv":
                progress["transmission_settings"] = {
                    "case": job["transmission_case"],
                    "connection_buses": list(network.transmission.connection_bus),
                    "agents_per_grid": [len(indices) for indices in network.meter_indices],
                    "linear_solver": "native_lu",
                    "iteration_budget": int(network.transmission_max_iterations),
                    "tolerance": float(network.transmission_tolerance),
                }
                network = network.distributions[0]
            physical_model = network.feeder.pf_model
            progress["solver_settings"] = {
                "iteration_budget": int(physical_model.N_iter),
                "voltage_tolerance_V": float(physical_model.tol_v),
                "current_tolerance_A": float(physical_model.tol_i),
                "impedance_dtype": str(physical_model.Z_jax.dtype),
            }
        batches, stacked_profiles, episode_ids = preload_training(runtime, job)
        progress.update(
            setup_preload_seconds=time.perf_counter() - started,
            profile_sha256=tree_digest(stacked_profiles),
            episode_ids=episode_ids,
            metric_names=list(learner.metric_names),
        )
        interface_started = time.perf_counter()
        _, _, rollout_shape, _ = jax.eval_shape(
            partial(prepare_rollout, learner), initial, batches[0]
        )
        policy_shape = jax.eval_shape(
            partial(evaluate_and_sample_policy, learner), initial.params, rollout_shape
        )

        actions = payload_spec(policy_shape.environment_actions)
        observations = {
            group: payload_spec(array)
            for group, array in policy_shape.observations.items()
        }
        bridge_bytes = actions["bytes"] + sum(
            spec["bytes"] for spec in observations.values()
        )
        has_host_bridge = job["boundary"] == "host_bridge"
        progress["interaction_interface"] = {
            "actions": actions,
            "observations": observations,
            "logical_host_round_trips_per_step": 2 if has_host_bridge else 0,
            "payload_bytes_per_direction_per_step": (
                bridge_bytes if has_host_bridge else 0
            ),
            "payload_bytes_per_direction_per_update": (
                bridge_bytes * job["episode_steps"] if has_host_bridge else 0
            ),
            "byte_scope": "Derived array payload sizes, not measured PCIe bus traffic; protocol overhead and internal device buffers are excluded.",
            "resident_state": "Policy parameters, environment state, learner state and preloaded profiles stay on the selected GPU.",
        }
        progress["interface_shape_seconds"] = time.perf_counter() - interface_started
        prepare_started = time.perf_counter()
        program, durations = compile_boundary(
            learner, job["boundary"], initial, batches[0], job["trainer_updates"]
        )
        progress.update(
            compile_stages_seconds=durations,
            compile_seconds=sum(durations.values()),
            program_preparation_seconds=time.perf_counter() - prepare_started,
        )
        started = time.perf_counter()
        warmed_state, warmed_metrics = program(initial, batches, stacked_profiles)
        jax.block_until_ready((warmed_state, warmed_metrics))
        progress["warmup_seconds"] = time.perf_counter() - started
        if not np.isfinite(np.asarray(warmed_metrics.metric_values)).all():
            raise FloatingPointError("Non-finite discarded warm-up metrics.")
        del warmed_state, warmed_metrics
        write_progress(progress_path, progress)
        repeated_states = []
        for repetition in range(job["repetitions"]):
            started = time.perf_counter()
            state, metrics = program(initial, batches, stacked_profiles)
            jax.block_until_ready((state, metrics))
            elapsed = time.perf_counter() - started
            metric_values = np.asarray(metrics.metric_values)
            if not np.isfinite(metric_values).all():
                raise FloatingPointError(
                    "Non-finite learner metrics invalidate this timing point."
                )
            host_state = jax.device_get(state)
            if not all(
                np.isfinite(np.asarray(leaf)).all()
                for leaf in jax.tree.leaves(host_state)
            ):
                raise FloatingPointError(
                    "Non-finite final learner state invalidates this timing point."
                )
            repeated_states.append(host_state)
            repetition_path = progress_path.with_suffix(f".repeat{repetition}.msgpack")
            repetition_path.write_bytes(serialization.to_bytes(host_state))
            progress.setdefault("repetition_state_paths", []).append(
                str(repetition_path)
            )
            progress["trainer_seconds"].append(elapsed)
            progress["metrics"].append(metric_values.tolist())
            progress["completed_updates"] += job["trainer_updates"]
            write_progress(progress_path, progress)
            print(
                f"{job['id']} trainer repetition {repetition + 1}: {elapsed:.6f}s",
                flush=True,
            )
        progress["final_state_sha256"] = tree_digest(state)
        if not all(
            np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(state)
        ):
            raise FloatingPointError(
                "Non-finite final learner state invalidates this timing point."
            )
        started = time.perf_counter()
        progress["complete_episode_verification"] = verify_complete_training(
            job,
            learner,
            runtime.learner,
            initial,
            batches,
            stacked_profiles,
            state,
            progress["metrics"][-1],
            progress["profile_sha256"],
        )
        progress["verification_seconds"] = time.perf_counter() - started
        progress["identical_program_replay_differences"] = [
            compare_learner_states(repeated, repeated_states[0])
            for repeated in repeated_states[1:]
        ]
        state_path = progress_path.with_suffix(".state.msgpack")
        state_path.write_bytes(serialization.to_bytes(jax.device_get(state)))
        progress.update(
            status="completed",
            jax_x64=bool(jax.config.jax_enable_x64),
            final_state_path=str(state_path),
        )
        write_progress(progress_path, progress)


BOUNDARIES = ("host_bridge", "split_device", "step", "rollout", "update", "trainer")

BOUNDARY_DEFINITIONS = {
    "host_bridge": "Separate GPU policy/sampling and environment programs; actions and next observations each round-trip through host every step.",
    "split_device": "Separate GPU policy/sampling and environment programs; Python controls the rollout while all interaction arrays stay on GPU.",
    "step": "Policy evaluation, sampling and environment transition in one compiled GPU step; Python rollout loop.",
    "rollout": "One compiled reset and temporal rollout; separate compiled learning.",
    "update": "One compiled complete rollout and learner update.",
    "trainer": "One compiled scan of the complete numerical trainer.",
}


def jit_jobs(parameters, dataset_path):
    jobs = []
    for environment in parameters.jit_envs:
        environment_index = tuple(JIT_ENVIRONMENTS).index(environment)
        has_grid = environment != "HEMS"
        network = parameters.jit_network if has_grid else "hems"
        agents = parameters.jit_distnet_agents if has_grid else parameters.jit_agents
        coupled = environment == "TransDistNetEnv"
        if coupled:
            agents *= len(CONNECTION_BUSES)
        batches = parameters.jit_batches
        if batches is None:
            batches = (240, 10, 60, 120) if coupled else (10, 60, 120, 240, 480)
        for batch_index, batch in enumerate(batches):
            for seed_index, seed in enumerate(parameters.jit_seeds):
                # Rotate execution order to avoid always measuring a boundary first.
                shift = (environment_index + batch_index + seed_index) % len(BOUNDARIES)
                order = BOUNDARIES[shift:] + BOUNDARIES[:shift]
                for boundary in order:
                    jobs.append(
                        {
                            "id": f"{environment}_{network}_n{agents}_b{batch}_s{seed}_{boundary}",
                            "experiment": "cs1_jit_boundaries",
                            "environment": environment,
                            "network": network,
                            "transmission_case": "case118" if coupled else None,
                            "connection_buses": CONNECTION_BUSES if coupled else None,
                            "boundary": boundary,
                            "num_agents": agents,
                            "num_envs": batch,
                            "seed": seed,
                            "episode_steps": 96,
                            "trainer_updates": parameters.jit_updates,
                            "repetitions": parameters.jit_repetitions,
                            "hidden_dims": list(parameters.jit_hidden_dims),
                            "ppo_epochs": parameters.jit_ppo_epochs,
                            "action_type": "continuous",
                            "algorithm": "IPPO",
                            "activation": "tanh",
                            "dataset_path": str(dataset_path),
                            "training_profile_seed": seed + 1000,
                            "network_seed": 42,
                            "assignment_seed": 42,
                            "initial_state_reused_each_repetition": True,
                            "preloaded_training_sequence_reused_each_repetition": True,
                            "benchmark_solver_failure_cost_sentinel": True,
                            "boundary_definition": BOUNDARY_DEFINITIONS[boundary],
                            "interaction_host_materialization": boundary
                            == "host_bridge",
                            "distribution_power_flow": (
                                "explicit_zbus" if has_grid else None
                            ),
                            "linear_solver": "native_bicgstab" if has_grid else None,
                            "timing": "Synchronized complete numerical trainer divided by its complete updates. Profile loading/transfers, compilation, warm-up and evaluation are excluded; host_bridge action/observation transfers and synchronization are included.",
                        }
                    )
    return jobs


def jit_record(job, progress, elapsed, return_code, timed_out):
    completed = progress.get("completed_updates", 0)
    times = progress.get("trainer_seconds", [])
    requested = job["trainer_updates"] * job["repetitions"]
    status = (
        "completed"
        if return_code == 0 and completed == requested and not timed_out
        else "timeout" if timed_out else "failed"
    )
    verified = (
        progress.get("complete_episode_verification", {}).get("status") == "passed"
    )
    mean_seconds = (
        sum(times) / completed
        if completed and verified and status != "failed"
        else None
    )
    return {
        **job,
        "status": status,
        "return_code": return_code,
        "process_seconds": elapsed,
        "completed_updates": completed,
        "completed_transitions": completed * job["num_envs"] * job["episode_steps"],
        "mean_update_seconds": mean_seconds,
        "env_transitions_per_second": (
            job["num_envs"] * job["episode_steps"] / mean_seconds
            if mean_seconds
            else None
        ),
        "update_seconds_samples": [
            seconds / job["trainer_updates"] for seconds in times
        ],
        "compile_seconds": progress.get("compile_seconds"),
        "warmup_seconds": progress.get("warmup_seconds"),
        "progress": progress,
    }


def prepare_coupled_profiles(dataset):
    """Use the distribution demand multiplier for both grids in the input copy."""
    from sageflex.data.verification import verify_data_package

    manifest = json.loads((dataset / "manifest.json").read_text())
    if "transmission_demand" in manifest["groups"]:
        return
    distribution = manifest["groups"]["distribution_demand"]
    shutil.copyfile(dataset / distribution["file"], dataset / "transmission_demand.csv")
    manifest["groups"]["transmission_demand"] = dict(
        distribution, file="transmission_demand.csv"
    )
    plan = json.loads((dataset / "data-plan.json").read_text())
    plan["groups"]["transmission_demand"] = plan["groups"]["distribution_demand"]
    for name, document in (("manifest", manifest), ("data-plan", plan)):
        (dataset / f"{name}.json").write_text(json.dumps(document, indent=2) + "\n")
    verify_data_package(dataset, print_fn=lambda message: None)


def run_experiments(parameters):
    output = Path(parameters.output_dir).resolve()
    output.mkdir(parents=True)
    dataset = output / "inputs"
    shutil.copytree(Path(parameters.jit_dataset).resolve(), dataset)
    if "TransDistNetEnv" in parameters.jit_envs:
        prepare_coupled_profiles(dataset)
    inputs = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(dataset.iterdir())
        if path.is_file()
    }
    source = output / "source"
    hashes, digest = capture_source(source)
    metadata = {
        "experiment": "cs1_jit_boundaries",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": digest,
        "files": hashes,
        "input_files": inputs,
        "hardware": hardware_metadata(),
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ),
        "paper_sha256": hashlib.sha256(
            (ROOT / "sageflex-paper/main.tex").read_bytes()
        ).hexdigest(),
        "measurement_protocol": {
            "boundaries": list(BOUNDARIES),
            "steady_timing": "Full numerical trainer wall time / trainer_updates",
            "boundary_definitions": BOUNDARY_DEFINITIONS,
            "compilation": "Sum of explicit outer program lower().compile() calls; traced-shape preparation is separate.",
            "warmup": "One discarded complete numerical trainer before measured repetitions.",
            "repetitions": "Replay the identical full training sequence from the identical initial learner state; never retain warm-up learning.",
            "synchronization": "Complete final learner state and every update metric, once at each full trainer boundary.",
            "inputs": "Identical training-only complete episodes preloaded and transferred before timing in every mode.",
            "interaction_transfers": "Only host_bridge transfers action and observation payloads GPU-to-host-to-GPU each step. Split_device returns control to Python without materializing those arrays on host. Parameters, environment state and learner calculations remain on GPU in both controls.",
            "inner_kernels": "Existing environment/physics/GAE/loss/Adam kernels retained; only outer boundary differs.",
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    records = []
    for job in jit_jobs(parameters, dataset):
        job.update(source_sha256=digest, verification_dir=str(output / "verification"))
        job_path = output / f"{job['id']}.job.json"
        job_path.write_text(json.dumps(job, indent=2) + "\n")
        environment = {
            **os.environ,
            "JAX_PLATFORMS": parameters.jax_platform,
            "PYTHONPATH": os.pathsep.join((str(source / "src"), str(source))),
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "XDG_CACHE_HOME": str(output / "cache"),
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "JAX_ENABLE_COMPILATION_CACHE": "false",
        }
        command = [
            sys.executable,
            str(source / "benchmarks/case_study_1/compilation.py"),
            str(job_path),
        ]
        print(f"Running {job['id']}", flush=True)
        started = time.perf_counter()
        timed_out = False
        with (output / f"{job['id']}.log").open("w") as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                return_code = process.wait(timeout=parameters.jit_timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGTERM)
                return_code = process.wait()
        progress_path = job_path.with_suffix(".progress.json")
        progress = (
            json.loads(progress_path.read_text()) if progress_path.exists() else {}
        )
        record = jit_record(
            job, progress, time.perf_counter() - started, return_code, timed_out
        )
        record.update(source_sha256=digest, command=command)
        (output / f"{job['id']}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        records.append(record)
        (output / "results.json").write_text(
            json.dumps(records, indent=2, allow_nan=False) + "\n"
        )
        print(
            f"  {record['status']}: {record['completed_updates']} updates, {record['mean_update_seconds']} s/update",
            flush=True,
        )
    columns = [
        "id",
        "environment",
        "network",
        "transmission_case",
        "boundary",
        "num_agents",
        "num_envs",
        "seed",
        "status",
        "completed_updates",
        "mean_update_seconds",
        "env_transitions_per_second",
        "compile_seconds",
    ]
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    metadata["working_source_changed_during_run"] = source_hashes() != hashes
    metadata["changed_working_files"] = [
        name for name, sha in source_hashes().items() if sha != hashes.get(name)
    ]
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return records


COLOURS = {
    "host_bridge": "#9b5265",
    "split_device": "#7c6b98",
    "step": "#8295a5",
    "rollout": "#b18462",
    "update": "#32688e",
    "trainer": "#438575",
}

LABELS = {
    "host_bridge": "Host bridge",
    "split_device": "Split GPU",
    "step": "Step JIT",
    "rollout": "Rollout JIT",
    "update": "Update JIT",
    "trainer": "Trainer JIT",
}

MARKERS = {
    "host_bridge": "p",
    "split_device": "v",
    "step": "o",
    "rollout": "s",
    "update": "^",
    "trainer": "D",
}

LINE_STYLES = {
    "host_bridge": "-.",
    "split_device": "--",
    "step": "-",
    "rollout": "--",
    "update": ":",
    "trainer": "-",
}


def seed_statistics(records, environment, boundary, metric):
    """Average timing repeats inside each seed before summarising three seeds."""
    points = defaultdict(list)
    expected_seeds = {
        record["seed"]
        for record in records
        if record["environment"] == environment and record["boundary"] == boundary
    }
    for record in records:
        if (
            record["environment"] == environment
            and record["boundary"] == boundary
            and record["status"] == "completed"
            and record[metric] is not None
        ):
            points[record["num_envs"]].append(record[metric])
    return [
        (
            batch,
            float(np.mean(samples)),
            float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.0,
        )
        for batch, samples in sorted(points.items())
        if len(samples) == len(expected_seeds)
    ]


def plot_jit_boundaries(records, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    from benchmarks.paper_style import STYLE, save_figure

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    observed = {record["environment"] for record in records}
    environments = [name for name in JIT_ENVIRONMENTS if name in observed]
    columns = len(environments)
    width = max(5.5, 2.25 * columns)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            1, columns, figsize=(width, 2.25), layout="constrained", squeeze=False
        )
        axes = axes[0]
        for column, environment in enumerate(environments):
            selected = [
                record for record in records if record["environment"] == environment
            ]
            batches = sorted({record["num_envs"] for record in selected})
            axis = axes[column]
            for boundary in BOUNDARIES:
                points = seed_statistics(
                    records, environment, boundary, "env_transitions_per_second"
                )
                if not points:
                    continue
                batch, means, deviations = map(np.asarray, zip(*points, strict=True))
                axis.plot(
                    batch,
                    means,
                    marker=MARKERS[boundary],
                    linestyle=LINE_STYLES[boundary],
                    markersize=3.5,
                    markerfacecolor=(
                        "none"
                        if boundary in ("split_device", "rollout", "update")
                        else COLOURS[boundary]
                    ),
                    zorder={
                        "host_bridge": 2,
                        "split_device": 3,
                        "step": 4,
                        "rollout": 7,
                        "update": 6,
                        "trainer": 5,
                    }[boundary],
                    color=COLOURS[boundary],
                    label=LABELS[boundary],
                )
                axis.fill_between(
                    batch,
                    np.maximum(means - deviations, np.finfo(float).tiny),
                    means + deviations,
                    color=COLOURS[boundary],
                    alpha=0.12,
                    linewidth=0,
                )
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xticks(batches, [str(batch) for batch in batches])
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.set_xlim(min(batches) / 1.1, max(batches) * 1.1)
            axis.set_xlabel("Number of parallel envs")
            axis.set_ylabel("Env steps / s")
            axis.text(
                0.0,
                1.04,
                f"({chr(97+column)})",
                transform=axis.transAxes,
                fontweight="bold",
            )
            axis.set_title(environment)
            axis.tick_params(direction="out", length=3)
            incomplete = sorted(
                {
                    record["num_envs"]
                    for record in selected
                    if record["status"] != "completed"
                }
            )
            if incomplete:
                axis.text(
                    0.97,
                    0.04,
                    "Incomplete B=" + ",".join(map(str, incomplete)),
                    transform=axis.transAxes,
                    ha="right",
                    fontsize=6,
                )
        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=6,
            frameon=False,
            columnspacing=0.9,
            handlelength=1.6,
            handletextpad=0.4,
        )
        save_figure(figure, output, "jit_boundaries")
        compilation, panels = plt.subplots(
            1, columns, figsize=(width, 2.1), layout="constrained", squeeze=False
        )
        panels = panels[0]
        for column, environment in enumerate(environments):
            for boundary in BOUNDARIES:
                points = seed_statistics(
                    records, environment, boundary, "compile_seconds"
                )
                if not points:
                    continue
                batch, means, deviations = map(np.asarray, zip(*points, strict=True))
                panels[column].errorbar(
                    batch,
                    means,
                    yerr=deviations,
                    fmt=MARKERS[boundary],
                    linestyle=LINE_STYLES[boundary],
                    markersize=3.5,
                    markerfacecolor=(
                        "none"
                        if boundary in ("split_device", "rollout", "update")
                        else COLOURS[boundary]
                    ),
                    color=COLOURS[boundary],
                    linewidth=1.1,
                    capsize=1.5,
                )
            panels[column].set_xscale("log")
            batches = sorted(
                {
                    record["num_envs"]
                    for record in records
                    if record["environment"] == environment
                }
            )
            panels[column].set_xticks(batches, [str(batch) for batch in batches])
            panels[column].xaxis.set_minor_formatter(NullFormatter())
            panels[column].set_xlim(min(batches) / 1.1, max(batches) * 1.1)
            panels[column].set_xlabel("Number of parallel envs")
            panels[column].set_ylabel("JAX lower + compile time (s)")
            panels[column].set_title(environment)
            panels[column].text(
                0.0,
                1.04,
                f"({chr(97+column)})",
                transform=panels[column].transAxes,
                fontweight="bold",
            )
        compilation.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=6,
            frameon=False,
            columnspacing=0.9,
            handlelength=1.6,
            handletextpad=0.4,
        )
        save_figure(compilation, output, "jit_compilation")
    return figure, compilation


if __name__ == "__main__":
    job_path = Path(sys.argv[1])
    run_worker(json.loads(job_path.read_text()), job_path.with_suffix(".progress.json"))
