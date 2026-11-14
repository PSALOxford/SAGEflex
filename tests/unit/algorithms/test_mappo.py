from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.mappo import MAPPOPolicy, build_critic_inputs
from sageflex.algorithms.primal_dual import (
    resolve_constraint_schedule,
    update_multipliers,
)
from sageflex.agents.batching import ExecutionGroup


def _group(
    key: str,
    agent_name: str,
    agent_index: int,
    observation_dim: int,
) -> ExecutionGroup:
    return ExecutionGroup(
        key=key,
        agent_names=(agent_name,),
        agent_indices=(agent_index,),
        parameter_set_indices=(0,),
        num_parameter_sets=1,
        observation_dim=observation_dim,
        action_dim=1,
        action_cardinalities=(),
    )


def test_mappo_builds_the_two_documented_critic_inputs() -> None:
    observations = {
        "g0": jnp.asarray([[1.0, 2.0]], dtype=jnp.float32),
        "g1": jnp.asarray([[3.0, 4.0, 5.0]], dtype=jnp.float32),
    }
    global_state = jnp.asarray([10.0, 20.0], dtype=jnp.float32)
    groups = (_group("g0", "a", 0, 2), _group("g1", "b", 1, 3))
    joint_observation = jnp.asarray([1, 2, 3, 4, 5], dtype=jnp.float32)

    joint = build_critic_inputs(
        observations,
        global_state,
        joint_observation,
        groups,
        "joint_obs_plus_local",
    )
    state = build_critic_inputs(
        observations,
        global_state,
        joint_observation,
        groups,
        "global_state_plus_local",
    )

    np.testing.assert_array_equal(joint["g0"][0], [1, 2, 3, 4, 5, 1, 2])
    np.testing.assert_array_equal(state["g1"][0], [10, 20, 3, 4, 5])


def test_mappo_actor_uses_only_local_observation() -> None:
    network = MAPPOPolicy(action_dim=1, hidden_dims=(4, 4))
    actor_obs = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    critic_obs = jnp.arange(5, dtype=jnp.float32)
    params = network.init(jax.random.PRNGKey(0), actor_obs, critic_obs)

    action_a = network.apply(params, actor_obs, critic_obs)[0]
    action_b = network.apply(params, actor_obs, -critic_obs)[0]

    np.testing.assert_array_equal(action_a, action_b)


def test_primal_dual_projection_runs_only_at_its_cadence() -> None:
    config = SimpleNamespace(
        constraint_mode="hard",
        dual_updates=2,
        policy_updates_per_dual_update=3,
        dual_learning_rates={"voltage": 2.0},
    )
    schedule = resolve_constraint_schedule(config, ("voltage",))
    multipliers = jnp.asarray([1.0], dtype=jnp.float32)
    violations = jnp.asarray([0.25], dtype=jnp.float32)

    unchanged = update_multipliers(schedule, multipliers, violations, jnp.asarray(2))
    updated = update_multipliers(schedule, multipliers, violations, jnp.asarray(3))

    np.testing.assert_array_equal(unchanged, [1.0])
    np.testing.assert_array_equal(updated, [1.5])
