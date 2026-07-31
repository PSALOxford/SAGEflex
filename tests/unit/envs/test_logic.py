"""Tests for statically composed user-defined environment logic."""

import importlib
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sageflex.envs as envs
from sageflex.envs.logic import (
    DEFAULT_ENV_LOGIC,
    AccountingOutput,
    EnvLogic,
    TelemetryField,
)
from sageflex.envs.hems import HEMS
from sageflex.jaxmarl_util.spaces import Box
from sageflex.utils.evaluate_stateful_episodes import (
    run_chronological_carry_evaluation,
    run_independent_evaluation,
)

from .test_env_base import (
    _ArrayEpisodeProvider,
    _battery_cfg,
    _episode_step,
    _params,
    _provider_for,
)


def test_env_logic_has_no_legacy_public_alias_or_module():
    assert envs.EnvLogic is EnvLogic
    assert envs.DEFAULT_ENV_LOGIC is DEFAULT_ENV_LOGIC
    assert not hasattr(envs, "EnvironmentDefinition")
    assert not hasattr(envs, "DEFAULT_ENVIRONMENT_DEFINITION")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("sageflex.envs.environment_definition")


def _init_user_state(env, key, state):
    del key, state
    return {
        "action_sum": jnp.zeros((env.num_agents,), dtype=jnp.float32),
        "step_count": jnp.asarray(0, dtype=jnp.int32),
    }


def _update_user_state(env, key, previous_state, actions, provisional_next_state):
    del key, provisional_next_state
    action_sum = jnp.stack(
        [jnp.sum(actions[agent], dtype=jnp.float32) for agent in env.agents]
    )
    return {
        "action_sum": previous_state.user_state["action_sum"] + action_sum,
        "step_count": previous_state.user_state["step_count"] + 1,
    }


def _quarter_scale_actions(env, actions):
    return env.standard_map_actions(actions) * jnp.asarray(0.25, dtype=jnp.float32)


def _observation_with_action_sum(env, state, voltage_observation):
    standard = env.standard_observation(state, voltage_observation)
    return {
        agent: jnp.concatenate(
            [
                standard[agent],
                state.user_state["action_sum"][agent_idx : agent_idx + 1],
            ]
        ).astype(jnp.float32)
        for agent_idx, agent in enumerate(env.agents)
    }


def _accounting_with_user_reward(
    env,
    previous_state,
    actions,
    device_step,
    agent_metrics,
    network_step,
    next_state,
) -> AccountingOutput:
    standard = env.standard_accounting(
        previous_state,
        actions,
        device_step,
        agent_metrics,
        network_step,
        next_state,
    )
    rewards = (
        next_state.user_state["action_sum"]
        + jnp.asarray(10.0, dtype=jnp.float32)
    )
    return standard._replace(rewards=rewards.astype(jnp.float32))


def _terminate_after_two_user_steps(env, previous_state, next_state, accounting):
    del env, previous_state, accounting
    return next_state.user_state["step_count"] >= 2


def _telemetry_schema_with_action_sum(env):
    return (
        *env.standard_telemetry_schema(),
        TelemetryField("user_action_sum", ("agent",), "normalised"),
    )


def _telemetry_with_action_sum(env, transition):
    return {
        **env.standard_telemetry(transition),
        "user_action_sum": transition.next_state.user_state["action_sum"],
    }


CUSTOM_LOGIC = replace(
    DEFAULT_ENV_LOGIC,
    init_user_state=_init_user_state,
    update_user_state=_update_user_state,
    map_actions=_quarter_scale_actions,
    observation=_observation_with_action_sum,
    accounting=_accounting_with_user_reward,
    termination=_terminate_after_two_user_steps,
    telemetry_schema=_telemetry_schema_with_action_sum,
    telemetry=_telemetry_with_action_sum,
)


def _custom_env(env_logic=CUSTOM_LOGIC) -> HEMS:
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery_cfg(device_name="battery")],
        }
    ]
    return HEMS(
        agent_configs=configs,
        hours=4,
        dt=1.0,
        env_params=_params(),
        episode_provider=_provider_for(configs, episode_length=4),
        env_logic=env_logic,
    )


class _NoGlobalConstraintHEMS(HEMS):
    def _configure_global_constraint_interface(self):
        self.global_constraint_names = []
        self.global_constraint_original_names = {}

    def _step_network(self, state, device_step, agent_metrics):
        result = super()._step_network(state, device_step, agent_metrics)
        return result._replace(
            normalised_constraints={},
            raw_constraints={},
            normalised_constraint_margins={},
            raw_constraint_margins={},
            constraint_applicability={},
        )


class _EvaluationEpisodeProvider(_ArrayEpisodeProvider):
    """Expose complete episodes and explicit source IDs for evaluation."""

    def __init__(
        self,
        *,
        num_agents: int,
        num_devices: int,
        episode_length: int,
        device_types: tuple[str, ...] | None = None,
        split_episode_count: int = 3,
        source_episode_ids: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(
            num_agents=num_agents,
            num_devices=num_devices,
            episode_length=episode_length,
            device_types=device_types,
            split_episode_count=split_episode_count,
        )
        if source_episode_ids is None:
            source_episode_ids = tuple(range(split_episode_count))
        if len(source_episode_ids) != split_episode_count:
            raise ValueError(
                "source_episode_ids must contain one ID per split episode."
            )
        self._source_episode_ids = tuple(
            int(value) for value in source_episode_ids
        )

    def get_episode(self, split_index: int, split: str = "test"):
        self._validate_split(split)
        if not 0 <= split_index < self.split_episode_count:
            raise IndexError(split_index)
        return jax.tree.map(lambda values: values[0], self._batch)

    def get_split_episode_ids(self, split: str = "train") -> tuple[int, ...]:
        self._validate_split(split)
        return self._source_episode_ids


def _battery_evaluation_env(source_episode_ids: tuple[int, ...]) -> HEMS:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                _battery_cfg(
                    capacity=10.0,
                    end_soc_target=0.0,
                    max_power=1.0,
                    device_name="battery",
                )
            ],
        }
    ]
    provider = _EvaluationEpisodeProvider(
        num_agents=1,
        num_devices=1,
        episode_length=1,
        device_types=("battery",),
        split_episode_count=len(source_episode_ids),
        source_episode_ids=source_episode_ids,
    )
    provider.agent_signature = ("home",)
    provider.device_signature = (("home", "battery", "battery", 1.0),)
    return HEMS(
        agent_configs=configs,
        hours=1,
        dt=1.0,
        env_params=_params(),
        episode_provider=provider,
    )


def _full_charge_action(observations, state, key):
    del observations, state
    return {"home": jnp.ones((1,), dtype=jnp.float32)}, key


def _two_component_action_spaces(env):
    return {agent: Box(-1.0, 1.0, (2,)) for agent in env.agents}


def _difference_action_mapping(env, actions):
    command = actions[env.agents[0]][0] - actions[env.agents[0]][1]
    return jnp.zeros((env.num_devices, 1), dtype=jnp.float32).at[
        env.controllable_indices, 0
    ].set(command)


def test_components_compose_under_reset_step_and_telemetry_jit():
    env = _custom_env()
    first_episode_step = _episode_step(env.episode_provider, 0)
    next_episode_step = _episode_step(env.episode_provider, 1)
    observations, state = env.reset(jax.random.PRNGKey(0), first_episode_step)

    assert observations["home"].shape == (9,)
    assert observations["home"].dtype == jnp.float32
    assert float(observations["home"][-1]) == 0.0
    assert state.user_state["action_sum"].shape == (1,)
    assert state.user_state["action_sum"].dtype == jnp.float32
    assert state.user_state["step_count"].shape == ()
    assert state.user_state["step_count"].dtype == jnp.int32

    actions = {"home": jnp.asarray([0.8], dtype=jnp.float32)}
    mapped_actions = env._agent_actions_to_device_actions(actions)
    np.testing.assert_allclose(
        mapped_actions,
        np.asarray([[0.2]], dtype=np.float32),
    )

    (
        next_observations,
        next_state,
        rewards,
        dones,
        _,
        telemetry,
    ) = env.step_with_telemetry(
        jax.random.PRNGKey(1),
        state,
        actions,
        next_episode_step,
    )

    assert jax.tree_util.tree_structure(next_state.user_state) == (
        jax.tree_util.tree_structure(state.user_state)
    )
    np.testing.assert_allclose(next_state.user_state["action_sum"], [0.8])
    assert int(next_state.user_state["step_count"]) == 1
    assert next_observations["home"].shape == (9,)
    assert float(next_observations["home"][-1]) == np.float32(0.8)
    assert float(rewards["home"]) == np.float32(10.8)
    assert not bool(dones["__all__"])
    np.testing.assert_allclose(telemetry["user_action_sum"], [0.8])
    assert telemetry["user_action_sum"].shape == (1,)
    assert telemetry["user_action_sum"].dtype == jnp.float32


def test_user_state_and_custom_components_keep_fixed_structure_in_scan():
    env = _custom_env()
    observations, state = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    del observations
    actions = {"home": jnp.asarray([0.5], dtype=jnp.float32)}
    episode_steps = jax.tree.map(
        lambda *leaves: jnp.stack(leaves),
        _episode_step(env.episode_provider, 1),
        _episode_step(env.episode_provider, 2),
    )
    keys = jax.random.split(jax.random.PRNGKey(2), 2)

    def scan_step(current_state, inputs):
        key, episode_step = inputs
        observation, next_state, rewards, dones, _ = env.step_env(
            key,
            current_state,
            actions,
            episode_step,
        )
        outputs = (
            observation["home"],
            rewards["home"],
            dones["__all__"],
        )
        return next_state, outputs

    final_state, (observation_history, reward_history, done_history) = jax.jit(
        lambda initial_state: jax.lax.scan(
            scan_step,
            initial_state,
            (keys, episode_steps),
        )
    )(state)

    assert jax.tree_util.tree_structure(final_state.user_state) == (
        jax.tree_util.tree_structure(state.user_state)
    )
    np.testing.assert_allclose(final_state.user_state["action_sum"], [1.0])
    assert int(final_state.user_state["step_count"]) == 2
    assert observation_history.shape == (2, 9)
    np.testing.assert_allclose(observation_history[:, -1], [0.5, 1.0])
    np.testing.assert_allclose(reward_history, [10.5, 11.0])
    np.testing.assert_array_equal(done_history, [False, True])


def test_action_space_and_mapping_define_the_agent_policy_boundary():
    logic = replace(
        DEFAULT_ENV_LOGIC,
        action_spaces=_two_component_action_spaces,
        map_actions=_difference_action_mapping,
    )
    env = _custom_env(logic)

    assert env.action_space("home").shape == (2,)
    mapped = env._agent_actions_to_device_actions(
        {"home": jnp.asarray([0.75, 0.25], dtype=jnp.float32)}
    )
    np.testing.assert_allclose(mapped, np.asarray([[0.5]], dtype=np.float32))


def test_custom_components_vectorise_over_parallel_environments():
    env = _custom_env()
    initial_step = _episode_step(env.episode_provider, 0)
    next_step = _episode_step(env.episode_provider, 1)
    batch_size = 2
    initial_steps = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (batch_size, *value.shape)),
        initial_step,
    )
    next_steps = jax.tree.map(
        lambda value: jnp.broadcast_to(value, (batch_size, *value.shape)),
        next_step,
    )
    keys = jax.random.split(jax.random.PRNGKey(5), batch_size)
    observations, states = jax.vmap(env.reset)(keys, initial_steps)
    actions = {
        "home": jnp.asarray([[0.25], [0.75]], dtype=jnp.float32),
    }

    _, next_states, rewards, _, _ = jax.vmap(env.step_env)(
        keys,
        states,
        actions,
        next_steps,
    )

    assert observations["home"].shape == (batch_size, 9)
    np.testing.assert_allclose(
        next_states.user_state["action_sum"],
        np.asarray([[0.25], [0.75]], dtype=np.float32),
    )
    np.testing.assert_allclose(rewards["home"], [10.25, 10.75])


def test_independent_evaluation_supports_zero_global_constraints():
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery_cfg(device_name="battery")],
        }
    ]
    provider = _EvaluationEpisodeProvider(
        num_agents=1,
        num_devices=1,
        episode_length=4,
        device_types=("battery",),
        split_episode_count=1,
    )
    provider.agent_signature = ("home",)
    provider.device_signature = (("home", "battery", "battery", 1.0),)
    env = _NoGlobalConstraintHEMS(
        agent_configs=configs,
        hours=4,
        dt=1.0,
        env_params=_params(),
        episode_provider=provider,
    )

    def zero_action(observations, state, key):
        del observations, state
        return {"home": jnp.zeros((1,), dtype=jnp.float32)}, key

    result = run_independent_evaluation(
        env,
        zero_action,
        jax.random.PRNGKey(7),
        num_days=1,
        init_state_arrays=(
            jnp.zeros((1,), dtype=jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
        ),
    )

    assert result["global_constraint_name"] == ""
    assert result["summary_metrics"]["global_step_violation_frequency"] == 0.0
    assert result["daily_terminal_vio"].shape == (1, 1)
    assert result["terminal_constraint_names"] == ("soc_end",)
    np.testing.assert_allclose(result["daily_terminal_vio"], [[5.0]])
    assert result["daily_metrics_df"]["daily_soc_end_vio"].iloc[0] == 5.0
    assert result["summary_metrics"]["soc_end_violation_frequency"] == 1.0


def test_independent_evaluation_does_not_count_absent_terminal_events():
    configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "gen",
                    "device_name": "generator",
                    "p_min": 0.0,
                    "p_max": 5.0,
                },
                {
                    "type": "demand",
                    "device_name": "demand",
                    "peak_power_kW": 1.0,
                },
            ],
        }
    ]
    provider = _EvaluationEpisodeProvider(
        num_agents=1,
        num_devices=2,
        episode_length=4,
        device_types=("gen", "demand"),
        split_episode_count=1,
    )
    provider.agent_signature = ("home",)
    provider.device_signature = (
        ("home", "generator", "gen", 1.0),
        ("home", "demand", "demand", 1.0),
    )
    env = HEMS(
        agent_configs=configs,
        hours=4,
        dt=1.0,
        env_params=_params(substation_cap=0.0, substation_cap_reverse=0.0),
        episode_provider=provider,
    )

    def zero_action(observations, state, key):
        del observations, state
        return {"home": jnp.zeros((1,), dtype=jnp.float32)}, key

    result = run_independent_evaluation(
        env,
        zero_action,
        jax.random.PRNGKey(8),
        num_days=1,
    )

    assert result["terminal_constraint_names"] == ()
    assert result["daily_terminal_vio"].shape == (1, 0)
    assert result["summary_metrics"]["global_step_violation_frequency"] == 1.0
    assert result["summary_metrics"]["overall_violation_frequency"] == 1.0


def test_evaluation_reset_policy_and_source_episode_ids_are_explicit():
    env = _battery_evaluation_env((4, 5))
    # Physical-state arrays are float32 (D,), in env.physical_state_fields order.
    init_state_arrays = tuple(
        jnp.zeros((env.num_devices,), dtype=jnp.float32)
        for _ in env.physical_state_fields
    )

    independent = run_independent_evaluation(
        env,
        _full_charge_action,
        jax.random.PRNGKey(9),
        num_days=2,
        init_state_arrays=init_state_arrays,
    )
    chronological = run_chronological_carry_evaluation(
        env,
        _full_charge_action,
        jax.random.PRNGKey(9),
        num_days=2,
        init_state_arrays=init_state_arrays,
    )

    assert independent["evaluation_mode"] == "independent"
    assert chronological["evaluation_mode"] == "chronological_carry"
    np.testing.assert_allclose(
        independent["end_soc"][:, 0],
        np.repeat(independent["end_soc"][0, 0], 2),
    )
    assert chronological["end_soc"][1, 0] > chronological["end_soc"][0, 0]
    np.testing.assert_array_equal(independent["source_episode_ids"], [4, 5])
    np.testing.assert_array_equal(
        independent["daily_metrics_df"]["source_episode_id"],
        [4, 5],
    )
    np.testing.assert_array_equal(
        independent["daily_metrics_df"]["data_idx"],
        [0, 1],
    )


def test_chronological_carry_rejects_nonconsecutive_source_episodes():
    env = _battery_evaluation_env((4, 6))

    with pytest.raises(ValueError, match="consecutive and strictly increasing"):
        run_chronological_carry_evaluation(
            env,
            _full_charge_action,
            jax.random.PRNGKey(10),
            num_days=2,
        )


def test_evaluation_rejects_selection_past_split_end():
    env = _battery_evaluation_env((4, 5))

    with pytest.raises(ValueError, match="contains 2 episodes"):
        run_independent_evaluation(
            env,
            _full_charge_action,
            jax.random.PRNGKey(11),
            num_days=2,
            start_day=1,
        )


def test_full_transition_uses_an_opaque_telemetry_context():
    def transition(env, key, state, actions, next_episode_step):
        standard = env.standard_transition(
            key, state, actions, next_episode_step
        )
        return standard._replace(
            telemetry_context={"step": standard.next_state.t}
        )

    def telemetry_schema(env):
        del env
        return (TelemetryField("custom_step", (), "step"),)

    def telemetry(env, transition_output):
        del env
        return {
            "custom_step": jnp.asarray(
                transition_output.telemetry_context["step"],
                dtype=jnp.float32,
            )
        }

    logic = replace(
        DEFAULT_ENV_LOGIC,
        transition=transition,
        telemetry_schema=telemetry_schema,
        telemetry=telemetry,
    )
    env = _custom_env(logic)
    initial_step = _episode_step(env.episode_provider, 0)
    next_step = _episode_step(env.episode_provider, 1)
    _, state = env.reset(jax.random.PRNGKey(0), initial_step)

    *_, telemetry_output = env.step_with_telemetry(
        jax.random.PRNGKey(1),
        state,
        {"home": jnp.zeros((1,), dtype=jnp.float32)},
        next_step,
    )

    assert float(telemetry_output["custom_step"]) == 1.0
