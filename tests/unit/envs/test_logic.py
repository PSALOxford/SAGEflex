"""Tests for statically composed user-defined environment logic."""

import importlib
from dataclasses import replace

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sageflex.envs as envs
from sageflex.data.profile_schema import resolve_profile_plan
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.env_blocks import BlockBattery
from sageflex.envs.tools.logic import (
    DEFAULT_ENV_LOGIC,
    AccountingOutput,
    EnvLogic,
    TelemetryField,
)
from sageflex.envs.hems import HEMS
from sageflex.jaxmarl_util.spaces import Box
from sageflex.viz.rollouts import collect_rollout

from .test_env_base import (
    _ArrayEpisodeProvider,
    _battery_cfg,
    _episode_step,
    _params,
    _provider_for,
)


@struct.dataclass
class _UnconstrainedBattery(BlockBattery):
    """Test device whose declared execution and numeric contracts agree."""

    def numeric_bounds(self):
        return replace(super().numeric_bounds(), constraints=())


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
                state.user_state["action_sum"][agent_index : agent_index + 1],
            ]
        ).astype(jnp.float32)
        for agent_index, agent in enumerate(env.agents)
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


def _rewards_with_user_state(
    env,
    previous_state,
    actions,
    device_step,
    agent_metrics,
    network_step,
    next_state,
    costs,
    constraints,
):
    del (
        previous_state,
        actions,
        device_step,
        agent_metrics,
        network_step,
        costs,
        constraints,
    )
    values = (
        next_state.user_state["action_sum"]
        + jnp.asarray(10.0, dtype=jnp.float32)
    )
    return {
        agent: values[index]
        for index, agent in enumerate(env.agents)
    }


def _terminate_after_two_user_steps(env, previous_state, next_state, accounting):
    del env, previous_state, accounting
    return next_state.user_state["step_count"] >= 2


def _remember_reset_user_state_key(env, key, state):
    del env, state
    return {"reset_user_state_key": key}


def _action_detecting_reused_reset_key(time_step, state, key):
    del time_step
    expected_if_reused = jax.random.split(key)[0]
    reused = jnp.all(
        expected_if_reused == state.user_state["reset_user_state_key"]
    )
    return {"home": reused.astype(jnp.float32)[None]}, key


def _record_observation_action(policy_inputs):
    """Return a policy that records every local/global observation it sees."""

    def action_function(time_step, state, key):
        local_observation = time_step.observations["home"]
        global_observation = time_step.global_observation
        state_arrays = tuple(
            value
            for value in jax.tree.leaves(state)
            if hasattr(value, "dtype")
        )

        def record(local_values, global_values, state_values):
            policy_inputs.append(
                (
                    np.asarray(local_values, dtype=np.float32),
                    np.asarray(global_values, dtype=np.float32),
                    tuple(np.asarray(value) for value in state_values),
                )
            )

        jax.debug.callback(
            record,
            local_observation,
            global_observation,
            state_arrays,
            ordered=True,
        )
        finite = jnp.logical_and(
            jnp.all(jnp.isfinite(local_observation)),
            jnp.all(jnp.isfinite(global_observation)),
        )
        for state_values in state_arrays:
            finite = jnp.logical_and(
                finite, jnp.all(jnp.isfinite(state_values))
            )
        action = jnp.where(finite, 0.0, jnp.nan).astype(jnp.float32)
        return {"home": action[None]}, key

    return action_function


def _zero_battery_action(time_step, state, key):
    del time_step, state
    return {"home": jnp.zeros((1,), dtype=jnp.float32)}, key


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


def _nan_terminal_observation(env, state, voltage_observation):
    observations = _observation_with_action_sum(
        env, state, voltage_observation
    )
    terminal = state.user_state["step_count"] >= 2
    return {
        name: jnp.where(terminal, jnp.nan, values)
        for name, values in observations.items()
    }


def _init_nan_terminal_user_state(env, key, state):
    user_state = _init_user_state(env, key, state)
    return {
        **user_state,
        "terminal_probe": jnp.asarray(0.0, dtype=jnp.float32),
    }


def _update_nan_terminal_user_state(
    env, key, previous_state, actions, provisional_next_state
):
    user_state = _update_user_state(
        env, key, previous_state, actions, provisional_next_state
    )
    return {
        **user_state,
        "terminal_probe": jnp.where(
            user_state["step_count"] >= 2,
            jnp.nan,
            jnp.asarray(0.0, dtype=jnp.float32),
        ),
    }


NAN_TERMINAL_LOGIC = replace(
    CUSTOM_LOGIC,
    init_user_state=_init_nan_terminal_user_state,
    update_user_state=_update_nan_terminal_user_state,
    observation=_nan_terminal_observation,
)


def _assert_inactive_policy_inputs_are_zero(policy_inputs) -> None:
    assert len(policy_inputs) == 4
    for local_observation, global_observation, state_arrays in policy_inputs[:2]:
        assert np.all(np.isfinite(local_observation))
        assert np.all(np.isfinite(global_observation))
        assert all(np.all(np.isfinite(values)) for values in state_arrays)
    for local_observation, global_observation, state_arrays in policy_inputs[2:]:
        np.testing.assert_array_equal(local_observation, 0.0)
        np.testing.assert_array_equal(global_observation, 0.0)
        for values in state_arrays:
            np.testing.assert_array_equal(values, np.zeros_like(values))


class _DirectHookHEMS(HEMS):
    """Exercise the research-facing class hooks without an EnvLogic bundle."""

    agent_spec = DEFAULT_ENV_LOGIC.agent_spec
    device_specs = DEFAULT_ENV_LOGIC.device_specs
    initial_user_state = _init_user_state
    update_user_state = _update_user_state
    apply_actions = _quarter_scale_actions
    observe = _observation_with_action_sum
    rewards = _rewards_with_user_state
    termination = _terminate_after_two_user_steps
    telemetry_schema = _telemetry_schema_with_action_sum
    telemetry = _telemetry_with_action_sum


def _custom_env(env_logic=CUSTOM_LOGIC, env_cls=HEMS) -> HEMS:
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery_cfg(device_name="battery")],
        }
    ]
    return env_cls(
        agent_configs=configs,
        hours=4,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs, episode_length=4),
        env_logic=env_logic,
    )


class _NoGlobalConstraintHEMS(HEMS):
    def build_network(self, **kwargs):
        super().build_network(**kwargs)
        self.global_constraint_names = []
        self.global_constraint_raw_names = {}

    def _step_network(self, state, device_step, agent_metrics):
        result = super()._step_network(state, device_step, agent_metrics)
        return result._replace(
            normalised_constraints={},
            raw_constraints={},
            normalised_constraint_margins={},
            raw_constraint_margins={},
            constraint_applicability={},
        )


class _RolloutEpisodeProvider(_ArrayEpisodeProvider):
    """Expose complete episodes for compiled visualization rollouts."""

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

    def get_episode_profiles(self, split_index: int, split: str = "test"):
        self._validate_split(split)
        if not 0 <= split_index < self.split_episode_count:
            raise IndexError(split_index)
        return jax.tree.map(lambda values: values[0], self._batch)

    def get_split_episode_ids(self, split: str = "train") -> tuple[int, ...]:
        self._validate_split(split)
        return self._source_episode_ids


def _install_profile_plan(
    provider: _RolloutEpisodeProvider,
    agent_configs: list[dict],
    device_specs=DEFAULT_ENV_LOGIC.device_specs,
) -> None:
    requirements = build_profile_requirements(agent_configs, device_specs)
    source_ids = {"agent": provider.agent_layout["source_ids"]}
    source_ids.update(
        {
            group_name: layout["source_ids"]
            for group_name, layout in provider.device_layouts.items()
        }
    )
    provider.profile_plan = resolve_profile_plan(
        requirements,
        source_ids_by_group=source_ids,
        assignment_by_group={
            requirement.schema.group: "unique" for requirement in requirements
        },
        assignment_seed=0,
    )


def _battery_rollout_env(
    source_episode_ids: tuple[int, ...],
    *,
    env_cls=HEMS,
    env_logic=DEFAULT_ENV_LOGIC,
    episode_length: int = 1,
    end_soc_target: float = 0.0,
) -> HEMS:
    configs = [
        {
            "agent_name": "home",
            "devices": [
                _battery_cfg(
                    capacity=10.0,
                    end_soc_target=end_soc_target,
                    max_power=1.0,
                    device_name="battery",
                )
            ],
        }
    ]
    provider = _RolloutEpisodeProvider(
        num_agents=1,
        num_devices=1,
        episode_length=episode_length,
        device_types=("battery",),
        split_episode_count=len(source_episode_ids),
        source_episode_ids=source_episode_ids,
    )
    provider.agent_signature = ("home",)
    provider.device_signature = (("home", "battery", "battery", 1.0),)
    _install_profile_plan(provider, configs, env_logic.device_specs)
    return env_cls(
        agent_configs=configs,
        hours=episode_length,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=provider,
        env_logic=env_logic,
    )


def _two_component_action_spaces(env):
    return {agent: Box(-1.0, 1.0, (2,)) for agent in env.agents}


def _difference_action_mapping(env, actions):
    command = actions[env.agents[0]][0] - actions[env.agents[0]][1]
    return jnp.asarray([command], dtype=jnp.float32)


def test_components_compose_under_reset_step_and_telemetry_jit():
    env = _custom_env(DEFAULT_ENV_LOGIC, _DirectHookHEMS)
    first_episode_step = _episode_step(env.episode_provider, 0)
    next_episode_step = _episode_step(env.episode_provider, 1)
    state, time_step = env.reset(jax.random.PRNGKey(0), first_episode_step)
    observations = time_step.observations

    assert observations["home"].shape == (9,)
    assert observations["home"].dtype == jnp.float32
    assert float(observations["home"][-1]) == 0.0
    assert state.user_state["action_sum"].shape == (1,)
    assert state.user_state["action_sum"].dtype == jnp.float32
    assert state.user_state["step_count"].shape == ()
    assert state.user_state["step_count"].dtype == jnp.int32
    assert bool(time_step.first)
    assert not bool(time_step.terminated)
    assert not bool(time_step.truncated)
    assert float(time_step.discount) == 1.0
    np.testing.assert_array_equal(time_step.costs.raw_agent, [0.0])
    for constraint_field in jax.tree.leaves(time_step.constraints):
        np.testing.assert_array_equal(
            constraint_field,
            np.zeros_like(np.asarray(constraint_field)),
        )
    assert time_step.global_observation.shape == (9,)

    actions = {"home": jnp.asarray([0.8], dtype=jnp.float32)}
    mapped_actions = env._agent_actions_to_control_components(actions)
    np.testing.assert_allclose(
        mapped_actions,
        np.asarray([0.2], dtype=np.float32),
    )

    next_state, next_time_step, telemetry = env.step_with_telemetry(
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
    assert next_time_step.observations["home"].shape == (9,)
    assert float(next_time_step.observations["home"][-1]) == np.float32(0.8)
    assert float(next_time_step.rewards["home"]) == np.float32(10.8)
    assert not bool(next_time_step.terminated)
    assert not bool(next_time_step.truncated)
    np.testing.assert_allclose(telemetry["user_action_sum"], [0.8])
    assert telemetry["user_action_sum"].shape == (1,)
    assert telemetry["user_action_sum"].dtype == jnp.float32


def test_custom_observation_rejects_host_float64_without_downcast() -> None:
    def observation(env, state, voltage_observation):
        del state, voltage_observation
        return {
            agent: np.zeros(
                (8 * env.agent_controllable_device_counts[index],),
                dtype=np.float64,
            )
            for index, agent in enumerate(env.agents)
        }

    env = _custom_env(replace(DEFAULT_ENV_LOGIC, observation=observation))

    with pytest.raises(ValueError, match="rank-one float32"):
        env.reset(
            jax.random.PRNGKey(0),
            _episode_step(env.episode_provider, 0),
        )


def test_custom_user_state_rejects_python_scalar_leaves() -> None:
    def init_user_state(env, key, state):
        del env, key, state
        return {"counter": 0}

    env = _custom_env(
        replace(DEFAULT_ENV_LOGIC, init_user_state=init_user_state)
    )

    with pytest.raises(TypeError, match="explicit dtype and shape"):
        env.reset(
            jax.random.PRNGKey(0),
            _episode_step(env.episode_provider, 0),
        )


def test_custom_accounting_rejects_host_float64_rewards() -> None:
    def accounting(
        env,
        previous_state,
        actions,
        device_step,
        agent_metrics,
        network_step,
        next_state,
    ):
        standard = env.standard_accounting(
            previous_state,
            actions,
            device_step,
            agent_metrics,
            network_step,
            next_state,
        )
        return standard._replace(
            rewards=np.zeros((env.num_agents,), dtype=np.float64)
        )

    env = _custom_env(replace(DEFAULT_ENV_LOGIC, accounting=accounting))
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )

    with pytest.raises(ValueError, match="rewards must have dtype float32"):
        env.step(
            jax.random.PRNGKey(1),
            state,
            {"home": jnp.zeros((1,), dtype=jnp.float32)},
            _episode_step(env.episode_provider, 1),
        )


def test_custom_telemetry_rejects_python_scalar_leaves() -> None:
    def telemetry_schema(env):
        del env
        return (TelemetryField("python_scalar", (), "count"),)

    def telemetry(env, transition):
        del env, transition
        return {"python_scalar": 0.0}

    logic = replace(
        DEFAULT_ENV_LOGIC,
        telemetry_schema=telemetry_schema,
        telemetry=telemetry,
    )
    env = _custom_env(logic)
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )

    with pytest.raises(TypeError, match="explicit dtype and shape"):
        env.step_with_telemetry(
            jax.random.PRNGKey(1),
            state,
            {"home": jnp.zeros((1,), dtype=jnp.float32)},
            _episode_step(env.episode_provider, 1),
        )


def test_task_termination_does_not_reset_or_become_horizon_truncation():
    env = _custom_env()
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    actions = {"home": jnp.asarray([0.5], dtype=jnp.float32)}
    state, _ = env.step(
        jax.random.PRNGKey(1),
        state,
        actions,
        _episode_step(env.episode_provider, 1),
    )
    state, terminated_step = env.step(
        jax.random.PRNGKey(2),
        state,
        actions,
        _episode_step(env.episode_provider, 2),
    )
    next_state, post_termination_step = env.step(
        jax.random.PRNGKey(3),
        state,
        actions,
        _episode_step(env.episode_provider, 3),
    )

    assert bool(terminated_step.terminated)
    assert not bool(terminated_step.truncated)
    assert float(terminated_step.discount) == 0.0
    assert int(next_state.t) == 3
    assert int(next_state.user_state["step_count"]) == 3
    assert not bool(post_termination_step.first)


@pytest.mark.parametrize("returned_time_delta", [0, 2, -1])
@pytest.mark.parametrize("with_telemetry", [False, True])
def test_core_owns_time_progression_for_custom_transitions(
    returned_time_delta: int,
    with_telemetry: bool,
):
    """A custom hook cannot freeze, skip, or reverse the episode clock."""

    def transition(env, key, state, actions, next_episode_step):
        standard = env.standard_transition(
            key, state, actions, next_episode_step
        )
        custom_time = state.t + jnp.asarray(
            returned_time_delta, dtype=jnp.int32
        )
        return standard._replace(
            next_state=standard.next_state.replace(t=custom_time)
        )

    env = _custom_env(
        replace(DEFAULT_ENV_LOGIC, transition=transition)
    )
    state, _ = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    state = state.replace(
        t=jnp.asarray(env.episode_length - 1, dtype=jnp.int32)
    )
    args = (
        jax.random.PRNGKey(1),
        state,
        {"home": jnp.zeros((1,), dtype=jnp.float32)},
        _episode_step(env.episode_provider, env.episode_length - 1),
    )

    if with_telemetry:
        next_state, time_step, _ = env.step_with_telemetry(*args)
    else:
        next_state, time_step = env.step(*args)

    assert int(next_state.t) == env.episode_length
    assert bool(time_step.truncated)
    assert float(time_step.discount) == 0.0


def test_empty_constraint_trees_work_under_jit_and_scan():
    battery_spec = next(
        spec
        for spec in DEFAULT_ENV_LOGIC.device_specs
        if spec.type_name == "battery"
    )
    logic = replace(
        DEFAULT_ENV_LOGIC,
        device_specs=(
            replace(
                battery_spec,
                block_class=_UnconstrainedBattery,
                constraints=(),
            ),
        ),
    )
    configs = [
        {
            "agent_name": "home",
            "devices": [_battery_cfg(device_name="battery")],
        }
    ]
    env = _NoGlobalConstraintHEMS(
        agent_configs=configs,
        hours=2,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs, episode_length=2),
        env_logic=logic,
    )
    state, reset_step = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    assert all(
        constraint_field == {}
        for constraint_field in reset_step.constraints.__dict__.values()
    )

    steps = jax.tree.map(
        lambda value: jnp.stack([value, value]),
        _episode_step(env.episode_provider, 1),
    )

    def scan_step(current_state, episode_step):
        return env.step(
            jax.random.PRNGKey(1),
            current_state,
            {"home": jnp.zeros((1,), dtype=jnp.float32)},
            episode_step,
        )

    final_state, time_steps = jax.jit(
        lambda initial_state: jax.lax.scan(scan_step, initial_state, steps)
    )(state)
    assert int(final_state.t) == 2
    assert time_steps.constraints.normalised_agent_violations == {}
    assert time_steps.constraints.normalised_global_violations == {}


def test_user_state_and_custom_components_keep_fixed_structure_in_scan():
    env = _custom_env()
    state, time_step = env.reset(
        jax.random.PRNGKey(0),
        _episode_step(env.episode_provider, 0),
    )
    del time_step
    actions = {"home": jnp.asarray([0.5], dtype=jnp.float32)}
    episode_steps = jax.tree.map(
        lambda *leaves: jnp.stack(leaves),
        _episode_step(env.episode_provider, 1),
        _episode_step(env.episode_provider, 2),
    )
    keys = jax.random.split(jax.random.PRNGKey(2), 2)

    def scan_step(current_state, inputs):
        key, episode_step = inputs
        next_state, next_time_step = env.step(
            key,
            current_state,
            actions,
            episode_step,
        )
        outputs = (
            next_time_step.observations["home"],
            next_time_step.rewards["home"],
            next_time_step.terminated,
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
    mapped = env._agent_actions_to_control_components(
        {"home": jnp.asarray([0.75, 0.25], dtype=jnp.float32)}
    )
    np.testing.assert_allclose(mapped, np.asarray([0.5], dtype=np.float32))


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
    states, time_steps = jax.vmap(env.reset)(keys, initial_steps)
    actions = {
        "home": jnp.asarray([[0.25], [0.75]], dtype=jnp.float32),
    }

    next_states, next_time_steps = jax.vmap(env.step)(
        keys,
        states,
        actions,
        next_steps,
    )

    assert time_steps.observations["home"].shape == (batch_size, 9)
    np.testing.assert_allclose(
        next_states.user_state["action_sum"],
        np.asarray([[0.25], [0.75]], dtype=np.float32),
    )
    np.testing.assert_allclose(
        next_time_steps.rewards["home"], [10.25, 10.75]
    )


def test_collect_rollout_zeros_terminal_nan_policy_inputs():
    env = _battery_rollout_env(
        (0,),
        env_logic=NAN_TERMINAL_LOGIC,
        episode_length=4,
    )
    policy_inputs = []

    rollout = collect_rollout(
        env,
        _record_observation_action(policy_inputs),
        jax.random.PRNGKey(22),
        episode_index=0,
    )

    _assert_inactive_policy_inputs_are_zero(policy_inputs)
    assert rollout.num_steps == 2
    for name in (
        "device_action_power_kW",
        "agent_action_power_kW",
        "soc_kWh",
        "substation_power_kW",
        "import_price_GBP_per_kWh",
        "export_price_GBP_per_kWh",
    ):
        assert np.all(np.isfinite(rollout.telemetry[name])), name


def test_compiled_rollout_uses_distinct_reset_and_action_keys():
    logic = replace(
        DEFAULT_ENV_LOGIC,
        init_user_state=_remember_reset_user_state_key,
    )
    env = _battery_rollout_env(
        (0,),
        env_logic=logic,
        episode_length=4,
    )

    rollout = collect_rollout(
        env,
        _action_detecting_reused_reset_key,
        jax.random.PRNGKey(16),
        episode_index=0,
    )

    assert rollout.telemetry["agent_action_power_kW"][0, 0] == 0.0


@pytest.mark.parametrize(
    ("episode_index", "error_type"),
    (("0", TypeError), (True, TypeError), (-1, IndexError), (1, IndexError)),
)


def test_rollout_preserves_strict_data_index_validation(
    episode_index,
    error_type,
):
    env = _battery_rollout_env((0,))

    with pytest.raises(error_type):
        collect_rollout(
            env,
            _zero_battery_action,
            jax.random.PRNGKey(17),
            episode_index=episode_index,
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
    state, _ = env.reset(jax.random.PRNGKey(0), initial_step)

    _, _, telemetry_output = env.step_with_telemetry(
        jax.random.PRNGKey(1),
        state,
        {"home": jnp.zeros((1,), dtype=jnp.float32)},
        next_step,
    )

    assert float(telemetry_output["custom_step"]) == 1.0
