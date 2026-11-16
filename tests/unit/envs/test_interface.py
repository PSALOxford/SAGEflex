"""Tests for the small public SAGEflex environment protocol."""

from types import SimpleNamespace

from flax.core import freeze
import numpy as np
import pytest

from sageflex.env_tools.interface import (
    EnvInterfaceError,
    SAGEflexEnv,
    validate_env,
)
from sageflex.envs.types import (
    ArraySpec,
    ConstraintValues,
    EnvState,
    StepCosts,
    TimeStep,
)


def _spec(shape=(), dtype=np.float32):
    return ArraySpec(shape=shape, dtype=np.dtype(dtype))


def _state_spec():
    device = _spec((1,))
    agent = _spec((1,))
    return EnvState(
        t=_spec((), np.int32),
        stored_energy_kWh=device,
        indoor_temperature_degC=device,
        previous_generator_power_kW=device,
        profile_values=freeze(
            {
                "agent": {
                    "import_price": agent,
                    "export_price": agent,
                }
            }
        ),
        user_state=(),
    )


def _time_step_spec():
    agent_float = {"stored_energy_kWh": _spec((1,))}
    raw_agent_float = {"soc_kWh": _spec((1,))}
    return TimeStep(
        observations={"agent_0": _spec((2,))},
        global_observation=_spec((2,)),
        rewards={"agent_0": _spec()},
        first=_spec((), np.bool_),
        terminated=_spec((), np.bool_),
        truncated=_spec((), np.bool_),
        discount=_spec(),
        costs=StepCosts(
            normalised_agent=_spec((1,)),
            raw_agent=_spec((1,)),
            normalised_global_extra=_spec(),
            raw_global_extra=_spec(),
        ),
        constraints=ConstraintValues(
            normalised_agent_violations=agent_float,
            raw_agent_violations=raw_agent_float,
            normalised_global_violations={},
            raw_global_violations={},
            normalised_agent_margins=agent_float,
            raw_agent_margins=raw_agent_float,
            normalised_global_margins={},
            raw_global_margins={},
            agent_applicability={"stored_energy_kWh": _spec((1,), np.bool_)},
            global_applicability={},
        ),
    )


class _Env:
    agents = ["agent_0"]
    num_agents = 1
    action_spaces = {"agent_0": SimpleNamespace(shape=(1,), dtype=np.float32)}
    agent_constraint_names = ["stored_energy_kWh"]
    global_constraint_names = []
    agent_constraint_denoms = {"stored_energy_kWh": 1.0}
    action_type = "continuous"
    network_name = "test"

    def reset(self, key, episode_step):
        del key, episode_step

    def reset_from_state(self, key, episode_step, init_state_arrays):
        del key, episode_step, init_state_arrays

    def reset_env(self, key, episode_step, init_state_arrays=None):
        del key, episode_step, init_state_arrays

    def step_arrays(self, key, state, actions, next_episode_step):
        del key, state, actions, next_episode_step

    def step(self, key, state, actions, next_episode_step):
        del key, state, actions, next_episode_step

    def step_with_telemetry(self, key, state, actions, next_episode_step):
        del key, state, actions, next_episode_step

    def step_arrays_with_telemetry(self, key, state, actions, next_episode_step):
        del key, state, actions, next_episode_step

    def action_spec(self):
        return {"agent_0": _spec((1,))}

    def observation_spec(self):
        return {"agent_0": _spec((2,))}

    def state_spec(self):
        return _state_spec()

    def time_step_spec(self):
        return _time_step_spec()


def test_runtime_protocol_and_validator_accept_complete_environment():
    env = _Env()
    assert isinstance(env, SAGEflexEnv)
    validate_env(env)


def test_runtime_protocol_rejects_missing_step_method():
    class MissingStep:
        agents = _Env.agents
        num_agents = _Env.num_agents
        action_spaces = _Env.action_spaces
        agent_constraint_names = _Env.agent_constraint_names
        global_constraint_names = _Env.global_constraint_names
        agent_constraint_denoms = _Env.agent_constraint_denoms
        action_type = _Env.action_type

        reset = _Env.reset
        step_with_telemetry = _Env.step_with_telemetry

    with pytest.raises(EnvInterfaceError, match="reset/step/spec protocol"):
        validate_env(MissingStep())


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    [
        ("agents", [], "agents"),
        ("agents", ["agent_0", "agent_0"], "agents"),
        ("num_agents", 2, "num_agents"),
        ("action_spaces", {}, "action_spaces"),
        ("agent_constraint_names", "stored_energy_kWh", "agent_constraint_names"),
        ("global_constraint_names", "voltage", "global_constraint_names"),
        ("agent_constraint_denoms", {}, "agent_constraint_denoms"),
    ],
)
def test_validator_rejects_invalid_static_build_fields(
    attribute: str,
    value: object,
    message: str,
):
    env = _Env()
    setattr(env, attribute, value)
    with pytest.raises(EnvInterfaceError, match=message):
        validate_env(env)


def test_validator_requires_static_action_shapes():
    env = _Env()
    env.action_spaces = {"agent_0": object()}
    with pytest.raises(EnvInterfaceError, match="tuple shape"):
        validate_env(env)


def test_runtime_protocol_rejects_stub_without_specs():
    class MissingSpecs:
        agents = _Env.agents
        num_agents = _Env.num_agents
        action_spaces = _Env.action_spaces
        agent_constraint_names = _Env.agent_constraint_names
        global_constraint_names = _Env.global_constraint_names
        agent_constraint_denoms = _Env.agent_constraint_denoms
        action_type = _Env.action_type

        reset = _Env.reset
        step = _Env.step
        step_with_telemetry = _Env.step_with_telemetry

    with pytest.raises(EnvInterfaceError, match="reset/step/spec protocol"):
        validate_env(MissingSpecs())


@pytest.mark.parametrize(
    ("method_name", "replacement", "message"),
    [
        (
            "action_spec",
            lambda: {"agent_0": _spec((2,))},
            "match its action space",
        ),
        (
            "observation_spec",
            lambda: {"agent_0": _spec((2,), np.float64)},
            "dtype float32",
        ),
        ("state_spec", lambda: None, "state_spec"),
        ("time_step_spec", lambda: None, "time_step_spec"),
    ],
)
def test_validator_rejects_invalid_protocol_specs(
    method_name,
    replacement,
    message,
):
    env = _Env()
    setattr(env, method_name, replacement)
    with pytest.raises(EnvInterfaceError, match=message):
        validate_env(env)
