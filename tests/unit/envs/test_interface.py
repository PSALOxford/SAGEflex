import pytest

from sageflex.envs.interface import EnvInterfaceError, validate_env


class _StubSpace:
    shape = (1,)


class _StubDefinition:
    device_specs = ()
    init_user_state = staticmethod(lambda *args: ())
    update_user_state = staticmethod(lambda *args: ())
    action_spaces = staticmethod(lambda *args: {})
    map_actions = staticmethod(lambda *args: None)
    observation = staticmethod(lambda *args: {})
    accounting = staticmethod(lambda *args: None)
    termination = staticmethod(lambda *args: False)
    transition = staticmethod(lambda *args: None)
    telemetry_schema = staticmethod(lambda *args: ())
    telemetry = staticmethod(lambda *args: {})


def _make_env(**overrides):
    """Build a fresh minimal-valid env class, with optional attribute overrides.

    Pass ``_drop=["attr"]`` to omit an attribute entirely (for missing-attribute tests).
    """
    drop = set(overrides.pop("_drop", []))

    def reset(self, key): pass
    def step_env(self, key, state, actions): pass
    def step_with_telemetry(self, key, state, actions): pass
    def get_obs(self, state, voltage_observation): pass

    attrs = {
        "agents": ["agent_0"],
        "num_agents": 1,
        "action_spaces": {"agent_0": _StubSpace()},
        "agent_constraint_names": [],
        "global_constraint_names": [],
        "agent_constraint_denoms": {},
        "environment_definition": _StubDefinition(),
        "reset": reset,
        "step_env": step_env,
        "step_with_telemetry": step_with_telemetry,
        "get_obs": get_obs,
    }
    attrs.update(overrides)
    for k in drop:
        attrs.pop(k, None)
    return type("Env", (), attrs)()


def test_validate_env_accepts_minimal_valid_env():
    validate_env(_make_env())


def test_validate_env_raises_on_missing_agents():
    with pytest.raises(EnvInterfaceError, match="'agents'"):
        validate_env(_make_env(_drop=["agents"]))


def test_validate_env_raises_when_agents_is_a_string():
    with pytest.raises(EnvInterfaceError, match="agents"):
        validate_env(_make_env(agents="not_a_list"))


def test_validate_env_raises_when_agents_contains_non_strings():
    with pytest.raises(EnvInterfaceError, match="strings"):
        validate_env(_make_env(agents=[1, 2]))


def test_validate_env_raises_on_missing_num_agents():
    with pytest.raises(EnvInterfaceError, match="'num_agents'"):
        validate_env(_make_env(_drop=["num_agents"]))


def test_validate_env_raises_when_num_agents_is_zero():
    with pytest.raises(EnvInterfaceError, match="num_agents"):
        validate_env(_make_env(num_agents=0))


def test_validate_env_raises_when_action_spaces_not_a_dict():
    with pytest.raises(EnvInterfaceError, match="action_spaces"):
        validate_env(_make_env(action_spaces="bad"))


def test_validate_env_raises_when_agent_missing_from_action_spaces():
    with pytest.raises(EnvInterfaceError, match="missing an entry for agent"):
        validate_env(_make_env(action_spaces={}))


def test_validate_env_raises_when_space_has_no_shape():
    class _NoShapeSpace:
        pass

    with pytest.raises(EnvInterfaceError, match="shape"):
        validate_env(_make_env(action_spaces={"agent_0": _NoShapeSpace()}))


def test_validate_env_raises_on_missing_reset():
    with pytest.raises(EnvInterfaceError, match="'reset'"):
        validate_env(_make_env(_drop=["reset"]))


def test_validate_env_raises_on_missing_step_env():
    with pytest.raises(EnvInterfaceError, match="'step_env'"):
        validate_env(_make_env(_drop=["step_env"]))


def test_validate_env_raises_on_missing_get_obs():
    with pytest.raises(EnvInterfaceError, match="'get_obs'"):
        validate_env(_make_env(_drop=["get_obs"]))


def test_validate_env_raises_when_agent_constraint_names_is_string():
    with pytest.raises(EnvInterfaceError, match="agent_constraint_names"):
        validate_env(_make_env(agent_constraint_names="voltage"))


def test_validate_env_raises_when_agent_constraint_names_contains_non_strings():
    with pytest.raises(EnvInterfaceError, match="strings"):
        validate_env(_make_env(agent_constraint_names=[1, 2]))


def test_validate_env_raises_when_global_constraint_names_is_string():
    with pytest.raises(EnvInterfaceError, match="global_constraint_names"):
        validate_env(_make_env(global_constraint_names="line_loading"))


def test_validate_env_raises_when_agent_constraint_denoms_not_a_dict():
    with pytest.raises(EnvInterfaceError, match="agent_constraint_denoms"):
        validate_env(_make_env(
            agent_constraint_names=["voltage"],
            agent_constraint_denoms=[1.0],
        ))


def test_validate_env_raises_when_denom_missing_for_constraint():
    with pytest.raises(EnvInterfaceError, match="'voltage'"):
        validate_env(_make_env(
            agent_constraint_names=["voltage"],
            agent_constraint_denoms={},
        ))


def test_validate_env_accepts_env_with_constraints_fully_specified():
    validate_env(_make_env(
        agent_constraint_names=["voltage"],
        agent_constraint_denoms={"voltage": 1.0},
        global_constraint_names=["line_loading"],
    ))


def test_validate_env_error_message_accumulates_all_issues():
    with pytest.raises(EnvInterfaceError) as exc_info:
        validate_env(object())
    msg = str(exc_info.value)
    assert "agents" in msg
    assert "num_agents" in msg
    assert "action_spaces" in msg
