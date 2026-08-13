from types import SimpleNamespace

import pytest

import sageflex.envs.tools.construction as construction
from sageflex.data.providers import BaseEpisodeProvider
from sageflex.envs import HEMS
from sageflex.envs.tools.env_base import SAGEflexBase


PROVIDER = BaseEpisodeProvider()


class _ProjectEnvironment(SAGEflexBase):
    def __init__(self, **kwargs):
        self.episode_length = 4
        self.kwargs = kwargs


class _HorizonMismatchEnvironment(SAGEflexBase):
    def __init__(self, **kwargs):
        del kwargs
        self.episode_length = 5


def _config(**overrides):
    values = {
        "discrete_action_bins": 5,
        "action_type": "continuous",
        "agent_configs": [],
        "dt": 0.25,
        "environment": _ProjectEnvironment,
        "environment_options": {},
        "episode_length": 4,
        "hours": 1.0,
        "network_name": "hems",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_explicit_environment_class_is_constructed(monkeypatch):
    monkeypatch.setattr(construction, "validate_env", lambda env: None)

    env = construction.build_environment(
        _config(agent_configs=[{"agent_name": "home_0"}]),
        data_split="test",
        episode_provider=PROVIDER,
    )

    assert type(env) is _ProjectEnvironment
    assert env.kwargs == {
        "discrete_action_bins": 5,
        "action_type": "continuous",
        "agent_configs": [{"agent_name": "home_0"}],
        "dt": 0.25,
        "episode_provider": PROVIDER,
        "hours": 1,
        "data_split": "test",
        "network_name": "hems",
    }


def test_environment_must_be_a_module_level_sageflex_class():
    with pytest.raises(TypeError, match="must be an environment class"):
        construction.require_environment_class(_config(environment=None))
    with pytest.raises(TypeError, match="must inherit"):
        construction.require_environment_class(_config(environment=object))

    class FunctionLocalEnvironment(HEMS):
        pass

    with pytest.raises(TypeError, match="module-level class"):
        construction.require_environment_class(
            _config(environment=FunctionLocalEnvironment)
        )


def test_build_environment_requires_environment_field():
    config = _config()
    del config.environment

    with pytest.raises(ValueError, match=r"missing fields: \['environment'\]"):
        construction.build_environment(config, data_split="train", episode_provider=PROVIDER)


@pytest.mark.parametrize("data_split", ["", "TRAIN", "evaluation", None])
def test_build_environment_rejects_unknown_data_splits(data_split):
    with pytest.raises(ValueError, match="exactly 'train' or 'test'"):
        construction.build_environment(
            _config(), data_split=data_split, episode_provider=PROVIDER
        )


@pytest.mark.parametrize("network_name", ["", "   "])
def test_build_environment_requires_nonempty_network_name(network_name: str):
    with pytest.raises(ValueError, match="network_name must be a non-empty string"):
        construction.build_environment(
            _config(network_name=network_name),
            data_split="train",
            episode_provider=PROVIDER,
        )


def test_build_environment_requires_dict_environment_options():
    with pytest.raises(TypeError, match="environment_options must be a dict"):
        construction.build_environment(
            _config(environment_options=None),
            data_split="train",
            episode_provider=PROVIDER,
        )


def test_build_environment_requires_an_explicit_episode_provider():
    with pytest.raises(TypeError, match="BaseEpisodeProvider"):
        construction.build_environment(_config(), data_split="train", episode_provider=None)


def test_build_environment_rejects_construction_argument_overrides():
    with pytest.raises(
        ValueError,
        match=r"\['data_split', 'dt', 'hours', 'network_name'\]",
    ):
        construction.build_environment(
            _config(
                environment_options={
                    "dt": 1.0,
                    "hours": 4.0,
                    "data_split": "test",
                    "network_name": "other",
                }
            ),
            data_split="train",
            episode_provider=PROVIDER,
        )


def test_build_environment_rejects_horizon_mismatch(monkeypatch):
    monkeypatch.setattr(construction, "validate_env", lambda env: None)

    with pytest.raises(ValueError, match="does not match the environment horizon 5"):
        construction.build_environment(
            _config(environment=_HorizonMismatchEnvironment),
            data_split="test",
            episode_provider=PROVIDER,
        )
