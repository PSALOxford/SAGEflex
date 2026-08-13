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
        "action_nbins": 5,
        "action_type": "continuous",
        "agent_configs": [],
        "dt": 0.25,
        "environment": _ProjectEnvironment,
        "env_kwargs": {},
        "episode_length": 4,
        "hours": 1.0,
        "network_name": "hems",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_explicit_environment_class_is_constructed(monkeypatch):
    monkeypatch.setattr(construction, "validate_env", lambda env: None)

    env = construction.make_env(
        _config(agent_configs=[{"agent_name": "home_0"}]),
        mode="test",
        episode_provider=PROVIDER,
    )

    assert type(env) is _ProjectEnvironment
    assert env.kwargs == {
        "action_nbins": 5,
        "action_type": "continuous",
        "agent_configs": [{"agent_name": "home_0"}],
        "dt": 0.25,
        "episode_provider": PROVIDER,
        "hours": 1,
        "mode": "test",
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


def test_make_env_requires_environment_field():
    config = _config()
    del config.environment

    with pytest.raises(ValueError, match=r"missing fields: \['environment'\]"):
        construction.make_env(config, mode="train", episode_provider=PROVIDER)


@pytest.mark.parametrize("mode", ["", "TRAIN", "evaluation", None])
def test_make_env_rejects_unknown_modes(mode):
    with pytest.raises(ValueError, match="exactly 'train' or 'test'"):
        construction.make_env(_config(), mode=mode, episode_provider=PROVIDER)


@pytest.mark.parametrize("network_name", ["", "   "])
def test_make_env_requires_nonempty_network_name(network_name: str):
    with pytest.raises(ValueError, match="network_name must be a non-empty string"):
        construction.make_env(
            _config(network_name=network_name),
            mode="train",
            episode_provider=PROVIDER,
        )


def test_make_env_requires_dict_env_kwargs():
    with pytest.raises(TypeError, match="env_kwargs must be a dict"):
        construction.make_env(
            _config(env_kwargs=None),
            mode="train",
            episode_provider=PROVIDER,
        )


def test_make_env_requires_an_explicit_episode_provider():
    with pytest.raises(TypeError, match="BaseEpisodeProvider"):
        construction.make_env(_config(), mode="train", episode_provider=None)


def test_make_env_rejects_construction_argument_overrides():
    with pytest.raises(
        ValueError,
        match=r"\['dt', 'hours', 'mode', 'network_name'\]",
    ):
        construction.make_env(
            _config(
                env_kwargs={
                    "dt": 1.0,
                    "hours": 4.0,
                    "mode": "test",
                    "network_name": "other",
                }
            ),
            mode="train",
            episode_provider=PROVIDER,
        )


def test_make_env_rejects_horizon_mismatch(monkeypatch):
    monkeypatch.setattr(construction, "validate_env", lambda env: None)

    with pytest.raises(ValueError, match="does not match the environment horizon 5"):
        construction.make_env(
            _config(environment=_HorizonMismatchEnvironment),
            mode="test",
            episode_provider=PROVIDER,
        )
