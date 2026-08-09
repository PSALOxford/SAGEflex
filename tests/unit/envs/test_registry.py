from types import MappingProxyType, SimpleNamespace

import pytest

import sageflex.envs.tools.registry as registry
from sageflex.data.providers import BaseEpisodeProvider
from sageflex.envs import DistNetEnv, HEMS, TransDistNetEnv


PROVIDER = BaseEpisodeProvider()


def _config(**overrides):
    values = {
        "action_nbins": 5,
        "action_type": "continuous",
        "agent_configs": [],
        "dt": 0.25,
        "env_kwargs": {},
        "env_name": "hems",
        "episode_length": 4,
        "hours": 1.0,
        "network_name": "hems",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_builtin_environment_mapping_is_exact_and_immutable():
    assert dict(registry.BUILTIN_ENVS) == {
        "distnet": DistNetEnv,
        "hems": HEMS,
        "trans_distnet": TransDistNetEnv,
    }
    with pytest.raises(TypeError):
        registry.BUILTIN_ENVS["other"] = object


def test_registry_has_no_decorator_api():
    assert not hasattr(registry, "register_env")
    assert not hasattr(registry, "deprecated")


def test_make_env_requires_all_config_fields():
    config = _config()
    del config.env_name

    with pytest.raises(ValueError, match=r"missing fields: \['env_name'\]"):
        registry.make_env(config, mode="train", episode_provider=PROVIDER)


@pytest.mark.parametrize("env_name", [None, "", "HEMS", " hems", "unknown"])
def test_make_env_rejects_noncanonical_environment_names(env_name):
    with pytest.raises(
        ValueError,
        match="Available environments: distnet, hems, trans_distnet",
    ):
        registry.make_env(
            _config(env_name=env_name),
            mode="train",
            episode_provider=PROVIDER,
        )


@pytest.mark.parametrize("mode", ["", "TRAIN", "evaluation", None])
def test_make_env_rejects_unknown_modes(mode):
    with pytest.raises(ValueError, match="exactly 'train' or 'test'"):
        registry.make_env(_config(), mode=mode, episode_provider=PROVIDER)


@pytest.mark.parametrize("network_name", ["", "   "])
def test_make_env_requires_nonempty_network_name(network_name: str):
    with pytest.raises(ValueError, match="network_name must be a non-empty string"):
        registry.make_env(
            _config(network_name=network_name),
            mode="train",
            episode_provider=PROVIDER,
        )


def test_make_env_requires_dict_env_kwargs():
    with pytest.raises(TypeError, match="env_kwargs must be a dict"):
        registry.make_env(
            _config(env_kwargs=None),
            mode="train",
            episode_provider=PROVIDER,
        )


def test_make_env_requires_an_explicit_episode_provider():
    with pytest.raises(TypeError, match="BaseEpisodeProvider"):
        registry.make_env(_config(), mode="train", episode_provider=None)


def test_make_env_rejects_factory_argument_overrides():
    with pytest.raises(
        ValueError,
        match=r"\['dt', 'hours', 'mode', 'network_name'\]",
    ):
        registry.make_env(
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


def test_make_env_passes_explicit_arguments(monkeypatch):
    class _Env:
        def __init__(self, **kwargs):
            self.episode_length = 4
            self.kwargs = kwargs

    monkeypatch.setattr(
        registry,
        "BUILTIN_ENVS",
        MappingProxyType({"hems": _Env}),
    )
    monkeypatch.setattr(registry, "validate_env", lambda env: None)
    provider = BaseEpisodeProvider()
    config = _config(
        agent_configs=[{"agent_name": "home_0"}],
    )

    env = registry.make_env(
        config,
        mode="test",
        episode_provider=provider,
    )

    assert env.kwargs == {
        "action_nbins": 5,
        "action_type": "continuous",
        "agent_configs": [{"agent_name": "home_0"}],
        "dt": 0.25,
        "episode_provider": provider,
        "hours": 1,
        "mode": "test",
        "network_name": "hems",
    }


def test_make_env_rejects_horizon_mismatch(monkeypatch):
    class _Env:
        def __init__(self, **kwargs):
            del kwargs
            self.episode_length = 5

    monkeypatch.setattr(
        registry,
        "BUILTIN_ENVS",
        MappingProxyType({"hems": _Env}),
    )

    with pytest.raises(ValueError, match="does not match the environment horizon 5"):
        registry.make_env(
            _config(),
            mode="test",
            episode_provider=PROVIDER,
        )
