import pytest

from sageflex.envs.registry import ENVS, deprecated, make_env, register_env


def test_register_env_adds_class_to_registry():
    @register_env("_test_register")
    class _Env:
        pass

    assert "_test_register" in ENVS
    assert ENVS["_test_register"] is _Env


def test_register_env_returns_class_unchanged():
    @register_env("_test_passthrough")
    class _Env:
        value = 42

    assert _Env.value == 42


def test_make_env_missing_env_name_raises():
    with pytest.raises(KeyError, match="ENV_NAME"):
        make_env({})


def test_make_env_unknown_name_raises():
    with pytest.raises(KeyError, match="not registered"):
        make_env({"ENV_NAME": "__no_such_env__"})


def test_make_env_creates_instance_with_kwargs():
    @register_env("_test_kwargs_env")
    class _Env:
        def __init__(self, value=0):
            self.value = value

    env = make_env({"ENV_NAME": "_test_kwargs_env", "ENV_KWARGS": {"value": 7}})
    assert env.value == 7


def test_deprecated_prints_warning(capsys):
    @deprecated("_old_env")
    class _OldEnv:
        pass

    captured = capsys.readouterr()
    assert "_old_env" in captured.out
    assert "deprecated" in captured.out.lower()
