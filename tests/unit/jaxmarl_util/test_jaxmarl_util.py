"""Tests for the small space definitions retained from JaxMARL."""

import importlib

import jax
import jax.numpy as jnp
import pytest

import sageflex.jaxmarl_util as jaxmarl_util

from sageflex.jaxmarl_util.spaces import (
    Box,
    Dict as DictSpace,
    Discrete,
    MultiDiscrete,
    Tuple as TupleSpace,
)


def test_package_exports_spaces_without_an_environment_contract():
    assert jaxmarl_util.__all__ == [
        "Box",
        "Dict",
        "Discrete",
        "MultiDiscrete",
        "Space",
        "Tuple",
    ]
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("sageflex.jaxmarl_util.multi_agent_env")
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("sageflex.jaxmarl_util.wrappers")


# ---------------------------------------------------------------------------
# Spaces
# ---------------------------------------------------------------------------


class TestDiscrete:
    def test_sample_in_range(self):
        space = Discrete(5)
        rng = jax.random.PRNGKey(0)
        for i in range(10):
            rng, key = jax.random.split(rng)
            s = space.sample(key)
            assert int(s) >= 0
            assert int(s) < 5

    def test_contains_valid(self):
        space = Discrete(5)
        assert bool(space.contains(jnp.int32(0)))
        assert bool(space.contains(jnp.int32(4)))

    def test_contains_invalid(self):
        space = Discrete(5)
        assert not bool(space.contains(jnp.int32(-1)))
        assert not bool(space.contains(jnp.int32(5)))

    def test_dtype(self):
        space = Discrete(3)
        rng = jax.random.PRNGKey(42)
        s = space.sample(rng)
        assert s.dtype == jnp.int32

    def test_shape(self):
        space = Discrete(3)
        assert space.shape == ()


class TestMultiDiscrete:
    def test_sample_in_range(self):
        space = MultiDiscrete([3, 4, 2])
        rng = jax.random.PRNGKey(0)
        s = space.sample(rng)
        assert s.shape == (3,)
        assert bool(jnp.all(s >= 0))
        assert bool(s[0] < 3)
        assert bool(s[1] < 4)
        assert bool(s[2] < 2)

    def test_contains_valid(self):
        space = MultiDiscrete([3, 4])
        x = jnp.array([2, 3])
        assert bool(space.contains(x))

    def test_contains_invalid(self):
        space = MultiDiscrete([3, 4])
        x_low = jnp.array([-1, 0])
        x_high = jnp.array([0, 4])
        assert not bool(space.contains(x_low))
        assert not bool(space.contains(x_high))

    def test_shape(self):
        space = MultiDiscrete([2, 5])
        assert space.shape == (2,)


class TestBox:
    def test_sample_in_range(self):
        space = Box(low=-1.0, high=1.0, shape=(4,))
        rng = jax.random.PRNGKey(7)
        s = space.sample(rng)
        assert s.shape == (4,)
        assert bool(jnp.all(s >= -1.0))
        assert bool(jnp.all(s <= 1.0))

    def test_contains_valid(self):
        space = Box(low=0.0, high=1.0, shape=(3,))
        x = jnp.array([0.0, 0.5, 1.0])
        assert bool(space.contains(x))

    def test_contains_invalid_low(self):
        space = Box(low=0.0, high=1.0, shape=(3,))
        x = jnp.array([-0.1, 0.5, 0.5])
        assert not bool(space.contains(x))

    def test_contains_invalid_high(self):
        space = Box(low=0.0, high=1.0, shape=(3,))
        x = jnp.array([0.5, 0.5, 1.1])
        assert not bool(space.contains(x))

    def test_dtype(self):
        space = Box(low=0.0, high=1.0, shape=(2,))
        rng = jax.random.PRNGKey(0)
        s = space.sample(rng)
        assert s.dtype == jnp.float32

    def test_custom_dtype(self):
        with jax.enable_x64(True):
            space = Box(low=0.0, high=1.0, shape=(2,), dtype=jnp.float64)
            rng = jax.random.PRNGKey(0)
            sample = space.sample(rng)

        assert sample.dtype == jnp.float64


class TestDictSpace:
    def setup_method(self):
        self.space = DictSpace({"a": Discrete(3), "b": Box(0.0, 1.0, (2,))})

    def test_sample_returns_dict_with_keys(self):
        rng = jax.random.PRNGKey(0)
        s = self.space.sample(rng)
        assert set(s.keys()) == {"a", "b"}

    def test_sample_values_are_valid(self):
        rng = jax.random.PRNGKey(0)
        s = self.space.sample(rng)
        assert bool(self.space.spaces["a"].contains(s["a"]))
        assert bool(self.space.spaces["b"].contains(s["b"]))

    def test_num_spaces(self):
        assert self.space.num_spaces == 2


class TestTupleSpace:
    def setup_method(self):
        self.space = TupleSpace([Discrete(4), Box(0.0, 1.0, (3,))])

    def test_sample_returns_tuple(self):
        rng = jax.random.PRNGKey(1)
        s = self.space.sample(rng)
        assert isinstance(s, tuple)
        assert len(s) == 2

    def test_sample_values_are_valid(self):
        rng = jax.random.PRNGKey(1)
        s = self.space.sample(rng)
        assert bool(self.space.spaces[0].contains(s[0]))
        assert bool(self.space.spaces[1].contains(s[1]))

    def test_num_spaces(self):
        assert self.space.num_spaces == 2
