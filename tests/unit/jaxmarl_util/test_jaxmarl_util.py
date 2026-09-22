"""Tests for the small space definitions retained from JaxMARL."""

import importlib
import math

import jax
import jax.numpy as jnp
import numpy as np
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
        for dtype in (jnp.float32, jnp.bool_, jnp.complex64):
            with pytest.raises(ValueError, match="integer type"):
                Discrete(3, dtype=dtype)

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
        for dtype in (jnp.bool_, jnp.complex64, jnp.int32):
            with pytest.raises(ValueError, match="floating-point"):
                Box(0.0, 1.0, (2,), dtype=dtype)
        with pytest.raises(ValueError, match="Discrete or MultiDiscrete"):
            Box(0.5, 1.0, (1,), dtype=jnp.int32)

    def test_custom_dtype(self):
        with jax.enable_x64(True):
            space = Box(low=0.0, high=1.0, shape=(2,), dtype=jnp.float64)
            rng = jax.random.PRNGKey(0)
            sample = space.sample(rng)
            assert bool(jax.jit(space.contains)(sample))

            # Bounds above signed int64 must not overflow a uint64 comparison.
            candidates = jnp.array([0, 2**64 - 1], dtype=jnp.uint64)
            for high in (math.nextafter(float(2**64), 0.0), np.float64(2**64)):
                space = Box(0.0, high, ())
                expected = [True, 2**64 - 1 <= float(high)]
                assert jax.jit(jax.vmap(space.contains))(candidates).tolist() == expected

        assert sample.dtype == jnp.float64


@pytest.mark.parametrize(
    ("low", "high"),
    ((-math.inf, math.inf), (0.0, math.inf), (1.0, -1.0), (math.nan, 1.0)),
)
def test_box_sampling_rejects_undefined_uniform_distributions(low, high):
    space = Box(low, high, (3,))
    for sample in (space.sample, jax.jit(space.sample)):
        with pytest.raises(ValueError, match="finite bounds with low <= high"):
            sample(jax.random.key(0))

    # Infinite membership bounds remain useful without defining a sampler.
    if low <= 0.0 <= high:
        assert bool(jax.jit(space.contains)(jnp.zeros(3)))


def test_category_sampling_rejects_empty_and_overflowed_domains():
    for count, dtype in (
        (0, jnp.int32), (-1, jnp.int32), (129, jnp.int8),
        (257, jnp.uint8), (2**31, jnp.int32),
    ):
        with pytest.raises(ValueError, match="num_categories"):
            Discrete(count, dtype=dtype)
    for counts in ([0, 3], [-1, 3], [2**31]):
        with pytest.raises(ValueError, match="category counts"):
            MultiDiscrete(counts)
    for constructor, counts in ((Discrete, 2.5), (MultiDiscrete, [2.5])):
        with pytest.raises(TypeError, match="integer"):
            constructor(counts)

    keys = jax.random.split(jax.random.PRNGKey(23), 2048)
    for space in (Discrete(128, jnp.int8), Discrete(256, jnp.uint8)):
        samples = jax.jit(jax.vmap(space.sample))(keys)
        assert bool(jnp.all(jax.jit(jax.vmap(space.contains))(samples)))
        assert int(samples.max()) == space.n - 1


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
        assert bool(self.space.contains(s))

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
        assert bool(self.space.contains(s))

    def test_num_spaces(self):
        assert self.space.num_spaces == 2


@pytest.mark.parametrize(
    "space",
    [
        Discrete(7),
        MultiDiscrete([2, 5, 3]),
        MultiDiscrete([]),
        Box(-2.0, 3.0, (2, 3)),
        Box(-1.0, 1.0, (0,)),
        DictSpace({"choice": Discrete(3), "power": Box(-1.0, 1.0, (2,))}),
        TupleSpace((Discrete(4), MultiDiscrete([2, 6]))),
        DictSpace({"site": TupleSpace((Box(0.0, 1.0, ()), DictSpace({"choice": Discrete(3)})))}),
        DictSpace({}),
        TupleSpace(()),
    ],
    ids=["discrete", "multi", "empty-multi", "matrix", "empty-box", "dict", "tuple", "nested", "empty-dict", "empty-tuple"],
)
def test_sample_membership_composes_with_jit_and_vmap(space):
    keys = jax.random.split(jax.random.PRNGKey(31), 5)
    sample = space.sample(keys[0])
    for contains in (space.contains, jax.jit(space.contains)):
        membership = contains(sample)
        assert membership.shape == ()
        assert membership.dtype == jnp.bool_
        assert bool(membership)

    # The key gives vmap a batch axis even for empty product spaces.
    memberships = jax.jit(jax.vmap(lambda key: space.contains(space.sample(key))))(keys)
    assert memberships.shape == (5,)
    assert bool(jnp.all(memberships))


@pytest.mark.parametrize(
    "space, candidate, expected",
    [
        (Discrete(3), jnp.array([1]), False),
        (Discrete(3), jnp.array(0.5), False),
        (MultiDiscrete([2, 5]), jnp.array(1), False),
        (MultiDiscrete([2, 5]), jnp.array([1]), False),
        (MultiDiscrete([2, 5]), jnp.array([1.0, 2.0]), False),
        (Box(0.0, 1.0, (2,)), jnp.array(0.5), False),
        (Box(0.0, 1.0, (2,)), jnp.array([jnp.nan, 0.5]), False),
        (Box(0.0, 1.0, (2,)), jnp.array([0.5 + 0.1j, 0.5]), False),
        (DictSpace({"a": Discrete(3)}), {}, False),
        (DictSpace({"a": Discrete(3)}), {"a": 1, "extra": 0}, False),
        (TupleSpace((Discrete(3),)), (), False),
        (TupleSpace((Discrete(3),)), (1, 2), False),
        (Discrete(128), jnp.array(127, dtype=jnp.int8), True),
        (Discrete(256), jnp.array(255, dtype=jnp.uint8), True),
        (MultiDiscrete([128, 256]), jnp.array([127, 255], dtype=jnp.uint8), True),
        (MultiDiscrete([3]), jnp.array([2**32 - 1], dtype=jnp.uint32), False),
        (Box(-1, 1, ()), jnp.array(0, dtype=jnp.uint8), True),
        (Box(0.0, float(2**24), ()), jnp.array(2**24 + 1), False),
        (Box(300.0, 400.0, (0,)), jnp.array([], dtype=jnp.uint8), True),
    ],
)
def test_contains_checks_shape_domain_structure_and_numeric_bounds(space, candidate, expected):
    for contains in (space.contains, jax.jit(space.contains)):
        membership = contains(candidate)
        assert membership.shape == ()
        assert membership.dtype == jnp.bool_
        assert bool(membership) == expected


def test_nested_membership_preserves_independent_batch_results():
    space = DictSpace({
        "choice": Discrete(3),
        "site": TupleSpace((Box(-1.0, 1.0, (2,)), MultiDiscrete([2, 5]))),
    })
    candidates = {
        "choice": jnp.array([0, 1, 3, 2]),
        "site": (
            jnp.array([[-1.0, 1.0], [0.0, 2.0], [0.0, 0.0], [0.0, 0.0]]),
            jnp.array([[1, 4], [0, 0], [0, 0], [2, 0]]),
        ),
    }
    expected = [True, False, False, False]
    for index, is_member in enumerate(expected):
        candidate = jax.tree.map(lambda batch: batch[index], candidates)
        assert bool(space.contains(candidate)) == is_member
    for contains_batch in (jax.vmap(space.contains), jax.jit(jax.vmap(space.contains))):
        assert contains_batch(candidates).tolist() == expected
