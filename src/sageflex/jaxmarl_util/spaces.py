"""Built off Gymnax spaces.py, this module contains jittable classes for action and observation spaces.

Extracted from https://github.com/FLAIROx/JaxMARL (Apache-2.0 licensed)
at commit 63226c5fbe5385d67d4b3b97511495a0f2c75bb9
"""

# pyright: reportImplicitOverride=none

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Sequence
import chex
import jax
import jax.numpy as jnp
from jax.typing import DTypeLike

JaxInt = jnp.int32 | jnp.int64


class Space(ABC):
    """
    Minimal jittable class for abstract jaxmarl space.
    """

    @abstractmethod
    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        raise NotImplementedError

    @abstractmethod
    def contains(self, x: JaxInt) -> bool:
        raise NotImplementedError

class CollectionSpace(ABC):
    """
    Minimal jittable class for a collection of simpler spaces
    """

    @abstractmethod
    def sample(
        self, rng: chex.PRNGKey
    ) -> dict[str, chex.Array] | Sequence[chex.Array]:
        raise NotImplementedError

    @abstractmethod
    def contains(self, x: JaxInt) -> bool:
        raise NotImplementedError


class Discrete(Space):
    """
    Minimal jittable class for discrete gymnax spaces.
    TODO: For now this is a 1d space. Make composable for multi-discrete.
    """

    def __init__(self, num_categories: int, dtype: DTypeLike = jnp.int32):
        assert num_categories >= 0
        self.n = num_categories
        self.shape = ()
        self.dtype = dtype

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        """Sample random action uniformly from set of categorical choices."""
        return jax.random.randint(
            rng, shape=self.shape, minval=0, maxval=self.n
        ).astype(self.dtype)

    def contains(self, x: JaxInt) -> bool:
        """Check whether specific object is within space."""
        # type_cond = isinstance(x, self.dtype)
        # shape_cond = (x.shape == self.shape)
        range_cond = jnp.logical_and(x >= 0, x < self.n)
        return bool(jnp.all(range_cond))


class MultiDiscrete(Space):
    """
    Minimal jittable class for multi-discrete gymnax spaces.
    """

    def __init__(self, num_categories: Sequence[int]):
        """Create one categorical dimension for each entry in ``num_categories``."""
        self.num_categories = jnp.asarray(num_categories, dtype=jnp.int32)
        self.shape = (len(num_categories),)
        self.dtype = jnp.int32

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        """Sample random action uniformly from set of categorical choices."""
        return jax.random.randint(
            rng,
            shape=self.shape,
            minval=0,
            maxval=self.num_categories,
            dtype=self.dtype,
        )

    def contains(self, x: JaxInt) -> bool:
        """Check whether specific object is within space."""
        range_cond = jnp.logical_and(x >= 0, x < self.num_categories)
        return bool(jnp.all(range_cond))


class Box(Space):
    """
    Minimal jittable class for array-shaped gymnax spaces.
    TODO: Add unboundedness - sampling from other distributions, etc.
    """

    def __init__(
        self,
        low: float,
        high: float,
        shape: tuple[int],
        dtype: jnp.dtype = jnp.float32,
    ):
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        """Sample random action uniformly from 1D continuous range."""
        return jax.random.uniform(
            rng, shape=self.shape, minval=self.low, maxval=self.high
        ).astype(self.dtype)

    def contains(self, x: JaxInt) -> bool:
        """Check whether specific object is within space."""
        # type_cond = isinstance(x, self.dtype)
        # shape_cond = (x.shape == self.shape)
        range_cond = jnp.logical_and(jnp.all(x >= self.low), jnp.all(x <= self.high))
        return bool(jnp.all(range_cond))


class Dict(CollectionSpace):
    """Minimal jittable class for dictionary of simpler jittable spaces."""

    def __init__(self, spaces: dict[str, Space]):
        self.spaces = spaces
        self.num_spaces = len(spaces)

    def sample(self, rng: chex.PRNGKey) -> dict[str, chex.Array]:
        """Sample random action from all subspaces."""
        key_split = jax.random.split(rng, self.num_spaces)
        return OrderedDict(
            [
                (k, self.spaces[k].sample(key_split[i]))
                for i, k in enumerate(self.spaces)
            ]
        )

    def contains(self, x: JaxInt) -> bool:
        """Check whether dimensions of object are within subspace."""
        # type_cond = isinstance(x, dict)
        # num_space_cond = len(x) != len(self.spaces)
        # Check for each space individually
        out_of_space = 0
        for k, space in self.spaces.items():
            out_of_space += 1 - space.contains(getattr(x, k))
        return out_of_space == 0


class Tuple(CollectionSpace):
    """Minimal jittable class for tuple (product) of jittable spaces."""

    def __init__(self, spaces: Sequence[Space]):
        self.spaces = spaces
        self.num_spaces = len(spaces)

    def sample(self, rng: chex.PRNGKey) -> Sequence[chex.Array]:
        """Sample random action from all subspaces."""
        key_split = jax.random.split(rng, self.num_spaces)
        return tuple(
            [space.sample(key_split[i]) for i, space in enumerate(self.spaces)]
        )

    def contains(self, x: JaxInt) -> bool:
        """Check whether dimensions of object are within subspace."""
        # type_cond = isinstance(x, tuple)
        # num_space_cond = len(x) != len(self.spaces)
        # Check for each space individually
        out_of_space = 0
        for space in self.spaces:
            out_of_space += 1 - space.contains(x)
        return out_of_space == 0
