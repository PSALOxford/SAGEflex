"""JAX-compatible sampling and scalar membership checks for fixed-shape spaces.

``contains`` returns a scalar boolean array; use ``vmap`` for batches of members.
Array shapes and collection structure must match exactly, without broadcasting.

Extracted from https://github.com/FLAIROx/JaxMARL (Apache-2.0 licensed)
at commit 63226c5fbe5385d67d4b3b97511495a0f2c75bb9
"""

# pyright: reportImplicitOverride=none

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping, Sequence
import math
import operator

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike


class Space(ABC):
    """
    Abstract array space with JAX-compatible sampling and membership checks.
    """

    @abstractmethod
    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        raise NotImplementedError

    @abstractmethod
    def contains(self, x: object) -> chex.Array:
        raise NotImplementedError


class CollectionSpace(ABC):
    """
    Abstract collection of spaces with JAX-compatible operations.
    """

    @abstractmethod
    def sample(
        self, rng: chex.PRNGKey
    ) -> dict[str, object] | tuple[object, ...]:
        raise NotImplementedError

    @abstractmethod
    def contains(self, x: object) -> chex.Array:
        raise NotImplementedError


class Discrete(Space):
    """
    Integer categories with JAX-compatible sampling and membership checks.
    """

    def __init__(self, num_categories: int, dtype: DTypeLike = jnp.int32):
        if not jnp.issubdtype(dtype, jnp.integer):
            raise ValueError("Discrete dtype must be an integer type.")
        num_categories = operator.index(num_categories)
        # The sampler must hold the exclusive bound; the output must hold each category.
        max_categories = min(jnp.iinfo(jnp.int32).max, jnp.iinfo(dtype).max + 1)
        if not 1 <= num_categories <= max_categories:
            raise ValueError(
                f"Discrete num_categories must be in [1, {max_categories}] "
                f"for dtype {jnp.dtype(dtype).name}."
            )
        self.n = num_categories
        self.shape = ()
        self.dtype = dtype

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        """Sample random action uniformly from set of categorical choices."""
        return jax.random.randint(
            rng, shape=self.shape, minval=0, maxval=self.n
        ).astype(self.dtype)

    def contains(self, x: object) -> chex.Array:
        """Check that x is one integer category in [0, n)."""
        x = jnp.asarray(x)
        if x.shape != self.shape or not jnp.issubdtype(x.dtype, jnp.integer):
            return jnp.asarray(False)
        # Do not cast an exclusive bound such as 128 into an int8 candidate.
        if self.n > jnp.iinfo(x.dtype).max:
            return x >= 0
        return jnp.logical_and(x >= 0, x < jnp.asarray(self.n, dtype=x.dtype))


class MultiDiscrete(Space):
    """
    Independent integer categories for each component of an action vector.
    """

    def __init__(self, num_categories: Sequence[int]):
        """Create one categorical dimension for each entry in ``num_categories``."""
        num_categories = tuple(operator.index(count) for count in num_categories)
        if any(not 1 <= count <= jnp.iinfo(jnp.int32).max for count in num_categories):
            raise ValueError(
                "MultiDiscrete category counts must be positive and fit int32."
            )
        # Category counts are static metadata, not one GPU allocation per agent.
        self.num_categories = np.asarray(num_categories, dtype=np.int32)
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

    def contains(self, x: object) -> chex.Array:
        """Check the integer vector shape and each categorical bound."""
        x = jnp.asarray(x)
        if x.shape != self.shape or not jnp.issubdtype(x.dtype, jnp.integer):
            return jnp.asarray(False)
        if jnp.issubdtype(x.dtype, jnp.unsignedinteger):
            # Mixed int32/uint32 comparisons can wrap when JAX x64 is disabled.
            comparison_dtype = jnp.promote_types(x.dtype, jnp.uint32)
            return jnp.all(
                x.astype(comparison_dtype)
                < self.num_categories.astype(comparison_dtype)
            )
        return jnp.all(jnp.logical_and(x >= 0, x < self.num_categories))


class Box(Space):
    """
    Fixed-shape floating-point arrays with scalar lower and upper bounds.
    """

    def __init__(
        self,
        low: float,
        high: float,
        shape: tuple[int, ...],
        dtype: DTypeLike = jnp.float32,
    ):
        if not jnp.issubdtype(dtype, jnp.floating):
            raise ValueError(
                "Box dtype must be floating-point; use Discrete or MultiDiscrete "
                "for integer categories."
            )
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype

    def sample(self, rng: chex.PRNGKey) -> chex.Array:
        """Sample uniformly within finite scalar bounds, with the declared shape."""
        if not (
            math.isfinite(self.low)
            and math.isfinite(self.high)
            and self.low <= self.high
        ):
            raise ValueError(
                "Box.sample requires finite bounds with low <= high. "
                "Unbounded spaces support contains(), not uniform sampling."
            )
        return jax.random.uniform(
            rng, shape=self.shape, minval=self.low, maxval=self.high
        ).astype(self.dtype)

    def contains(self, x: object) -> chex.Array:
        """Check the real-valued array shape and inclusive bounds."""
        x = jnp.asarray(x)
        if x.shape != self.shape or not (
            jnp.issubdtype(x.dtype, jnp.floating)
            or jnp.issubdtype(x.dtype, jnp.integer)
        ):
            return jnp.asarray(False)
        if jnp.issubdtype(x.dtype, jnp.integer):
            # Compare integers exactly: neither wrap bounds nor round x to float32.
            limits = jnp.iinfo(x.dtype)
            lower_bound = math.ceil(self.low) if math.isfinite(self.low) else self.low
            upper_bound = math.floor(self.high) if math.isfinite(self.high) else self.high
            above_low = (
                x >= jnp.asarray(lower_bound, dtype=x.dtype)
                if limits.min < lower_bound <= limits.max
                else jnp.full(x.shape, lower_bound <= limits.min)
            )
            below_high = (
                x <= jnp.asarray(upper_bound, dtype=x.dtype)
                if limits.min <= upper_bound < limits.max
                else jnp.full(x.shape, upper_bound >= limits.max)
            )
        else:
            above_low = x >= self.low
            below_high = x <= self.high
        return jnp.all(jnp.logical_and(above_low, below_high))


class Dict(CollectionSpace):
    """Named spaces whose keys and member shapes must match exactly."""

    def __init__(self, spaces: Mapping[str, Space | CollectionSpace]):
        self.spaces = spaces
        self.num_spaces = len(spaces)

    def sample(self, rng: chex.PRNGKey) -> dict[str, object]:
        """Sample random action from all subspaces."""
        key_split = jax.random.split(rng, self.num_spaces)
        return OrderedDict(
            [
                (k, self.spaces[k].sample(key_split[i]))
                for i, k in enumerate(self.spaces)
            ]
        )

    def contains(self, x: object) -> chex.Array:
        """Check exact keys and recursively check their corresponding members."""
        if not isinstance(x, Mapping) or x.keys() != self.spaces.keys():
            return jnp.asarray(False)
        is_member = jnp.asarray(True)
        for name, space in self.spaces.items():
            is_member = jnp.logical_and(is_member, space.contains(x[name]))
        return is_member


class Tuple(CollectionSpace):
    """Ordered spaces whose length and member shapes must match exactly."""

    def __init__(self, spaces: Sequence[Space | CollectionSpace]):
        self.spaces = spaces
        self.num_spaces = len(spaces)

    def sample(self, rng: chex.PRNGKey) -> tuple[object, ...]:
        """Sample random action from all subspaces."""
        key_split = jax.random.split(rng, self.num_spaces)
        return tuple(
            [space.sample(key_split[i]) for i, space in enumerate(self.spaces)]
        )

    def contains(self, x: object) -> chex.Array:
        """Check tuple length and recursively check corresponding members."""
        if not isinstance(x, tuple) or len(x) != self.num_spaces:
            return jnp.asarray(False)
        is_member = jnp.asarray(True)
        for space, member in zip(self.spaces, x, strict=True):
            is_member = jnp.logical_and(is_member, space.contains(member))
        return is_member
