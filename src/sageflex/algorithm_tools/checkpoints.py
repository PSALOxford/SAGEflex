"""Flax learner snapshots with explicit typed-PRNG-key storage."""

from typing import Any, cast

from flax import serialization
import jax
import jax.numpy as jnp


def serialize_learner_state(state: Any) -> bytes:
    """Save the learner's RNG implementation and bits without changing its stream.

    Built-in learner states have one top-level ``rng`` field. Flax already
    handles their other arrays, but typed JAX keys cannot be converted to NumPy.
    Legacy uint32 keys retain the original Flax byte format.
    """
    state_dict = serialization.to_state_dict(state)
    if jnp.issubdtype(state.rng.dtype, jax.dtypes.prng_key):
        state_dict["rng"] = {
            "key_data": jax.random.key_data(state.rng),
            "implementation": str(jax.random.key_impl(state.rng)),
        }
    return serialization.msgpack_serialize(state_dict, in_place=True)


def restore_learner_state(template: Any, checkpoint: bytes) -> Any:
    """Restore both typed-key snapshots and existing legacy-key snapshots.

    A typed key uses the saved implementation, not the current JAX default or
    the template's key type. Ordinary parameters retain Flax's host-array restore.
    """
    state_dict = cast(dict[str, Any], serialization.msgpack_restore(checkpoint))
    saved_key = state_dict["rng"]
    if isinstance(saved_key, dict):
        state_dict["rng"] = jax.random.wrap_key_data(
            saved_key["key_data"], impl=saved_key["implementation"]
        )
    return serialization.from_state_dict(template, state_dict)
