"""Explicit numerical precision required by the built-in power-flow solvers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


POWER_FLOW_REAL_DTYPE = jnp.float64
POWER_FLOW_COMPLEX_DTYPE = jnp.complex128
POWER_FLOW_COMPLEX_NUMPY_DTYPE = np.complex128


def require_power_flow_x64() -> None:
    """Enable the process-wide x64 mode required before solver construction."""
    if not bool(jax.config.jax_enable_x64):
        try:
            jax.config.update("jax_enable_x64", True)
        except Exception as error:
            raise RuntimeError(
                "The built-in distribution and transmission power-flow "
                "solvers require JAX x64. Configure x64 before constructing "
                "the network."
            ) from error
    if not bool(jax.config.jax_enable_x64):
        raise RuntimeError(
            "The built-in power-flow solvers require jax_enable_x64=True."
        )
