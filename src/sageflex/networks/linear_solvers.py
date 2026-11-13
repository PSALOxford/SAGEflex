"""Explicit names and lazy loading for sparse linear solvers."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType

import jax
import jax.numpy as jnp
import scipy.sparse as sp


SPARSE_LINEAR_SOLVERS = (
    "native_gmres",
    "native_bicgstab",
    "spineax_cudss",
    "sparsax_klu",
)


def load_sparsax() -> ModuleType:
    """Load the CPU KLU backend without changing the JAX device."""
    if jax.default_backend() != "cpu":
        raise RuntimeError(
            "sparsax_klu is CPU-only. Select JAX_PLATFORMS=cpu; "
            "use spineax_cudss for NVIDIA GPUs."
        )
    return importlib.import_module("sparsax")


def make_sparsax_solve(matrix: sp.csr_matrix | sp.csc_matrix) -> Callable:
    """Bind a fixed sparse complex matrix to a CPU real-block KLU solve.

    The equivalent system is [[Re A, -Im A], [Im A, Re A]]. sparsax caches
    the symbolic analysis and numeric factors by matrix contents. No factor
    token escapes this function or enters an environment's physical state.
    """
    sparsax = load_sparsax()
    real_block = sp.coo_matrix(
        sp.bmat([[matrix.real, -matrix.imag], [matrix.imag, matrix.real]])
    )
    real_block.sum_duplicates()
    real_block.eliminate_zeros()
    rows = jnp.asarray(real_block.row, dtype=jnp.int32)
    columns = jnp.asarray(real_block.col, dtype=jnp.int32)
    coefficients = jnp.asarray(real_block.data, dtype=jnp.float64)
    dimension = matrix.shape[0]

    def solve(right_hand_side):
        real_rhs = jnp.concatenate([right_hand_side.real, right_hand_side.imag])
        solution = sparsax.lu_solve(rows, columns, coefficients, real_rhs)
        return solution[:dimension] + 1j * solution[dimension:]

    return solve


def require_sparse_linear_solver(value: object, field_name: str) -> str:
    """Validate one researcher-visible sparse linear solver name."""
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a string.")
    if value not in SPARSE_LINEAR_SOLVERS:
        choices = ", ".join(repr(name) for name in SPARSE_LINEAR_SOLVERS)
        raise ValueError(
            f"{field_name} must be one of {choices}; received {value!r}."
        )
    return value


def load_spineax_cudss() -> ModuleType:
    """Load the optional NVIDIA cuDSS adapter only when explicitly selected."""
    devices = jax.devices()
    platform_version = (
        "" if not devices else str(devices[0].client.platform_version).lower()
    )
    if jax.default_backend() != "gpu" or "cuda 13" not in platform_version:
        raise RuntimeError(
            "spineax_cudss requires Linux, an NVIDIA Turing-or-newer GPU, "
            "and the CUDA 13 JAX backend. Install the optional backend with "
            "`uv sync --extra cuda13-spineax`, then select the solver again. "
            "SAGEflex does not silently fall back to a different numerical "
            "method."
        )
    try:
        cudss = importlib.import_module("spineax.cudss")
    except (ImportError, RuntimeError) as error:
        raise ImportError(
            "spineax_cudss requires Linux, an NVIDIA Turing-or-newer GPU, "
            "CUDA 13, and the optional SAGEflex dependency. Install it with "
            "`uv sync --extra cuda13-spineax`, then select the solver again. "
            "SAGEflex does not silently fall back to a different numerical "
            "method."
        ) from error
    return cudss
