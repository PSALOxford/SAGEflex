"""Explicit names and lazy loading for sparse linear solvers."""

from __future__ import annotations

import importlib
from types import ModuleType

import jax


SPARSE_LINEAR_SOLVERS = (
    "native_gmres",
    "native_bicgstab",
    "spineax_cudss",
)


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
