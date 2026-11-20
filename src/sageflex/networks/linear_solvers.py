"""Explicit names and lazy loading for sparse linear solvers."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from types import ModuleType

import jax
import jax.numpy as jnp
from jax.ref import new_ref
import scipy.sparse as sp


SPARSE_LINEAR_SOLVERS = (
    "native_gmres",
    "native_bicgstab",
    "spineax_cudss",
    "sparsax_klu",
)

TRANSMISSION_LINEAR_SOLVERS = (*SPARSE_LINEAR_SOLVERS, "native_lu")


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


def require_sparse_linear_solver(
    value: object, field_name: str, solvers: tuple[str, ...] = SPARSE_LINEAR_SOLVERS,
) -> str:
    """Validate one researcher-visible sparse linear solver name."""
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a string.")
    if value not in solvers:
        choices = ", ".join(repr(name) for name in solvers)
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


@jax.custom_batching.custom_vmap
def _bind_cudss_factor_cache(factor_cache):
    """Keep the backward-only Ref live in a primal-only compiled call.

    JAX cannot lower a closed Ref used only by a custom VJP's backward rule.
    This zero update registers its effect without preparing any Jacobian.
    """
    factor_cache.addupdate(jnp.zeros(factor_cache.shape, factor_cache.dtype))
    return jnp.int32(0)


@_bind_cudss_factor_cache.def_vmap
def _bind_factor_cache_batch(axis_size, in_batched, factor_cache):
    return _bind_cudss_factor_cache(factor_cache), False


@jax.custom_vjp
def bind_cudss_factor_cache(factor_cache, parameters):
    """Bind a reverse-only cache in plain forward JIT, not during linearization."""
    _bind_cudss_factor_cache(factor_cache)
    return parameters


bind_cudss_factor_cache.defvjp(
    lambda factor_cache, parameters: (parameters, ()),
    lambda saved, cotangent: (None, cotangent),
)


def make_cudss_refactor_solve(offsets, columns, dimension, device_id=0):
    """Bind one sparse pattern to a retained-factor complete linear solve.

    The two-int JAX Ref stores the latest opaque factor ID and batch size.
    Pass it explicitly through the IFT boundary. Only reverse mode changes
    its values; plain forward JIT binds it with a zero update.
    Every call refactorizes current coefficients before solving. No previous
    operating-point solution or matrix values are used as current physics.
    """
    cudss = load_spineax_cudss()
    with jax.default_device(jax.devices("gpu")[device_id]):
        factor_cache = new_ref(
            jnp.zeros(2, jnp.int32), kind="no_grad_no_remat",
        )
    nonzeros = columns.shape[0]

    @jax.custom_batching.custom_vmap
    def solve(coefficients, right_hand_side, factor_cache):
        batch_size = coefficients.size // nonzeros
        if batch_size == 1:
            coefficients = coefficients.reshape(nonzeros)
            rhs = right_hand_side.reshape(dimension)
        else:
            coefficients = coefficients.reshape(batch_size, nonzeros)
            rhs = right_hand_side.reshape(batch_size, dimension)
        previous = factor_cache[...]

        def initialize(coefficients):
            analysis = cudss.analyze(
                coefficients, offsets, columns,
                mtype_id="general", mview_id="full", device_id=device_id,
            )
            return cudss.factorize(analysis, coefficients)

        def refactor(coefficients):
            # This token header is used only to request a numerical update.
            # refactorize consumes the ID and receives all current values.
            refactor_header = cudss.FactorToken(
                id=previous[:1], values=coefficients,
                offsets=offsets, columns=columns,
                phase="factorized", kind="single" if batch_size == 1 else "pbatch",
                dtype=coefficients.dtype, n=dimension, nnz=nonzeros,
                batch_size=batch_size, mtype_id=0, mview_id=0,
                device_id=device_id, reordering_id=0, memory_id=0,
            )
            return cudss.refactorize(refactor_header, coefficients)

        with jax.disable_jit(False):
            factor = jax.lax.cond(
                previous[1] == batch_size, refactor, initialize, coefficients,
            )
            solution = cudss.solve(factor, rhs)
        # Publish the new ID after this solve, before another call consumes it.
        solution, factor_id = jax.lax.optimization_barrier((solution, factor.id))
        factor_cache[...] = jnp.stack((factor_id[0], jnp.int32(batch_size)))
        return solution.reshape(right_hand_side.shape)

    @solve.def_vmap
    def solve_batch(axis_size, in_batched, coefficients, right_hand_side, factor_cache):
        if not in_batched[0]:
            coefficients = jnp.broadcast_to(coefficients, (axis_size,) + coefficients.shape)
        if not in_batched[1]:
            right_hand_side = jnp.broadcast_to(right_hand_side, (axis_size,) + right_hand_side.shape)
        return solve(coefficients, right_hand_side, factor_cache), True

    return solve, factor_cache


def make_cudss_solve(factor, transpose_factor) -> Callable:
    """Bind a fixed matrix solve and its complex-transpose RHS pullback.

    The matrix is constant. Only the RHS is differentiable. Keep the backend
    FFI compiled when the surrounding physical equations run with JIT disabled.
    """
    cudss = load_spineax_cudss()

    @jax.custom_vjp
    def solve(right_hand_side):
        with jax.disable_jit(False):
            return cudss.solve(factor, right_hand_side)

    def solve_forward(right_hand_side):
        return solve(right_hand_side), ()

    def solve_backward(_saved, cotangent):
        with jax.disable_jit(False):
            return (cudss.solve(transpose_factor, cotangent),)

    solve.defvjp(solve_forward, solve_backward)
    return solve


def copy_cudss_factor_to_device(factor, device):
    """Create the same numerical factor in another CUDA device's context.

    Host construction only. Factor IDs and workspace are device-local; moving
    the old ID array does not move its cuDSS factorization.
    """
    cudss = load_spineax_cudss()
    with jax.default_device(device):
        coefficients = jax.device_put(factor.values, device)
        offsets = jax.device_put(factor.offsets, device)
        columns = jax.device_put(factor.columns, device)
        analysis = cudss.analyze(
            coefficients, offsets, columns,
            device_id=device.local_hardware_id,
            mtype_id=factor.mtype_id, mview_id=factor.mview_id,
            reordering=factor.reordering_id, memory=factor.memory_id,
        )
        return cudss.factorize(analysis, coefficients)
