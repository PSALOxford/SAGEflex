"""Implicit differentiation for an already converged real-valued root.

For ``residual(root, parameters) == 0``, the backward rule solves

``(d residual / d root).T @ adjoint = output_cotangent``

and returns ``-(d residual / d parameters).T @ adjoint``.  The caller owns
the forward nonlinear solve and the linear-solver implementation; this module
only makes the implicit-function equation explicit. Native Krylov adjoints
use a configurable approximate solve. All backends clear nonfinite adjoint
components and retain failed-forward checks, without a posterior
adjoint residual check.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp


ResidualFunction = Callable[[jax.Array, Any, Any], jax.Array]
TransposeSolve = Callable[
    [Callable[[jax.Array], jax.Array], jax.Array, jax.Array, Any, Any, Any],
    jax.Array,
]

DEFAULT_NATIVE_ADJOINT_TOLERANCE = 1.0e-2
DEFAULT_NATIVE_ADJOINT_REGULARIZATION = 1.0e-5


def solve_krylov_adjoint(
    linear_solve: Callable[..., tuple[jax.Array, Any]],
    apply_transpose_jacobian: Callable[[jax.Array], jax.Array],
    output_cotangent: jax.Array,
    _root: jax.Array,
    _parameters: Any,
    _model_context: Any,
    _solver_context: Any,
    *,
    relative_tolerance: float = DEFAULT_NATIVE_ADJOINT_TOLERANCE,
    regularization: float = DEFAULT_NATIVE_ADJOINT_REGULARIZATION,
) -> jax.Array:
    """Solve ``(J.T + regularization I) adjoint = cotangent``.

    The caller binds its existing iteration limit and GMRES restart to
    ``linear_solve``. Relative tolerance defaults to 1e-2 and regularization
    to 1e-5. These construction-time settings affect only native backward
    solves, not forward PF, direct solvers or unrolled differentiation.
    """
    def regularized_jacobian(vector: jax.Array) -> jax.Array:
        return apply_transpose_jacobian(vector) + regularization * vector

    adjoint, _ = linear_solve(
        regularized_jacobian,
        output_cotangent,
        tol=relative_tolerance,
        atol=0.0,
    )
    return adjoint


@partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def attach_implicit_vjp(
    residual_function: ResidualFunction,
    transpose_solve: TransposeSolve,
    root: jax.Array,
    parameters: Any,
    model_context: Any,
    solver_context: Any,
    forward_is_converged: jax.Array,
    adjoint_diagnostic: jax.Array | None = None,
) -> jax.Array:
    """Return ``root`` unchanged and replace its backward rule with the IFT.

    ``root`` and the residual must use explicit real coordinates. Complex,
    non-holomorphic models should convert real and imaginary components before
    this boundary. ``solver_context`` carries numerical state such as a direct
    factor token; it is never treated as a differentiable scientific input.
    The ``parameters`` pytree may include integer or Boolean metadata;
    those leaves retain JAX's nondifferentiable ``float0`` zero cotangents.
    Finite adjoints are accepted without a posterior residual check.
    Failed forward solves still produce invalid gradients.
    Nonfinite adjoint components become zero. An optional zero scalar
    ``adjoint_diagnostic`` receives a diagnostic cotangent of one when any raw
    component was nonfinite. This is a first-order report, not a physical
    derivative, and does not change the solved root.
    """
    return root


def _attach_implicit_vjp_forward(
    residual_function: ResidualFunction,
    transpose_solve: TransposeSolve,
    root: jax.Array,
    parameters: Any,
    model_context: Any,
    solver_context: Any,
    forward_is_converged: jax.Array,
    adjoint_diagnostic: jax.Array | None,
) -> tuple[jax.Array, tuple[Any, ...]]:
    return root, (
        root,
        parameters,
        model_context,
        solver_context,
        forward_is_converged,
        adjoint_diagnostic,
    )


def _attach_implicit_vjp_backward(
    residual_function: ResidualFunction,
    transpose_solve: TransposeSolve,
    saved: tuple[Any, ...],
    output_cotangent: jax.Array,
) -> tuple[Any, ...]:
    (
        root,
        parameters,
        model_context,
        solver_context,
        forward_is_converged,
        adjoint_diagnostic,
    ) = saved

    def residual_from_root(root_value: jax.Array) -> jax.Array:
        return residual_function(root_value, parameters, model_context)

    _, root_pullback = jax.vjp(residual_from_root, root)

    def apply_transpose_jacobian(vector: jax.Array) -> jax.Array:
        return root_pullback(vector)[0]

    adjoint = transpose_solve(
        apply_transpose_jacobian,
        output_cotangent,
        root,
        parameters,
        model_context,
        solver_context,
    )
    nonfinite = ~jnp.isfinite(adjoint)
    had_nonfinite = jnp.any(nonfinite)
    adjoint = jnp.where(nonfinite, jnp.zeros_like(adjoint), adjoint)
    derivative_is_valid = jnp.all(
        jnp.stack(
            (
                jnp.asarray(forward_is_converged, dtype=jnp.bool_),
                jnp.all(jnp.isfinite(root)),
                jnp.all(jnp.isfinite(output_cotangent)),
                jnp.all(jnp.isfinite(adjoint)),
            )
        )
    )
    adjoint = jnp.where(
        derivative_is_valid,
        adjoint,
        jnp.full_like(adjoint, jnp.nan),
    )

    def residual_from_parameters(parameter_values: Any) -> jax.Array:
        return residual_function(root, parameter_values, model_context)

    _, parameter_pullback = jax.vjp(residual_from_parameters, parameters)
    # Apply the IFT minus sign before the pullback to preserve float0 cotangents
    # for integer and Boolean parameter leaves.
    parameter_cotangent = parameter_pullback(-adjoint)[0]
    return (
        jnp.zeros_like(root),
        parameter_cotangent,
        None,
        None,
        None,
        None if adjoint_diagnostic is None else had_nonfinite.astype(adjoint_diagnostic.dtype),
    )


attach_implicit_vjp.defvjp(
    _attach_implicit_vjp_forward,
    _attach_implicit_vjp_backward,
)
