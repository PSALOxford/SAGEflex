"""Implicit differentiation for an already converged real-valued root.

For ``residual(root, parameters) == 0``, the backward rule solves

``(d residual / d root).T @ adjoint = output_cotangent``

and returns ``-(d residual / d parameters).T @ adjoint``.  The caller owns
the forward nonlinear solve and the linear-solver implementation; this module
only makes the implicit-function equation explicit and checks its result.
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


@partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def attach_implicit_vjp(
    residual_function: ResidualFunction,
    transpose_solve: TransposeSolve,
    root: jax.Array,
    parameters: Any,
    model_context: Any,
    solver_context: Any,
    forward_is_converged: jax.Array,
    relative_tolerance: float,
    absolute_tolerance: float,
) -> jax.Array:
    """Return ``root`` unchanged and replace its backward rule with the IFT.

    ``root`` and the residual must use explicit real coordinates. Complex,
    non-holomorphic models should convert real and imaginary components before
    this boundary. ``solver_context`` carries numerical state such as a direct
    factor token; it is never treated as a differentiable scientific input.
    The ``parameters`` pytree may include integer or Boolean metadata;
    those leaves retain JAX's nondifferentiable ``float0`` zero cotangents.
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
    relative_tolerance: float,
    absolute_tolerance: float,
) -> tuple[jax.Array, tuple[Any, ...]]:
    return root, (
        root,
        parameters,
        model_context,
        solver_context,
        forward_is_converged,
        relative_tolerance,
        absolute_tolerance,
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
        relative_tolerance,
        absolute_tolerance,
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
    adjoint_residual = apply_transpose_jacobian(adjoint) - output_cotangent
    residual_limit = (
        jnp.asarray(absolute_tolerance, dtype=output_cotangent.dtype)
        + jnp.asarray(relative_tolerance, dtype=output_cotangent.dtype)
        * jnp.maximum(jnp.linalg.norm(output_cotangent), 1.0)
    )
    derivative_is_valid = jnp.all(
        jnp.stack(
            (
                jnp.asarray(forward_is_converged, dtype=jnp.bool_),
                jnp.all(jnp.isfinite(root)),
                jnp.all(jnp.isfinite(output_cotangent)),
                jnp.all(jnp.isfinite(adjoint)),
                jnp.linalg.norm(adjoint_residual) <= residual_limit,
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
        None,
        None,
    )


attach_implicit_vjp.defvjp(
    _attach_implicit_vjp_forward,
    _attach_implicit_vjp_backward,
)
