"""Focused evidence for the reusable implicit-function boundary."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.sparse.linalg import bicgstab, gmres

from sageflex.networks.implicit import attach_implicit_vjp, solve_krylov_adjoint


def test_implicit_vjp_matches_scalar_root_derivative_and_rejects_failure():
    """Protect the IFT sign and the failed-forward gradient boundary."""

    def residual(root, parameter, model_context):
        del model_context
        return root**2 - parameter

    def transpose_solve(
        apply_transpose_jacobian,
        output_cotangent,
        root,
        parameter,
        model_context,
        solver_context,
    ):
        del parameter, model_context, solver_context
        return output_cotangent / (2.0 * root)

    def solved_root(parameter, forward_is_converged):
        root = jax.lax.stop_gradient(jnp.sqrt(parameter))[None]
        return attach_implicit_vjp(
            residual,
            transpose_solve,
            root,
            parameter,
            (),
            (),
            forward_is_converged,
            1.0e-10,
            1.0e-12,
        )[0]

    parameter = jnp.asarray(4.0)
    gradient = jax.grad(lambda value: solved_root(value, True))(parameter)
    failed_gradient = jax.grad(
        lambda value: solved_root(value, False)
    )(parameter)

    np.testing.assert_allclose(gradient, 0.25, rtol=1.0e-6)
    assert bool(jnp.isnan(failed_gradient))


def test_implicit_vjp_preserves_zero_cotangents_for_integer_and_boolean_parameters():
    """Discrete model metadata must not prevent differentiation of real inputs."""
    def reference_root(parameters):
        return jnp.sqrt(jnp.where(
            parameters["enabled"],
            parameters["gain"] * parameters["counts"],
            jnp.float32(1.0),
        ))

    def residual(root, parameters, context):
        del context
        return root**2 - jnp.where(
            parameters["enabled"],
            parameters["gain"] * parameters["counts"],
            jnp.float32(1.0),
        )

    def transpose_solve(apply, cotangent, root, parameters, context, solver_context):
        del apply, parameters, context, solver_context
        return cotangent / (2.0 * root)

    def implicit_loss(parameters):
        root = jax.lax.stop_gradient(reference_root(parameters))
        return jnp.sum(attach_implicit_vjp(
            residual, transpose_solve, root, parameters, (), (), True, 1e-5, 1e-6,
        ))

    parameters = {
        "gain": jnp.asarray(4.0, dtype=jnp.float32),
        "counts": jnp.asarray([2, 3, 4], dtype=jnp.int32),
        "enabled": jnp.asarray([True, False, True]),
    }
    reference_gradient = jax.grad(lambda p: jnp.sum(reference_root(p)), allow_int=True)
    implicit_gradient = jax.grad(implicit_loss, allow_int=True)
    expected = reference_gradient(parameters)
    for differentiate in (implicit_gradient, jax.jit(implicit_gradient)):
        actual = differentiate(parameters)
        np.testing.assert_allclose(actual["gain"], expected["gain"], rtol=1e-6)
        for field in ("counts", "enabled"):
            assert actual[field].dtype == jax.dtypes.float0
            np.testing.assert_array_equal(actual[field], expected[field])

    batched = jax.tree.map(lambda array: jnp.stack((array, array)), parameters)
    batched["gain"] = jnp.asarray([1.0, 4.0], dtype=jnp.float32)
    actual = jax.jit(jax.vmap(implicit_gradient))(batched)
    expected = jax.vmap(reference_gradient)(batched)
    np.testing.assert_allclose(actual["gain"], expected["gain"], rtol=1e-6)


def test_approximate_adjoint_accepts_finite_solve_but_not_failed_forward():
    """An explicit approximate policy must not hide a failed physical solve."""
    def residual(root, parameter, context):
        return 2.0 * root - parameter

    def approximate_solve(apply, cotangent, root, parameter, context, solver_context):
        return 0.45 * cotangent

    def loss(parameter, is_converged, tolerance):
        root = jax.lax.stop_gradient(parameter / 2.0)
        return jnp.sum(attach_implicit_vjp(
            residual, approximate_solve, root, parameter, (), (),
            is_converged, tolerance, 1e-12,
        ))

    parameter = jnp.asarray([4.0, 8.0], dtype=jnp.float32)
    approximate = jax.jit(jax.grad(lambda p: loss(p, True, None)))(parameter)
    strict = jax.grad(lambda p: loss(p, True, 1e-9))(parameter)
    failed = jax.jit(jax.grad(lambda p: loss(p, False, None)))(parameter)
    np.testing.assert_allclose(approximate, 0.45, rtol=1e-6)
    assert bool(jnp.isnan(strict).all())
    assert bool(jnp.isnan(failed).all())


def test_nan_adjoint_components_clear_without_bypassing_validity_checks():
    """Clear only NaNs; preserve Inf, forward failure and direct residual checks."""
    def residual(root, parameter, context):
        return root - parameter

    def loss(parameter, raw_adjoint, cotangent, is_converged, tolerance):
        def transpose_solve(apply, cotangent, root, parameter, context, solver_context):
            return raw_adjoint

        root = jax.lax.stop_gradient(parameter)
        solved = attach_implicit_vjp(
            residual, transpose_solve, root, parameter, (), (),
            is_converged, tolerance, 1e-12,
        )
        return jnp.vdot(cotangent, solved)

    parameter = jnp.asarray([3., 4.], dtype=jnp.float32)
    raw_adjoint = jnp.asarray([jnp.nan, 2.], dtype=jnp.float32)
    gradient = jax.jit(jax.grad(loss))
    np.testing.assert_array_equal(
        gradient(parameter, raw_adjoint, jnp.asarray([1., 2.]), True, None),
        np.asarray([0., 2.]),
    )
    # The cleared component also passes a direct check when its true RHS is zero.
    np.testing.assert_array_equal(
        gradient(parameter, raw_adjoint, jnp.asarray([0., 2.]), True, 1e-9),
        np.asarray([0., 2.]),
    )
    assert bool(jnp.isnan(gradient(
        parameter, raw_adjoint, jnp.asarray([1., 2.]), True, 1e-9,
    )).all())
    assert bool(jnp.isnan(gradient(
        parameter, raw_adjoint, jnp.asarray([0., 2.]), False, None,
    )).all())
    assert bool(jnp.isnan(gradient(
        parameter, jnp.asarray([jnp.inf, 2.], dtype=parameter.dtype),
        jnp.asarray([1., 2.]), True, None,
    )).all())


@pytest.mark.parametrize("linear_solve", (gmres, bicgstab))
def test_native_implicit_gradient_uses_regularized_adjoint(linear_solve):
    """Both native backends solve the fixed damped system through the public VJP."""
    coefficient = 1e-4

    def residual(root, parameter, context):
        return coefficient * root - parameter

    transpose_solve = partial(
        solve_krylov_adjoint, partial(linear_solve, maxiter=100),
    )

    def loss(parameter):
        root = jax.lax.stop_gradient(parameter / coefficient)
        return jnp.sum(attach_implicit_vjp(
            residual, transpose_solve, root, parameter, (), (), True, None, 0.,
        ))

    parameter = jnp.asarray([1., 2.], dtype=jnp.float32)
    gradient = jax.jit(jax.grad(loss))(parameter)
    np.testing.assert_allclose(gradient, 1. / (coefficient + 1e-5), rtol=1e-5)
