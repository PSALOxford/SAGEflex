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
            residual, transpose_solve, root, parameters, (), (), True,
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
    """Do not reject a finite adjoint, but keep failed physical solves visible."""
    def residual(root, parameter, context):
        return 2.0 * root - parameter

    def approximate_solve(apply, cotangent, root, parameter, context, solver_context):
        return 0.45 * cotangent

    def loss(parameter, is_converged):
        root = jax.lax.stop_gradient(parameter / 2.0)
        return jnp.sum(attach_implicit_vjp(
            residual, approximate_solve, root, parameter, (), (),
            is_converged,
        ))

    parameter = jnp.asarray([4.0, 8.0], dtype=jnp.float32)
    approximate = jax.jit(jax.grad(lambda p: loss(p, True)))(parameter)
    failed = jax.jit(jax.grad(lambda p: loss(p, False)))(parameter)
    np.testing.assert_allclose(approximate, 0.45, rtol=1e-6)
    assert bool(jnp.isnan(failed).all())


def test_nan_adjoint_components_clear_without_bypassing_validity_checks():
    """Clear nonfinite adjoints; preserve nonfinite inputs and forward failure."""
    def residual(root, parameter, context):
        return root - parameter

    def loss(parameter, raw_adjoint, cotangent, is_converged):
        def transpose_solve(apply, cotangent, root, parameter, context, solver_context):
            return raw_adjoint

        root = jax.lax.stop_gradient(parameter)
        solved = attach_implicit_vjp(
            residual, transpose_solve, root, parameter, (), (),
            is_converged,
        )
        return jnp.vdot(cotangent, solved)

    parameter = jnp.asarray([3., 4.], dtype=jnp.float32)
    raw_adjoint = jnp.asarray([jnp.nan, 2.], dtype=jnp.float32)
    gradient = jax.jit(jax.grad(loss))
    np.testing.assert_array_equal(
        gradient(parameter, raw_adjoint, jnp.asarray([1., 2.]), True),
        np.asarray([0., 2.]),
    )
    assert bool(jnp.isnan(gradient(
        parameter, raw_adjoint, jnp.asarray([0., 2.]), False,
    )).all())
    np.testing.assert_array_equal(gradient(
        parameter, jnp.asarray([jnp.inf, 2.], dtype=parameter.dtype),
        jnp.asarray([1., 2.]), True,
    ), np.asarray([0., 2.]))
    assert bool(jnp.isnan(gradient(
        jnp.asarray([jnp.nan, 4.], dtype=parameter.dtype),
        jnp.ones_like(parameter), jnp.ones_like(parameter), True,
    )).all())
    assert bool(jnp.isnan(gradient(
        parameter, jnp.ones_like(parameter),
        jnp.asarray([jnp.inf, 2.], dtype=parameter.dtype), True,
    )).all())


def test_adjoint_diagnostic_counts_active_rollouts_before_nonfinite_clearing():
    """Keep finite components and report each affected active row once."""
    def residual(root, parameter, context):
        return root - parameter

    def loss(parameter, diagnostic, raw_adjoint, active):
        def solve(apply, cotangent, root, parameter, context, solver_context):
            return context
        def step(total, unused):
            root = attach_implicit_vjp(residual, solve, parameter, parameter,
                raw_adjoint, (), True, diagnostic * active)
            return total + root.sum(), None
        return jax.lax.scan(jax.checkpoint(step), jnp.float32(0), None, length=2)[0]

    parameters = jnp.ones((3, 4), dtype=jnp.float32)
    raw = jnp.asarray([[1., 2., 3., 4.], [1., jnp.nan, jnp.inf, -jnp.inf],
        [jnp.nan, jnp.inf, -jnp.inf, 4.]], dtype=jnp.float32)
    differentiate = jax.jit(jax.vmap(jax.grad(loss, argnums=(0, 1))))
    gradients, anomalies = differentiate(parameters, jnp.zeros(3, jnp.float32), raw,
        jnp.asarray([1., 1., 0.], dtype=jnp.float32))
    np.testing.assert_array_equal(gradients, [[2., 4., 6., 8.], [2., 0., 0., 0.], [0., 0., 0., 8.]])
    np.testing.assert_array_equal(anomalies, [0., 2., 0.])
    np.testing.assert_allclose(jnp.mean(anomalies > 0), 1/3)


@pytest.mark.parametrize("linear_solve", (gmres, bicgstab))
@pytest.mark.parametrize("options,regularization", (({}, 1e-5),
    ({"relative_tolerance": 1e-6, "regularization": 2e-3}, 2e-3)))
def test_native_implicit_gradient_uses_regularized_adjoint(linear_solve, options, regularization):
    """Both native backends preserve defaults and honor explicit damping."""
    coefficient = 1e-4

    def residual(root, parameter, context):
        return coefficient * root - parameter

    transpose_solve = partial(
        solve_krylov_adjoint, partial(linear_solve, maxiter=100),
        **options,
    )

    def loss(parameter):
        root = jax.lax.stop_gradient(parameter / coefficient)
        return jnp.sum(attach_implicit_vjp(
            residual, transpose_solve, root, parameter, (), (), True,
        ))

    parameter = jnp.asarray([1., 2.], dtype=jnp.float32)
    gradient = jax.jit(jax.grad(loss))(parameter)
    np.testing.assert_allclose(gradient, 1. / (coefficient + regularization), rtol=1e-5)


@pytest.mark.parametrize("linear_solve", (gmres, bicgstab))
def test_native_adjoint_tolerance_controls_linear_residual(linear_solve):
    """Tightening tolerance must reach the native solver, not just metadata."""
    diagonal = jnp.asarray([1., 4., 10.], dtype=jnp.float32)

    def residual(root, parameter, context):
        return diagonal * root - parameter

    def loss(parameter, tolerance):
        solve = partial(solve_krylov_adjoint, partial(linear_solve, maxiter=100),
            relative_tolerance=tolerance, regularization=0.)
        root = jax.lax.stop_gradient(parameter / diagonal)
        return jnp.sum(attach_implicit_vjp(
            residual, solve, root, parameter, (), (), True,
        ))

    parameter = jnp.ones(3, dtype=jnp.float32)
    loose = jax.jit(jax.grad(lambda p: loss(p, .5)))(parameter)
    tight = jax.jit(jax.grad(lambda p: loss(p, 1e-7)))(parameter)
    assert jnp.linalg.norm(diagonal * tight - 1.) < jnp.linalg.norm(diagonal * loose - 1.)
    np.testing.assert_allclose(tight, 1. / diagonal, rtol=1e-5)
