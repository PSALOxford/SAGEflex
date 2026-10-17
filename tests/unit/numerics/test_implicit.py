"""Focused evidence for the reusable implicit-function boundary."""

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.networks.implicit import attach_implicit_vjp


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
