"""Focused evidence for the reusable implicit-function boundary."""

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.numerics.implicit import attach_implicit_vjp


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
