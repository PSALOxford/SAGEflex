"""Sparse Newton-Raphson AC transmission power-flow utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from copy import copy
from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.custom_batching import custom_vmap
from jax.experimental import sparse as jsparse

from sageflex.networks.implicit import (
    DEFAULT_NATIVE_ADJOINT_REGULARIZATION, DEFAULT_NATIVE_ADJOINT_TOLERANCE,
    attach_implicit_vjp, solve_krylov_adjoint,
)
from sageflex.networks.linear_solvers import (
    copy_cudss_factor_to_device, load_spineax_cudss, load_sparsax,
)
from sageflex.networks.native_lu import TransmissionLU, apply_row_pivots
from .precision import POWER_FLOW_REAL_DTYPE, require_power_flow_x64

_SPARSE_DOT_DIMS = (((1,), (0,)), ((), ()))
_ADJOINT_MAX_ITERATIONS = 200
_ADJOINT_RESTART = 30


def _to_coo_arrays(ybus) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    if hasattr(ybus, "tocoo"):
        y_coo = ybus.tocoo(copy=True)
        y_coo.sum_duplicates()
        return (
            np.asarray(y_coo.row, dtype=np.int32),
            np.asarray(y_coo.col, dtype=np.int32),
            np.asarray(y_coo.data),
            int(ybus.shape[0]),
        )

    y_dense = np.asarray(ybus)
    row, col = np.nonzero(y_dense)
    return row.astype(np.int32), col.astype(np.int32), y_dense[row, col], int(y_dense.shape[0])


def _ybus_matvec_sparse(ybus_real_sparse, ybus_imag_sparse, v_complex):
    i_real = jsparse.bcoo_dot_general(
        ybus_real_sparse,
        v_complex,
        dimension_numbers=_SPARSE_DOT_DIMS,
    )
    i_imag = jsparse.bcoo_dot_general(
        ybus_imag_sparse,
        v_complex,
        dimension_numbers=_SPARSE_DOT_DIMS,
    )
    return i_real + 1j * i_imag


def calc_mismatch(
    x_free,
    v_mag_base,
    theta_base,
    ybus_real_sparse,
    ybus_imag_sparse,
    p_inj,
    q_inj,
    p_idx,
    q_idx,
):
    n_p = p_idx.shape[0]
    theta_free = x_free[:n_p]
    v_free = x_free[n_p:]

    theta = theta_base.at[p_idx].set(theta_free)
    v_mag = v_mag_base.at[q_idx].set(v_free)
    v_complex = v_mag * jnp.exp(1j * theta)
    i_complex = _ybus_matvec_sparse(ybus_real_sparse, ybus_imag_sparse, v_complex)
    s_calc = v_complex * jnp.conj(i_complex)

    delta_p = jnp.real(s_calc)[p_idx] - p_inj[p_idx]
    delta_q = jnp.imag(s_calc)[q_idx] - q_inj[q_idx]
    return jnp.concatenate([delta_p, delta_q])


def _attach_implicit_transmission_gradient(
    x_free,
    p_inj,
    q_inj,
    v_mag_base,
    theta_base,
    ybus_real_sparse,
    ybus_imag_sparse,
    p_idx,
    q_idx,
    forward_is_converged,
    linear_solver,
    solver_context=(),
    *,
    native_adjoint_tolerance,
    native_adjoint_regularization,
    adjoint_diagnostic=None,
):
    """Keep a solved state while differentiating its power-flow equation."""
    if callable(linear_solver):
        transpose_solve = linear_solver
    else:
        native_solve = {
            "native_gmres": partial(
                jax.scipy.sparse.linalg.gmres,
                restart=_ADJOINT_RESTART,
                maxiter=_ADJOINT_MAX_ITERATIONS,
            ),
            "native_bicgstab": partial(
                jax.scipy.sparse.linalg.bicgstab,
                maxiter=_ADJOINT_MAX_ITERATIONS,
            ),
        }[linear_solver]
        transpose_solve = partial(
            solve_krylov_adjoint, native_solve,
            relative_tolerance=native_adjoint_tolerance,
            regularization=native_adjoint_regularization,
        )
    return attach_implicit_vjp(
        _transmission_residual,
        transpose_solve,
        x_free,
        (p_inj, q_inj),
        (
            v_mag_base,
            theta_base,
            ybus_real_sparse,
            ybus_imag_sparse,
            p_idx,
            q_idx,
        ),
        solver_context,
        forward_is_converged,
        adjoint_diagnostic,
    )


def _transmission_residual(x_free, injections, model_context):
    p_inj, q_inj = injections
    (
        v_mag_base,
        theta_base,
        ybus_real_sparse,
        ybus_imag_sparse,
        p_idx,
        q_idx,
    ) = model_context
    return calc_mismatch(
        x_free,
        v_mag_base,
        theta_base,
        ybus_real_sparse,
        ybus_imag_sparse,
        p_inj,
        q_inj,
        p_idx,
        q_idx,
    )


def _solve_linear_system_jvp(
    jvp_function,
    mismatch,
    tol,
    atol,
    maxiter,
    restart,
    inv_b_prime,
    inv_b_double,
    g_block,
    v_current_p_idx,
    v_current_q_idx,
    n_p,
    linear_solver,
):
    def left_precond(residual):
        r_theta = residual[:n_p]
        r_v = residual[n_p:]
        z_theta = jnp.matmul(inv_b_prime, r_theta / (v_current_p_idx + 1e-8))
        r_v_corr = r_v - jnp.matmul(g_block, z_theta)
        z_v = jnp.matmul(inv_b_double, r_v_corr / (v_current_q_idx + 1e-8))
        return jnp.concatenate([z_theta, z_v], axis=0)

    tol_k = jnp.maximum(jnp.minimum(0.01, jnp.linalg.norm(mismatch, ord=jnp.inf)), tol)
    if linear_solver == "native_gmres":
        dx, _ = jax.scipy.sparse.linalg.gmres(
            jvp_function,
            mismatch,
            tol=tol_k,
            atol=atol,
            restart=restart,
            maxiter=maxiter,
            M=left_precond,
        )
    elif linear_solver == "native_bicgstab":
        dx, _ = jax.scipy.sparse.linalg.bicgstab(
            jvp_function,
            mismatch,
            tol=tol_k,
            atol=atol,
            maxiter=maxiter,
            M=left_precond,
        )
    else:
        raise ValueError(
            "Native Newton updates require linear_solver='native_gmres' or "
            "'native_bicgstab'; the SpineAX path uses its direct update."
        )
    return jnp.where(jnp.all(jnp.isfinite(dx)), dx, jnp.zeros_like(dx))


def _transmission_jacobian_values(
    x_free,
    v_mag_base,
    theta_base,
    ybus_real_sparse,
    ybus_imag_sparse,
    p_idx,
    q_idx,
    equation_buses,
    variable_buses,
    equation_is_active,
    variable_is_angle,
    same_bus,
    conductance_values,
    susceptance_values,
):
    """Evaluate only the structurally nonzero polar Jacobian entries."""
    n_p = p_idx.shape[0]
    theta = theta_base.at[p_idx].set(x_free[:n_p])
    voltage = v_mag_base.at[q_idx].set(x_free[n_p:])
    complex_voltage = voltage * jnp.exp(1j * theta)
    complex_current = _ybus_matvec_sparse(
        ybus_real_sparse,
        ybus_imag_sparse,
        complex_voltage,
    )
    complex_power = complex_voltage * jnp.conj(complex_current)
    angle_difference = theta[equation_buses] - theta[variable_buses]
    return _polar_jacobian_entries(
        voltage, complex_power, jnp.cos(angle_difference), jnp.sin(angle_difference),
        equation_buses, variable_buses, equation_is_active, variable_is_angle,
        same_bus, conductance_values, susceptance_values,
    )


def _polar_jacobian_entries(
    voltage, complex_power, cosine, sine, equation_buses, variable_buses,
    equation_is_active, variable_is_angle, same_bus, conductance_values, susceptance_values,
):
    """Partial derivatives of calculated bus powers with respect to angle and magnitude."""
    active_power = jnp.real(complex_power)
    reactive_power = jnp.imag(complex_power)
    equation_voltage = voltage[equation_buses]
    variable_voltage = voltage[variable_buses]
    active_term = conductance_values * cosine + susceptance_values * sine
    reactive_term = conductance_values * sine - susceptance_values * cosine

    off_diagonal_angle = jnp.where(
        equation_is_active,
        equation_voltage * variable_voltage * reactive_term,
        -equation_voltage * variable_voltage * active_term,
    )
    off_diagonal_voltage = jnp.where(
        equation_is_active,
        equation_voltage * active_term,
        equation_voltage * reactive_term,
    )
    diagonal_angle = jnp.where(
        equation_is_active,
        -reactive_power[equation_buses]
        - susceptance_values * equation_voltage**2,
        active_power[equation_buses]
        - conductance_values * equation_voltage**2,
    )
    diagonal_voltage = jnp.where(
        equation_is_active,
        active_power[equation_buses] / equation_voltage
        + conductance_values * equation_voltage,
        reactive_power[equation_buses] / equation_voltage
        - susceptance_values * equation_voltage,
    )
    angle_derivative = jnp.where(
        same_bus,
        diagonal_angle,
        off_diagonal_angle,
    )
    voltage_derivative = jnp.where(
        same_bus,
        diagonal_voltage,
        off_diagonal_voltage,
    )
    return jnp.where(variable_is_angle, angle_derivative, voltage_derivative)


def _csr_pattern(mask):
    matrix = sp.csr_matrix(mask, dtype=np.float64)
    matrix.eliminate_zeros()
    matrix.sort_indices()
    rows = np.repeat(
        np.arange(mask.shape[0], dtype=np.int32),
        np.diff(matrix.indptr),
    )
    return (
        rows,
        np.asarray(matrix.indices, dtype=np.int32),
        np.asarray(matrix.indptr, dtype=np.int32),
    )


def _make_transmission_cudss_transpose_solve(cudss):
    """Adapt a persistent cuDSS factor to the common implicit-VJP boundary."""

    def transpose_solve(
        apply_transpose_jacobian,
        output_cotangent,
        root,
        parameters,
        model_context,
        solver_context,
    ):
        return cudss.solve(solver_context, output_cotangent)

    return transpose_solve


class TransmissionNRSparse:
    """JAX sparse Newton-Raphson AC power-flow solver."""

    def __init__(
        self,
        Ybus,
        P_inj,
        Q_inj,
        slack_idx,
        pv_idx,
        pq_idx,
        V_mag_init=None,
        Theta_init=None,
        linear_solver="native_gmres",
        native_adjoint_tolerance=DEFAULT_NATIVE_ADJOINT_TOLERANCE,
        native_adjoint_regularization=DEFAULT_NATIVE_ADJOINT_REGULARIZATION,
    ):
        require_power_flow_x64()
        self.n_buses = int(Ybus.shape[0])
        self.real_dtype = POWER_FLOW_REAL_DTYPE
        self.linear_solver = linear_solver
        self.native_adjoint_tolerance = native_adjoint_tolerance
        self.native_adjoint_regularization = native_adjoint_regularization

        self.newton_damping = float(os.getenv("PF_NR_DAMPING", "1.0"))
        self.gmres_tol = float(os.getenv("PF_NR_GMRES_TOL", "1e-8"))
        self.gmres_atol = float(os.getenv("PF_NR_GMRES_ATOL", "0.0"))
        self.gmres_maxiter = max(1, int(os.getenv("PF_NR_GMRES_MAXITER", "200")))
        self.gmres_restart = max(1, int(os.getenv("PF_NR_GMRES_RESTART", "30")))
        self.block_reg = float(os.getenv("PF_NR_BLOCK_REG", "1e-6"))

        if isinstance(slack_idx, int):
            slack_idx = [slack_idx]
        if isinstance(pv_idx, int):
            pv_idx = [pv_idx]
        if isinstance(pq_idx, int):
            pq_idx = [pq_idx]

        del slack_idx
        p_idx_np = np.concatenate(
            [np.asarray(pv_idx, dtype=np.int32), np.asarray(pq_idx, dtype=np.int32)]
        )
        q_idx_np = np.asarray(pq_idx, dtype=np.int32)
        self.p_idx = jax.device_put(jnp.asarray(p_idx_np, dtype=jnp.int32))
        self.q_idx = jax.device_put(jnp.asarray(q_idx_np, dtype=jnp.int32))
        self.n_p = int(p_idx_np.shape[0])

        row, col, data, _ = _to_coo_arrays(Ybus)
        indices = jnp.asarray(np.stack([row, col], axis=1), dtype=jnp.int32)
        self.Ybus_real_sparse = jsparse.BCOO(
            (jnp.asarray(np.real(data), dtype=self.real_dtype), indices),
            shape=(self.n_buses, self.n_buses),
            indices_sorted=False,
            unique_indices=False,
        )
        self.Ybus_imag_sparse = jsparse.BCOO(
            (jnp.asarray(np.imag(data), dtype=self.real_dtype), indices),
            shape=(self.n_buses, self.n_buses),
            indices_sorted=False,
            unique_indices=False,
        )

        # Native Krylov solves use the existing dense block preconditioner.
        # Direct solvers need only sparse Y/Jacobian entries, not inverses.
        self.inv_b_prime = self.inv_b_double = self.G_block = None
        if self.linear_solver in ("native_gmres", "native_bicgstab"):
            ybus_dense = np.asarray(Ybus.toarray() if hasattr(Ybus, "toarray") else Ybus)
            y_imag = np.asarray(np.imag(ybus_dense), dtype=np.float64)
            y_real = np.asarray(np.real(ybus_dense), dtype=np.float64)
            g_block = -y_real[np.ix_(q_idx_np, p_idx_np)]

            b_prime = -y_imag[np.ix_(p_idx_np, p_idx_np)]
            b_prime_reg = b_prime + self.block_reg * np.eye(self.n_p, dtype=b_prime.dtype)
            inv_b_prime = np.linalg.inv(b_prime_reg)

            n_q = int(q_idx_np.shape[0])
            if n_q > 0:
                b_double = -y_imag[np.ix_(q_idx_np, q_idx_np)]
                b_double_reg = b_double + self.block_reg * np.eye(n_q, dtype=b_double.dtype)
                inv_b_double = np.linalg.inv(b_double_reg)
            else:
                inv_b_double = np.zeros((0, 0), dtype=inv_b_prime.dtype)

            self.inv_b_prime = jax.device_put(jnp.asarray(inv_b_prime, dtype=self.real_dtype))
            self.inv_b_double = jax.device_put(jnp.asarray(inv_b_double, dtype=self.real_dtype))
            self.G_block = jax.device_put(jnp.asarray(g_block, dtype=self.real_dtype))
        self.P_inj = jax.device_put(jnp.asarray(P_inj, dtype=self.real_dtype))
        self.Q_inj = jax.device_put(jnp.asarray(Q_inj, dtype=self.real_dtype))

        if V_mag_init is None:
            V_mag_init = np.ones((self.n_buses,), dtype=np.float64)
        if Theta_init is None:
            Theta_init = np.zeros((self.n_buses,), dtype=np.float64)

        self.V_mag_base = jax.device_put(jnp.asarray(V_mag_init, dtype=self.real_dtype))
        self.Theta_base = jax.device_put(jnp.asarray(Theta_init, dtype=self.real_dtype))
        self.x_free_init = jax.device_put(
            jnp.concatenate(
                [self.Theta_base[self.p_idx], self.V_mag_base[self.q_idx]],
                axis=0,
            )
        )
        self.direct_factor_templates = ()
        self.jacobian_rows = None
        self.jacobian_columns = None
        self.jacobian_offsets = None
        self.transpose_rows = None
        self.transpose_columns = None
        self.transpose_offsets = None
        self.transpose_value_indices = None
        self.jacobian_equation_buses = None
        self.jacobian_variable_buses = None
        self.jacobian_equation_is_active = None
        self.jacobian_variable_is_angle = None
        self.jacobian_same_bus = None
        self.jacobian_conductance = None
        self.jacobian_susceptance = None
        self.cudss = None
        self._direct_solve_jit = None
        if self.linear_solver in ("spineax_cudss", "sparsax_klu", "native_lu"):
            y_csr = sp.csr_matrix(Ybus, dtype=np.complex128)
            y_structure = y_csr.copy()
            y_structure.data = np.ones_like(y_structure.data, dtype=bool)
            jacobian_mask = sp.bmat([
                [y_structure[p_idx_np][:, p_idx_np], y_structure[p_idx_np][:, q_idx_np]],
                [y_structure[q_idx_np][:, p_idx_np], y_structure[q_idx_np][:, q_idx_np]],
            ], format="csr")
            jacobian_mask.setdiag(True)
            (
                jacobian_rows,
                jacobian_columns,
                jacobian_offsets,
            ) = _csr_pattern(jacobian_mask)
            (
                transpose_rows,
                transpose_columns,
                transpose_offsets,
            ) = _csr_pattern(jacobian_mask.T)
            forward_position = {
                (int(row_index), int(column_index)): value_index
                for value_index, (row_index, column_index) in enumerate(
                    zip(jacobian_rows, jacobian_columns, strict=True)
                )
            }
            transpose_value_indices = np.asarray(
                [
                    forward_position[(int(column_index), int(row_index))]
                    for row_index, column_index in zip(
                        transpose_rows,
                        transpose_columns,
                        strict=True,
                    )
                ],
                dtype=np.int32,
            )
            reduced_bus_order = np.concatenate([p_idx_np, q_idx_np])
            equation_buses = reduced_bus_order[jacobian_rows]
            variable_buses = reduced_bus_order[jacobian_columns]

            self.direct_identity = jnp.asarray(jacobian_rows == jacobian_columns, self.real_dtype)
            self.jacobian_rows = jax.device_put(
                jnp.asarray(jacobian_rows, dtype=jnp.int32)
            )
            self.jacobian_columns = jax.device_put(
                jnp.asarray(jacobian_columns, dtype=jnp.int32)
            )
            self.jacobian_offsets = jax.device_put(
                jnp.asarray(jacobian_offsets, dtype=jnp.int32)
            )
            self.transpose_rows = jax.device_put(
                jnp.asarray(transpose_rows, dtype=jnp.int32)
            )
            self.transpose_columns = jax.device_put(
                jnp.asarray(transpose_columns, dtype=jnp.int32)
            )
            self.transpose_offsets = jax.device_put(
                jnp.asarray(transpose_offsets, dtype=jnp.int32)
            )
            self.transpose_value_indices = jax.device_put(
                jnp.asarray(transpose_value_indices, dtype=jnp.int32)
            )
            self.jacobian_equation_buses = jax.device_put(
                jnp.asarray(equation_buses, dtype=jnp.int32)
            )
            self.jacobian_variable_buses = jax.device_put(
                jnp.asarray(variable_buses, dtype=jnp.int32)
            )
            self.jacobian_equation_is_active = jax.device_put(
                jnp.asarray(jacobian_rows < self.n_p, dtype=jnp.bool_)
            )
            self.jacobian_variable_is_angle = jax.device_put(
                jnp.asarray(jacobian_columns < self.n_p, dtype=jnp.bool_)
            )
            self.jacobian_same_bus = jax.device_put(
                jnp.asarray(equation_buses == variable_buses, dtype=jnp.bool_)
            )
            self.jacobian_conductance = jax.device_put(
                jnp.asarray(
                    np.asarray(y_csr[equation_buses, variable_buses]).ravel().real,
                    dtype=self.real_dtype,
                )
            )
            self.jacobian_susceptance = jax.device_put(
                jnp.asarray(
                    np.asarray(y_csr[equation_buses, variable_buses]).ravel().imag,
                    dtype=self.real_dtype,
                )
            )
        if self.linear_solver == "native_lu":
            self.native_ybus = jsparse.BCOO(
                (self.Ybus_real_sparse.data + 1j * self.Ybus_imag_sparse.data, indices),
                shape=(self.n_buses, self.n_buses),
            )
            self.native_lu = TransmissionLU.from_pattern(
                jacobian_rows, jacobian_columns, reduced_bus_order,
            )
            if np.array_equal(jacobian_rows, transpose_rows) and np.array_equal(jacobian_columns, transpose_columns):
                self.transpose_lu = self.native_lu
            else:
                self.transpose_lu = TransmissionLU.from_pattern(
                    transpose_rows, transpose_columns, reduced_bus_order,
                )
            self._direct_transpose_solve = self._solve_transpose_direct
        if self.linear_solver == "sparsax_klu":
            self.sparsax = load_sparsax()
            self._direct_transpose_solve = self._solve_transpose_direct
        if self.linear_solver == "spineax_cudss":
            initial_values = self.direct_identity
            initial_transpose_values = initial_values[
                self.transpose_value_indices
            ]
            cudss = load_spineax_cudss()
            forward_factor = cudss.factorize(
                cudss.analyze(
                    initial_values,
                    self.jacobian_offsets,
                    self.jacobian_columns,
                    mtype_id="general",
                    mview_id="full",
                ),
                initial_values,
            )
            adjoint_factor = cudss.factorize(
                cudss.analyze(
                    initial_transpose_values,
                    self.transpose_offsets,
                    self.transpose_columns,
                    mtype_id="general",
                    mview_id="full",
                ),
                initial_transpose_values,
            )
            # These construction-time factors only provide immutable CSR and
            # cuDSS metadata. Releasing their scalar registry entries lets the
            # first exact-size environment batch rebuild the same token for
            # its real block-diagonal shape; later steps reuse the returned
            # factor ids without repeating symbolic analysis.
            cudss.release(forward_factor)
            cudss.release(adjoint_factor)
            self.cudss = cudss
            self.direct_factor_templates = (forward_factor, adjoint_factor)
            self._direct_transpose_solve = (
                _make_transmission_cudss_transpose_solve(cudss)
            )

            @custom_vmap
            def direct_solve_primal(
                p_inj,
                q_inj,
                solver_state,
                initial_x,
                max_iterations,
                damping,
                convergence_tolerance,
                adjoint_diagnostic=None,
            ):
                return self._single_solve_direct_impl(
                    p_inj,
                    q_inj,
                    solver_state,
                    initial_x,
                    max_iterations,
                    damping,
                    convergence_tolerance,
                    prepare_adjoint=False,
                )

            @custom_vmap
            def direct_solve_for_gradient(
                p_inj,
                q_inj,
                solver_state,
                initial_x,
                max_iterations,
                damping,
                convergence_tolerance,
                adjoint_diagnostic=None,
            ):
                return self._single_solve_direct_impl(
                    p_inj,
                    q_inj,
                    solver_state,
                    initial_x,
                    max_iterations,
                    damping,
                    convergence_tolerance,
                    prepare_adjoint=True,
                )

            def direct_solve_batch(
                solve_primal,
                axis_size,
                input_batching,
                p_inj,
                q_inj,
                solver_state,
                initial_x,
                max_iterations,
                damping,
                convergence_tolerance,
                adjoint_diagnostic,
            ):
                (
                    p_is_batched,
                    q_is_batched,
                    state_is_batched,
                    initial_is_batched,
                    max_iterations_is_batched,
                    damping_is_batched,
                    tolerance_is_batched,
                    diagnostic_is_batched,
                ) = input_batching
                if (
                    max_iterations_is_batched
                    or damping_is_batched
                    or tolerance_is_batched
                ):
                    raise ValueError(
                        "Transmission solver controls must be shared across "
                        "one exact-size cuDSS batch."
                    )
                if not p_is_batched:
                    p_inj = jnp.broadcast_to(
                        p_inj,
                        (axis_size,) + p_inj.shape,
                    )
                if not q_is_batched:
                    q_inj = jnp.broadcast_to(
                        q_inj,
                        (axis_size,) + q_inj.shape,
                    )
                if not initial_is_batched:
                    initial_x = jnp.broadcast_to(initial_x, (axis_size,) + initial_x.shape)
                if adjoint_diagnostic is not None and not diagnostic_is_batched:
                    adjoint_diagnostic = jnp.broadcast_to(adjoint_diagnostic,
                        (axis_size,) + adjoint_diagnostic.shape)
                solver_state = jax.tree.map(
                    lambda leaf, is_batched: (
                        leaf
                        if is_batched
                        else jnp.broadcast_to(leaf, (axis_size,) + leaf.shape)
                    ),
                    solver_state,
                    state_is_batched,
                )
                # Re-enter the batching boundary so outer seed axes join the
                # same block system before cuDSS consumes its factor tokens.
                solve_outputs = solve_primal(
                    p_inj,
                    q_inj,
                    solver_state,
                    initial_x,
                    max_iterations,
                    damping,
                    convergence_tolerance,
                    adjoint_diagnostic,
                )
                output_batching = (
                    True,
                    True,
                    True,
                    jax.tree.map(lambda _: True, solve_outputs[3]),
                )
                return solve_outputs, output_batching

            direct_solve_primal.def_vmap(
                partial(direct_solve_batch, direct_solve_primal)
            )
            direct_solve_for_gradient.def_vmap(
                partial(direct_solve_batch, direct_solve_for_gradient)
            )
            direct_solve = jax.custom_vjp(direct_solve_primal)

            def direct_solve_forward(
                p_inj,
                q_inj,
                solver_state,
                initial_x,
                max_iterations,
                damping,
                convergence_tolerance,
                adjoint_diagnostic,
            ):
                solve_outputs = direct_solve_for_gradient(
                    p_inj,
                    q_inj,
                    solver_state,
                    initial_x,
                    max_iterations,
                    damping,
                    convergence_tolerance,
                    adjoint_diagnostic,
                )
                root, residual, _, next_state = solve_outputs
                forward_is_converged = jnp.isfinite(residual) & (
                    residual <= convergence_tolerance
                )
                saved = (
                    root,
                    p_inj,
                    q_inj,
                    forward_is_converged,
                    next_state[1],
                    adjoint_diagnostic,
                )
                return solve_outputs, saved

            def direct_solve_backward(saved, output_cotangents):
                (
                    root,
                    p_inj,
                    q_inj,
                    forward_is_converged,
                    adjoint_factor,
                    adjoint_diagnostic,
                ) = saved
                root_cotangent, _, _, _ = output_cotangents

                def root_from_injections(active_power, reactive_power, diagnostic):
                    return _attach_implicit_transmission_gradient(
                        root,
                        active_power,
                        reactive_power,
                        self.V_mag_base,
                        self.Theta_base,
                        self.Ybus_real_sparse,
                        self.Ybus_imag_sparse,
                        self.p_idx,
                        self.q_idx,
                        forward_is_converged,
                        self._direct_transpose_solve,
                        adjoint_factor,
                        adjoint_diagnostic=diagnostic,
                        native_adjoint_tolerance=self.native_adjoint_tolerance,
                        native_adjoint_regularization=self.native_adjoint_regularization,
                    )

                _, injection_pullback = jax.vjp(
                    root_from_injections,
                    p_inj,
                    q_inj,
                    adjoint_diagnostic,
                )
                p_cotangent, q_cotangent, diagnostic = injection_pullback(root_cotangent)
                return p_cotangent, q_cotangent, None, None, None, None, None, diagnostic

            direct_solve.defvjp(
                direct_solve_forward,
                direct_solve_backward,
            )

            self._direct_solve_jit = jax.jit(
                direct_solve,
                static_argnums=(4,),
            )

        self._single_jit = jax.jit(
            self._single_solve_impl,
            static_argnums=(3,),
        )
        self._batch_map_jit = jax.jit(
            self._batch_solve_map_impl,
            static_argnums=(3,),
        )
        self._batch_vmap_jit = jax.jit(
            self._batch_solve_vmap_impl,
            static_argnums=(3,),
        )

    def initial_state(self):
        """Return persistent numerical factors for the selected solver."""
        if self.linear_solver != "spineax_cudss":
            return ()
        # A common static token layout lets environment rows span devices.
        # solve_with_state binds that layout to this replica's actual ordinal.
        if self.direct_factor_templates[0].device_id == 0:
            return self.direct_factor_templates
        return tuple(replace(factor, device_id=0) for factor in self.direct_factor_templates)

    def to_device(self, device):
        """Create local cuDSS templates; reuse the same Newton equations."""
        if self.linear_solver != "spineax_cudss":
            return self
        if self.direct_factor_templates[0].device_id == device.local_hardware_id:
            return self
        replica = copy(self)
        # Compiled Newton equations read factors from their arguments, not
        # direct_factor_templates. Replicas can share those compiled functions.
        replica.direct_factor_templates = tuple(
            copy_cudss_factor_to_device(factor, device)
            for factor in self.direct_factor_templates
        )
        for factor in replica.direct_factor_templates:
            self.cudss.release(factor)
        return replica

    def _direct_jacobian_values(self, x_free):
        return _transmission_jacobian_values(
            x_free,
            self.V_mag_base,
            self.Theta_base,
            self.Ybus_real_sparse,
            self.Ybus_imag_sparse,
            self.p_idx,
            self.q_idx,
            self.jacobian_equation_buses,
            self.jacobian_variable_buses,
            self.jacobian_equation_is_active,
            self.jacobian_variable_is_angle,
            self.jacobian_same_bus,
            self.jacobian_conductance,
            self.jacobian_susceptance,
        )

    def _solve_transpose_direct(
        self,
        apply_transpose_jacobian,
        output_cotangent,
        root,
        parameters,
        model_context,
        forward_is_converged,
    ):
        # Failed roots still report NaN gradients through attach_implicit_vjp.
        # Use a finite matrix for the otherwise unused batched factorization.
        safe_root = jnp.where(forward_is_converged, root, self.x_free_init)
        coefficients = jnp.where(forward_is_converged, self._direct_jacobian_values(safe_root), self.direct_identity)
        if self.linear_solver == "native_lu":
            return self.transpose_lu.solve(coefficients[self.transpose_value_indices], output_cotangent)
        return self.sparsax.lu_solve(
            self.transpose_rows,
            self.transpose_columns,
            coefficients[self.transpose_value_indices],
            output_cotangent,
        )

    def _single_solve_direct_impl(
        self,
        p_inj,
        q_inj,
        solver_state,
        initial_x,
        max_iterations,
        damping,
        convergence_tolerance,
        *,
        prepare_adjoint,
    ):
        """Use the exact-batch implementation for a single cuDSS solve."""
        batched_state = jax.tree.map(
            lambda leaf: leaf[jnp.newaxis, ...],
            solver_state,
        )
        x_free, final_residual, iterations, next_state = (
            self._batch_solve_direct_impl(
                p_inj[jnp.newaxis, ...],
                q_inj[jnp.newaxis, ...],
                batched_state,
                initial_x[jnp.newaxis, ...],
                max_iterations,
                damping,
                convergence_tolerance,
                prepare_adjoint=prepare_adjoint,
            )
        )
        return (
            x_free[0],
            final_residual[0],
            iterations[0],
            jax.tree.map(lambda leaf: leaf[0], next_state),
        )

    def _batch_solve_direct_impl(
        self,
        p_inj,
        q_inj,
        solver_state,
        initial_x,
        max_iterations,
        damping,
        convergence_tolerance,
        *,
        prepare_adjoint,
    ):
        """Solve one exact cuDSS batch without masking consumed factor ids."""
        batch_shape = p_inj.shape[:-1]
        batch_size = int(np.prod(batch_shape))
        p_inj_flat = p_inj.reshape((batch_size, p_inj.shape[-1]))
        q_inj_flat = q_inj.reshape((batch_size, q_inj.shape[-1]))
        forward_p_injection = jax.lax.stop_gradient(p_inj_flat)
        forward_q_injection = jax.lax.stop_gradient(q_inj_flat)
        solver_state = jax.tree.map(jax.lax.stop_gradient, solver_state)
        forward_factor, adjoint_factor = solver_state
        initial_x = jax.lax.stop_gradient(initial_x.reshape((batch_size, -1)))

        def mismatch_batch(x_free_batch):
            return jax.vmap(
                lambda x_free, active_power, reactive_power: calc_mismatch(
                    x_free,
                    self.V_mag_base,
                    self.Theta_base,
                    self.Ybus_real_sparse,
                    self.Ybus_imag_sparse,
                    active_power,
                    reactive_power,
                    self.p_idx,
                    self.q_idx,
                )
            )(
                x_free_batch,
                forward_p_injection,
                forward_q_injection,
            )

        def jacobian_values_batch(x_free_batch, active):
            values = jnp.where(active[:, None], jax.vmap(self._direct_jacobian_values)(x_free_batch), self.direct_identity)
            return values.reshape(batch_shape + (values.shape[-1],))

        def should_continue(carry):
            loop_iteration, _, _, residual, _ = carry
            active = jnp.isfinite(residual) & (
                residual > convergence_tolerance
            )
            return (loop_iteration < max_iterations) & jnp.any(active)

        def newton_step(carry):
            loop_iteration, x_free, previous_factor, residual, iterations = (
                carry
            )
            active = jnp.isfinite(residual) & (
                residual > convergence_tolerance
            )
            safe_x = jnp.where(active[:, None], x_free, self.x_free_init)
            mismatch = mismatch_batch(safe_x)
            mismatch = jnp.where(active[:, None], mismatch, 0.0)
            factor = self.cudss.refactorize(
                previous_factor,
                jacobian_values_batch(safe_x, active),
            )
            update = self.cudss.solve(
                factor,
                mismatch.reshape((batch_size, mismatch.shape[-1])),
            )
            candidate_x = safe_x - damping * update
            candidate_residual = jnp.max(
                jnp.abs(mismatch_batch(candidate_x)),
                axis=-1,
            )
            x_free = jnp.where(active[:, None], candidate_x, x_free)
            residual = jnp.where(active, candidate_residual, residual)
            iterations = iterations + active.astype(jnp.int32)
            return (
                loop_iteration + 1,
                x_free,
                factor,
                residual,
                iterations,
            )

        initial_residual = jnp.max(
            jnp.abs(mismatch_batch(initial_x)),
            axis=-1,
        )
        _, x_free, forward_factor, final_residual, iterations = (
            jax.lax.while_loop(
                should_continue,
                newton_step,
                (
                    jnp.asarray(0, dtype=jnp.int32),
                    initial_x,
                    forward_factor,
                    initial_residual,
                    jnp.zeros((batch_size,), dtype=jnp.int32),
                ),
            )
        )
        # Only reverse-mode differentiation needs factors at the solved root.
        # This Python flag is fixed by the custom-VJP entry, not a runtime input.
        if prepare_adjoint:
            forward_is_converged = jnp.isfinite(final_residual) & (
                final_residual <= convergence_tolerance
            )
            factor_x = jnp.where(
                forward_is_converged[:, None],
                x_free,
                self.x_free_init,
            )
            forward_values = jacobian_values_batch(factor_x, forward_is_converged)
            transpose_values = forward_values[..., self.transpose_value_indices]
            forward_factor = self.cudss.refactorize(
                forward_factor,
                forward_values,
            )
            adjoint_factor = self.cudss.refactorize(
                adjoint_factor,
                transpose_values,
            )

            flat_adjoint_factor = jax.tree.map(
                lambda leaf: leaf.reshape(
                    (batch_size,) + leaf.shape[len(batch_shape) :]
                ),
                adjoint_factor,
            )
            x_free = jax.vmap(
                lambda root, active_power, reactive_power, converged, factor: (
                    _attach_implicit_transmission_gradient(
                        root,
                        active_power,
                        reactive_power,
                        self.V_mag_base,
                        self.Theta_base,
                        self.Ybus_real_sparse,
                        self.Ybus_imag_sparse,
                        self.p_idx,
                        self.q_idx,
                        converged,
                        self._direct_transpose_solve,
                        factor,
                        native_adjoint_tolerance=self.native_adjoint_tolerance,
                        native_adjoint_regularization=self.native_adjoint_regularization,
                    )
                )
            )(
                x_free,
                p_inj_flat,
                q_inj_flat,
                forward_is_converged,
                flat_adjoint_factor,
            )
        return (
            x_free.reshape(batch_shape + (x_free.shape[-1],)),
            final_residual.reshape(batch_shape),
            iterations.reshape(batch_shape),
            (forward_factor, adjoint_factor),
        )

    def _native_lu_newton(self, initial_x, p, q, max_iterations, damping, tolerance):
        def iterate(p, q, x, start, damping, tolerance, use_row_pivots):
            def operating_point(x):
                voltage, angle = self._reconstruct_states(x)
                phasor = jnp.exp(1j * angle)
                v = voltage * phasor
                current = self.native_ybus @ v
                power = v * jnp.conj(current)
                mismatch = jnp.concatenate(((power.real - p)[self.p_idx], (power.imag - q)[self.q_idx]))
                return mismatch, voltage, phasor, power

            def active(iteration, residual, rejected):
                return (iteration < max_iterations) & jnp.isfinite(residual) & (residual > tolerance) & ~rejected

            def advance(carry):
                iteration, x, residual, rejected, (mismatch, voltage, phasor, power) = carry
                # The mismatch and Jacobian use the same phasors and injections.
                relative = phasor[self.jacobian_equation_buses] * jnp.conj(phasor[self.jacobian_variable_buses])
                jacobian = _polar_jacobian_entries(
                    voltage, power, relative.real, relative.imag, self.jacobian_equation_buses,
                    self.jacobian_variable_buses, self.jacobian_equation_is_active,
                    self.jacobian_variable_is_angle, self.jacobian_same_bus,
                    self.jacobian_conductance, self.jacobian_susceptance,
                )
                updating = active(iteration, residual, rejected)
                jacobian = jnp.where(updating, jacobian, self.direct_identity)
                mismatch = jnp.where(updating, mismatch, 0.)
                if use_row_pivots:
                    dx, accepted = self.native_lu.solve_pivoted(jacobian, mismatch), jnp.bool_(True)
                else:
                    dx, accepted = self.native_lu.bus_step(jacobian, mismatch)
                # A rejected step consumes no Newton update. Resume this member
                # from its last accepted state using the complete row-pivot search.
                x = jnp.where(accepted, x - damping * dx, x)
                point = operating_point(x)
                return iteration + accepted.astype(jnp.int32), x, jnp.max(jnp.abs(point[0])), ~accepted, point

            first = operating_point(x)
            iteration, x, residual, rejected, _ = jax.lax.while_loop(
                lambda carry: active(carry[0], carry[2], carry[3]), advance,
                (start, x, jnp.max(jnp.abs(first[0])), jnp.bool_(False), first),
            )
            return (iteration, x, residual), rejected

        solved, rejected = iterate(p, q, initial_x, jnp.int32(0), damping, tolerance, False)
        if self.native_lu.tree is None:
            return solved
        def finish(p, q, x, start, damping, tolerance):
            return iterate(p, q, x, start, damping, tolerance, True)[0]

        return apply_row_pivots(finish, (p, q, solved[1], solved[0], damping, tolerance), solved, rejected)

    def _single_solve_impl(
        self,
        p_inj,
        q_inj,
        initial_x,
        max_iterations,
        damping,
        convergence_tolerance,
        adjoint_diagnostic=None,
    ):
        forward_p_injection = jax.lax.stop_gradient(p_inj)
        forward_q_injection = jax.lax.stop_gradient(q_inj)

        def mismatch_function(x_state):
            return calc_mismatch(
                x_state,
                self.V_mag_base,
                self.Theta_base,
                self.Ybus_real_sparse,
                self.Ybus_imag_sparse,
                forward_p_injection,
                forward_q_injection,
                self.p_idx,
                self.q_idx,
            )

        def should_continue(carry):
            iteration, _, residual = carry
            return (
                (iteration < max_iterations)
                & jnp.isfinite(residual)
                & (residual > convergence_tolerance)
            )

        def newton_step(carry):
            iteration, x_free, residual = carry
            if self.linear_solver == "sparsax_klu":
                active = jnp.isfinite(residual) & (residual > convergence_tolerance)
                # A vmapped loop also traces the solve for already stopped members.
                safe_x = jnp.where(active, x_free, self.x_free_init)
                coefficients = jnp.where(active, self._direct_jacobian_values(safe_x), self.direct_identity)
                mismatch = jnp.where(active, mismatch_function(safe_x), 0.)
                dx = self.sparsax.lu_solve(
                    self.jacobian_rows, self.jacobian_columns, coefficients, mismatch,
                )
            else:
                mismatch, jvp_function = jax.linearize(mismatch_function, x_free)
                v_pq = x_free[self.n_p :]
                v_full = self.V_mag_base.at[self.q_idx].set(v_pq)
                dx = _solve_linear_system_jvp(
                    jvp_function,
                    mismatch,
                    self.gmres_tol,
                    self.gmres_atol,
                    self.gmres_maxiter,
                    self.gmres_restart,
                    self.inv_b_prime,
                    self.inv_b_double,
                    self.G_block,
                    v_full[self.p_idx],
                    v_full[self.q_idx],
                    self.n_p,
                    self.linear_solver,
                )
            x_free = x_free - damping * dx
            residual = jnp.max(jnp.abs(mismatch_function(x_free)))
            return iteration + 1, x_free, residual

        if self.linear_solver == "native_lu":
            iterations, x_free, final_residual = self._native_lu_newton(
                initial_x, forward_p_injection, forward_q_injection,
                max_iterations, damping, convergence_tolerance,
            )
        else:
            initial_residual = jnp.max(jnp.abs(mismatch_function(initial_x)))
            iterations, x_free, final_residual = jax.lax.while_loop(
                should_continue,
                newton_step,
                (
                    jnp.asarray(0, dtype=jnp.int32),
                    initial_x,
                    initial_residual,
                ),
            )
        forward_is_converged = (
            jnp.isfinite(final_residual)
            & (final_residual <= convergence_tolerance)
        )
        x_free = _attach_implicit_transmission_gradient(
            x_free,
            p_inj,
            q_inj,
            self.V_mag_base,
            self.Theta_base,
            self.Ybus_real_sparse,
            self.Ybus_imag_sparse,
            self.p_idx,
            self.q_idx,
            forward_is_converged,
            self._direct_transpose_solve
            if self.linear_solver in ("sparsax_klu", "native_lu")
            else self.linear_solver,
            forward_is_converged if self.linear_solver in ("sparsax_klu", "native_lu") else (),
            native_adjoint_tolerance=self.native_adjoint_tolerance,
            native_adjoint_regularization=self.native_adjoint_regularization,
            adjoint_diagnostic=adjoint_diagnostic,
        )
        return x_free, final_residual, iterations

    def _batch_solve_map_impl(
        self,
        P_inj_batch,
        Q_inj_batch,
        initial_x,
        max_iterations,
        damping,
        convergence_tolerance,
    ):
        return jax.lax.map(
            lambda injections: self._single_solve_impl(
                injections[0],
                injections[1],
                injections[2],
                max_iterations,
                damping,
                convergence_tolerance,
            ),
            (P_inj_batch, Q_inj_batch, initial_x),
        )

    def _batch_solve_vmap_impl(
        self,
        P_inj_batch,
        Q_inj_batch,
        initial_x,
        max_iterations,
        damping,
        convergence_tolerance,
    ):
        return jax.vmap(
            lambda p_inj, q_inj, guess: self._single_solve_impl(
                p_inj,
                q_inj,
                guess,
                max_iterations,
                damping,
                convergence_tolerance,
            )
        )(P_inj_batch, Q_inj_batch, initial_x)

    def _initial_coordinates(self, initial_voltage_pu, initial_angle_rad):
        """Take only free angles and PQ magnitudes from the voltage guess."""
        if initial_voltage_pu is None and initial_angle_rad is None:
            return self.x_free_init
        voltage = self.V_mag_base if initial_voltage_pu is None else jnp.asarray(initial_voltage_pu, self.real_dtype)
        angle = self.Theta_base if initial_angle_rad is None else jnp.asarray(initial_angle_rad, self.real_dtype)
        angle, voltage = jnp.broadcast_arrays(angle, voltage)
        return jax.lax.stop_gradient(jnp.concatenate((angle[..., self.p_idx], voltage[..., self.q_idx]), axis=-1))

    def solve_with_state(
        self,
        p_inj,
        q_inj,
        solver_state=None,
        *,
        initial_voltage_pu=None,
        initial_angle_rad=None,
        max_iterations=100,
        damping=None,
        convergence_tolerance=1.0e-5,
        adjoint_diagnostic=None,
    ):
        """Solve one case to tolerance and return its persistent solver state."""
        if damping is None:
            damping = self.newton_damping
        p_inj = jnp.asarray(p_inj, dtype=self.real_dtype)
        q_inj = jnp.asarray(q_inj, dtype=self.real_dtype)
        initial_x = self._initial_coordinates(initial_voltage_pu, initial_angle_rad)
        if self.linear_solver == "spineax_cudss":
            if solver_state is None:
                solver_state = self.initial_state()
            device_id = self.direct_factor_templates[0].device_id
            if device_id != 0:
                solver_state = tuple(replace(factor, device_id=device_id) for factor in solver_state)
            x_free, residual, iterations, solver_state = self._direct_solve_jit(
                p_inj,
                q_inj,
                solver_state,
                initial_x,
                int(max_iterations),
                float(damping),
                float(convergence_tolerance),
                adjoint_diagnostic,
            )
            if device_id != 0:
                solver_state = tuple(replace(factor, device_id=0) for factor in solver_state)
        else:
            x_free, residual, iterations = self._single_jit(
                p_inj,
                q_inj,
                initial_x,
                int(max_iterations),
                float(damping),
                float(convergence_tolerance),
                adjoint_diagnostic,
            )
            solver_state = ()
        voltage, angle = self._reconstruct_states(x_free)
        return voltage, angle, residual, iterations, solver_state

    def _reconstruct_states(self, x_free):
        theta_free = x_free[: self.n_p]
        v_free = x_free[self.n_p :]
        theta = self.Theta_base.at[self.p_idx].set(theta_free)
        v_mag = self.V_mag_base.at[self.q_idx].set(v_free)
        return v_mag, theta

    def _reconstruct_states_batch(self, x_free_batch):
        theta_free_batch = x_free_batch[:, : self.n_p]
        v_free_batch = x_free_batch[:, self.n_p :]

        def set_state(theta_free, v_free):
            theta = self.Theta_base.at[self.p_idx].set(theta_free)
            v_mag = self.V_mag_base.at[self.q_idx].set(v_free)
            return v_mag, theta

        return jax.vmap(set_state)(theta_free_batch, v_free_batch)

    def solve(
        self,
        max_iterations=100,
        damping=None,
        convergence_tolerance=1.0e-5,
        *,
        initial_voltage_pu=None,
        initial_angle_rad=None,
    ):
        """Solve one injection using the checked implicit derivative."""
        if damping is None:
            damping = self.newton_damping
        voltage, angle, residual, iterations, _ = self.solve_with_state(
            self.P_inj,
            self.Q_inj,
            self.initial_state(),
            initial_voltage_pu=initial_voltage_pu,
            initial_angle_rad=initial_angle_rad,
            max_iterations=max_iterations,
            damping=damping,
            convergence_tolerance=convergence_tolerance,
        )
        return voltage, angle, residual, iterations

    def solve_batch(
        self,
        P_inj_batch,
        Q_inj_batch,
        max_iterations=100,
        use_vmap=False,
        damping=None,
        convergence_tolerance=1.0e-5,
        *,
        initial_voltage_pu=None,
        initial_angle_rad=None,
    ):
        """Solve a batch using the checked implicit derivative."""
        if damping is None:
            damping = self.newton_damping
        P_inj_batch = jnp.asarray(P_inj_batch, dtype=self.real_dtype)
        Q_inj_batch = jnp.asarray(Q_inj_batch, dtype=self.real_dtype)
        initial_x = self._initial_coordinates(initial_voltage_pu, initial_angle_rad)
        initial_x = jnp.broadcast_to(initial_x, (P_inj_batch.shape[0], self.x_free_init.size))
        if self.linear_solver == "spineax_cudss":
            initial_state = self.initial_state()
            solver_states = jax.tree.map(
                lambda leaf: jnp.broadcast_to(
                    leaf,
                    (P_inj_batch.shape[0],) + leaf.shape,
                ),
                initial_state,
            )

            def solve_one(p_inj, q_inj, solver_state, guess):
                voltage, angle = self._reconstruct_states(guess)
                return self.solve_with_state(
                    p_inj,
                    q_inj,
                    solver_state,
                    initial_voltage_pu=voltage,
                    initial_angle_rad=angle,
                    max_iterations=max_iterations,
                    damping=damping,
                    convergence_tolerance=convergence_tolerance,
                )

            (
                voltage_batch,
                angle_batch,
                residual_batch,
                iterations_batch,
                _,
            ) = jax.vmap(solve_one)(
                P_inj_batch,
                Q_inj_batch,
                solver_states,
                initial_x,
            )
            return (
                voltage_batch,
                angle_batch,
                residual_batch,
                iterations_batch,
            )
        batch_solver = (
            self._batch_vmap_jit
            if use_vmap
            else self._batch_map_jit
        )
        x_free_batch, residual_batch, iterations_batch = batch_solver(
            P_inj_batch,
            Q_inj_batch,
            initial_x,
            int(max_iterations),
            float(damping),
            float(convergence_tolerance),
        )
        voltage_batch, angle_batch = self._reconstruct_states_batch(x_free_batch)
        return voltage_batch, angle_batch, residual_batch, iterations_batch

    def mismatch_inf_norm_batch(self, V_mag_batch, Theta_batch, P_inj_batch, Q_inj_batch):
        V_mag_batch = jnp.asarray(V_mag_batch, dtype=self.real_dtype)
        Theta_batch = jnp.asarray(Theta_batch, dtype=self.real_dtype)
        P_inj_batch = jnp.asarray(P_inj_batch, dtype=self.real_dtype)
        Q_inj_batch = jnp.asarray(Q_inj_batch, dtype=self.real_dtype)

        def single_case(v_mag, theta, p_inj, q_inj):
            v_complex = v_mag * jnp.exp(1j * theta)
            i_complex = _ybus_matvec_sparse(
                self.Ybus_real_sparse,
                self.Ybus_imag_sparse,
                v_complex,
            )
            s_calc = v_complex * jnp.conj(i_complex)
            d_p = p_inj[self.p_idx] - jnp.real(s_calc)[self.p_idx]
            d_q = q_inj[self.q_idx] - jnp.imag(s_calc)[self.q_idx]
            return jnp.max(jnp.abs(jnp.concatenate([d_p, d_q], axis=0)))

        return jax.vmap(single_case)(V_mag_batch, Theta_batch, P_inj_batch, Q_inj_batch)


@dataclass(frozen=True)
class TransmissionCase:
    base_mva: float
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    ybus: sp.csr_matrix
    p_inj: np.ndarray
    q_inj: np.ndarray
    slack_idx: np.ndarray
    pv_idx: np.ndarray
    pq_idx: np.ndarray
    v_mag_init: np.ndarray
    theta_init: np.ndarray
    branch_from: np.ndarray
    branch_to: np.ndarray
    branch_yff: np.ndarray
    branch_yft: np.ndarray
    branch_ytf: np.ndarray
    branch_ytt: np.ndarray
    source_bus_ids: np.ndarray | None = None
    source_bus_rows: np.ndarray | None = None


def _case14_raw() -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    base_mva = 100.0
    bus = np.array(
        [
            [1, 3, 0.0, 0.0, 0.0, 0.0, 1, 1.06, 0.0, 0, 1, 1.06, 0.94],
            [2, 2, 21.7, 12.7, 0.0, 0.0, 1, 1.045, -4.98, 0, 1, 1.06, 0.94],
            [3, 2, 94.2, 19.0, 0.0, 0.0, 1, 1.01, -12.72, 0, 1, 1.06, 0.94],
            [4, 1, 47.8, -3.9, 0.0, 0.0, 1, 1.019, -10.33, 0, 1, 1.06, 0.94],
            [5, 1, 7.6, 1.6, 0.0, 0.0, 1, 1.02, -8.78, 0, 1, 1.06, 0.94],
            [6, 2, 11.2, 7.5, 0.0, 0.0, 1, 1.07, -14.22, 0, 1, 1.06, 0.94],
            [7, 1, 0.0, 0.0, 0.0, 0.0, 1, 1.062, -13.37, 0, 1, 1.06, 0.94],
            [8, 2, 0.0, 0.0, 0.0, 0.0, 1, 1.09, -13.36, 0, 1, 1.06, 0.94],
            [9, 1, 29.5, 16.6, 0.0, 19.0, 1, 1.056, -14.94, 0, 1, 1.06, 0.94],
            [10, 1, 9.0, 5.8, 0.0, 0.0, 1, 1.051, -15.1, 0, 1, 1.06, 0.94],
            [11, 1, 3.5, 1.8, 0.0, 0.0, 1, 1.057, -14.79, 0, 1, 1.06, 0.94],
            [12, 1, 6.1, 1.6, 0.0, 0.0, 1, 1.055, -15.07, 0, 1, 1.06, 0.94],
            [13, 1, 13.5, 5.8, 0.0, 0.0, 1, 1.05, -15.16, 0, 1, 1.06, 0.94],
            [14, 1, 14.9, 5.0, 0.0, 0.0, 1, 1.036, -16.04, 0, 1, 1.06, 0.94],
        ],
        dtype=np.float64,
    )
    gen = np.array(
        [
            [1, 232.4, -16.9, 10.0, 0.0, 1.06, 100.0, 1, 332.4, 0.0],
            [2, 40.0, 42.4, 50.0, -40.0, 1.045, 100.0, 1, 140.0, 0.0],
            [3, 0.0, 23.4, 40.0, 0.0, 1.01, 100.0, 1, 100.0, 0.0],
            [6, 0.0, 12.2, 24.0, -6.0, 1.07, 100.0, 1, 100.0, 0.0],
            [8, 0.0, 17.4, 24.0, -6.0, 1.09, 100.0, 1, 100.0, 0.0],
        ],
        dtype=np.float64,
    )
    branch = np.array(
        [
            [1, 2, 0.01938, 0.05917, 0.0528, 0, 0, 0, 0, 0, 1, -360, 360],
            [1, 5, 0.05403, 0.22304, 0.0492, 0, 0, 0, 0, 0, 1, -360, 360],
            [2, 3, 0.04699, 0.19797, 0.0438, 0, 0, 0, 0, 0, 1, -360, 360],
            [2, 4, 0.05811, 0.17632, 0.034, 0, 0, 0, 0, 0, 1, -360, 360],
            [2, 5, 0.05695, 0.17388, 0.0346, 0, 0, 0, 0, 0, 1, -360, 360],
            [3, 4, 0.06701, 0.17103, 0.0128, 0, 0, 0, 0, 0, 1, -360, 360],
            [4, 5, 0.01335, 0.04211, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [4, 7, 0.0, 0.20912, 0.0, 0, 0, 0, 0.978, 0, 1, -360, 360],
            [4, 9, 0.0, 0.55618, 0.0, 0, 0, 0, 0.969, 0, 1, -360, 360],
            [5, 6, 0.0, 0.25202, 0.0, 0, 0, 0, 0.932, 0, 1, -360, 360],
            [6, 11, 0.09498, 0.1989, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [6, 12, 0.12291, 0.25581, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [6, 13, 0.06615, 0.13027, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [7, 8, 0.0, 0.17615, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [7, 9, 0.0, 0.11001, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [9, 10, 0.03181, 0.0845, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [9, 14, 0.12711, 0.27038, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [10, 11, 0.08205, 0.19207, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [12, 13, 0.22092, 0.19988, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
            [13, 14, 0.17093, 0.34802, 0.0, 0, 0, 0, 0, 0, 1, -360, 360],
        ],
        dtype=np.float64,
    )
    return base_mva, bus, gen, branch


def _build_ybus(
    base_mva: float, bus: np.ndarray, branch: np.ndarray, *,
    branch_g=0.0, branch_g_asym=0.0, branch_b_asym=0.0,
    branch_r_asym=0.0, branch_x_asym=0.0,
):
    n_bus = bus.shape[0]
    status = branch[:, 10]
    r = branch[:, 2]
    x = branch[:, 3]
    b = branch[:, 4]
    tap = branch[:, 8].copy()
    tap[tap == 0.0] = 1.0
    shift = np.deg2rad(branch[:, 9])
    tap = tap * np.exp(1j * shift)
    y_series = np.divide(
        status, r + 1j * x,
        out=np.zeros(len(branch), dtype=np.complex128), where=status != 0,
    )
    y_shunt = status * 1j * b / 2.0
    y_series_to = np.divide(
        status, r + branch_r_asym + 1j * (x + branch_x_asym),
        out=np.zeros(len(branch), dtype=np.complex128), where=status != 0,
    )
    y_shunt_from = y_shunt + status * branch_g / 2.0
    y_shunt_to = y_shunt + status * (branch_g + branch_g_asym + 1j * branch_b_asym) / 2.0

    ytt = y_series_to + y_shunt_to
    yff = (y_series + y_shunt_from) / (tap * np.conj(tap))
    yft = -y_series / np.conj(tap)
    ytf = -y_series_to / tap

    # MATPOWER bus IDs need not be consecutive (for example, case300).
    bus_rows = {int(bus_id): row for row, bus_id in enumerate(bus[:, 0])}
    f = np.asarray([bus_rows[int(bus_id)] for bus_id in branch[:, 0]], dtype=np.int32)
    t = np.asarray([bus_rows[int(bus_id)] for bus_id in branch[:, 1]], dtype=np.int32)
    rows = np.concatenate([f, f, t, t])
    cols = np.concatenate([f, t, f, t])
    admittance_values = np.concatenate([yff, yft, ytf, ytt])
    ybus = sp.coo_matrix(
        (admittance_values, (rows, cols)), shape=(n_bus, n_bus)
    ).tocsr()
    ybus = ybus + sp.diags((bus[:, 4] + 1j * bus[:, 5]) / base_mva, format="csr")
    ybus.sum_duplicates()
    return ybus, f, t, yff, yft, ytf, ytt


def load_transmission_case(case_name: str = "case14") -> TransmissionCase:
    """Load a built-in PYPOWER case or a pandapower network factory."""
    if case_name == "case14":
        base_mva, bus, gen, branch = _case14_raw()
        return transmission_case_from_ppc(
            {"baseMVA": base_mva, "bus": bus, "gen": gen, "branch": branch}
        )
    if case_name == "case30":
        from pypower.case30 import case30
        return transmission_case_from_ppc(case30())
    if case_name == "case118":
        from pypower.case118 import case118
        return transmission_case_from_ppc(case118())
    if case_name == "case300":
        from pypower.case300 import case300
        return transmission_case_from_ppc(case300())
    from pandapower import networks
    return transmission_case_from_pandapower(getattr(networks, case_name)())


def transmission_case_from_ppc(case_document) -> TransmissionCase:
    """Build a fixed balanced AC case from MATPOWER/PYPOWER arrays."""
    base_mva = float(case_document["baseMVA"])
    bus = np.asarray(case_document["bus"], dtype=np.float64).copy()
    gen = np.asarray(case_document["gen"], dtype=np.float64).copy()
    branch = np.asarray(case_document["branch"], dtype=np.float64).copy()
    ybus, f, t, yff, yft, ytf, ytt = _build_ybus(
        base_mva, bus, branch,
        branch_g=case_document.get("branch_g", 0.0),
        branch_g_asym=case_document.get("branch_g_asym", 0.0),
        branch_b_asym=case_document.get("branch_b_asym", 0.0),
        branch_r_asym=case_document.get("branch_r_asym", 0.0),
        branch_x_asym=case_document.get("branch_x_asym", 0.0),
    )
    n_bus = bus.shape[0]

    p_gen = np.zeros(n_bus, dtype=np.float64)
    q_gen = np.zeros(n_bus, dtype=np.float64)
    online = gen[:, 7] > 0
    bus_rows = {int(bus_id): row for row, bus_id in enumerate(bus[:, 0])}
    generator_rows = np.asarray(
        [bus_rows[int(bus_id)] for bus_id in gen[online, 0]], dtype=np.int32,
    )
    np.add.at(p_gen, generator_rows, gen[online, 1])
    np.add.at(q_gen, generator_rows, gen[online, 2])

    p_inj = (p_gen - bus[:, 2]) / base_mva
    q_inj = (q_gen - bus[:, 3]) / base_mva
    bus_types = bus[:, 1].astype(np.int32)
    has_online_generator = np.isin(np.arange(n_bus), generator_rows)
    slack_idx = np.where((bus_types == 3) & has_online_generator)[0].astype(np.int32)
    pv_idx = np.where((bus_types == 2) & has_online_generator)[0].astype(np.int32)
    # An offline PV generator cannot hold a voltage setpoint.
    pq_idx = np.where(
        (bus_types == 1) | (~has_online_generator & (bus_types != 4)),
    )[0].astype(np.int32)

    v_mag_init = np.ones(n_bus, dtype=np.float64)
    theta_init = np.zeros(n_bus, dtype=np.float64)
    v_mag_init[np.concatenate([slack_idx, pv_idx])] = bus[np.concatenate([slack_idx, pv_idx]), 7]
    # PV/slack magnitudes are generator setpoints, not solved bus snapshots.
    voltage_controlled = np.isin(bus_types[generator_rows], (2, 3))
    v_mag_init[generator_rows[voltage_controlled]] = gen[online, 5][voltage_controlled]
    theta_init[slack_idx] = np.deg2rad(bus[slack_idx, 8])

    return TransmissionCase(
        base_mva=base_mva,
        bus=bus,
        gen=gen,
        branch=branch,
        ybus=ybus,
        p_inj=p_inj,
        q_inj=q_inj,
        slack_idx=slack_idx,
        pv_idx=pv_idx,
        pq_idx=pq_idx,
        v_mag_init=v_mag_init,
        theta_init=theta_init,
        branch_from=f,
        branch_to=t,
        branch_yff=yff,
        branch_yft=yft,
        branch_ytf=ytf,
        branch_ytt=ytt,
    )


def transmission_case_from_pandapower(network) -> TransmissionCase:
    """Convert balanced AC topology on the host; no pandapower calls run in JAX.

    This is the fixed PQ/PV/slack model. Controllers, ZIP loads and AC/DC
    converter equations are not replaced by different physical equations.
    """
    from pandapower.converter.pypower.to_ppc import to_ppc

    for element in ("svc", "ssc", "tcsc", "vsc", "dcline", "bus_dc", "line_dc", "source_dc"):
        if not network[element].empty and network[element].in_service.any():
            raise NotImplementedError(f"The balanced AC model does not include {element} equations.")
    zip_columns = ("const_z_p_percent", "const_i_p_percent", "const_z_q_percent", "const_i_q_percent")
    if np.any(network.load.loc[network.load.in_service, list(zip_columns)].to_numpy() != 0):
        raise NotImplementedError("The fixed-PQ model does not include voltage-dependent ZIP loads.")
    case_document = to_ppc(
        network, calculate_voltage_angles=True, trafo_model="t",
        init="flat", mode="pf", voltage_depend_loads=False,
    )
    for field in ("branch_g", "branch_g_asym", "branch_b_asym", "branch_r_asym", "branch_x_asym"):
        if field in case_document:
            case_document[field] = case_document[field][case_document["internal"]["branch_is"]]
    case = transmission_case_from_ppc(case_document)
    source_ids = np.asarray(network.bus.index, dtype=np.int32)
    source_rows = np.asarray(network._pd2ppc_lookups["bus"][source_ids], dtype=np.int32)
    source_rows = np.where(source_rows < len(case.bus), source_rows, -1)
    return replace(case, source_bus_ids=source_ids, source_bus_rows=source_rows)


def _resolve_case_bus_index(
    case: TransmissionCase,
    connection_bus: int,
    case_name: str,
) -> int:
    """Return the row index for a case bus id."""
    if isinstance(connection_bus, (bool, np.bool_)) or not isinstance(
        connection_bus, (int, np.integer)
    ):
        raise TypeError("connection_bus must be an integer bus ID, without rounding.")
    bus_id = int(connection_bus)
    bus_ids = case.bus[:, 0].astype(np.int32)
    matches = np.where(bus_ids == bus_id)[0]
    if matches.size != 1:
        available = ", ".join(str(int(bus_id)) for bus_id in bus_ids)
        raise ValueError(
            f"connection_bus={bus_id} is not a bus id in {case_name}. "
            f"Available bus ids: {available}."
        )
    return int(matches[0])


def make_pv_connection_case(
    case_name: str, connection_bus: int | tuple[int, ...], *,
    case: TransmissionCase | None = None,
) -> TransmissionCase:
    """Replace each selected load by a separately specified PV-bus injection."""
    if case is None:
        case = load_transmission_case(case_name)
    connection_buses = (
        (connection_bus,) if isinstance(connection_bus, int) else connection_bus
    )
    if not connection_buses or len(set(connection_buses)) != len(connection_buses):
        raise ValueError("Feeder connection buses must be non-empty and distinct.")
    connection_indices = np.asarray([
        _resolve_case_bus_index(case, bus, case_name) for bus in connection_buses
    ], dtype=np.int32)
    for bus, index in zip(connection_buses, connection_indices, strict=True):
        if index in case.slack_idx:
            raise ValueError("The hierarchical connection bus cannot be the slack bus.")
        if abs(case.bus[index, 2]) + abs(case.bus[index, 3]) <= 1e-9:
            raise ValueError(
                f"connection_bus={bus} has no fixed load in {case_name}; choose an existing load bus."
            )

    pv_idx = np.unique(np.concatenate([case.pv_idx, connection_indices])).astype(np.int32)
    pq_idx = case.pq_idx[~np.isin(case.pq_idx, connection_indices)].astype(np.int32)
    v_mag_init = case.v_mag_init.copy()
    for index in connection_indices:
        if index in case.pq_idx:
            v_mag_init[index] = case.bus[index, 7]
    return TransmissionCase(
        **{
            **case.__dict__,
            "pv_idx": pv_idx,
            "pq_idx": pq_idx,
            "v_mag_init": v_mag_init,
        }
    )
