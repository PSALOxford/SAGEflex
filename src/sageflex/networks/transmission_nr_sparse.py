"""Sparse Newton-Raphson AC transmission power-flow utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from copy import copy
from functools import cached_property, partial
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.custom_batching import custom_vmap
from jax.experimental import sparse as jsparse

from sageflex.networks.bus_schur import (
    UNROLLED_ORDER, solve_initial_lu,
)
from sageflex.networks.implicit import (
    DEFAULT_NATIVE_ADJOINT_REGULARIZATION, DEFAULT_NATIVE_ADJOINT_TOLERANCE,
    attach_implicit_vjp, solve_krylov_adjoint,
)
from sageflex.networks.linear_solvers import (
    DIRECT_LINEAR_SOLVERS,
    copy_cudss_factor_to_device, load_spineax_cudss, load_sparsax,
)
from sageflex.networks.native_lu import SparseLU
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

    return _power_mismatch(s_calc, p_inj, q_inj, p_idx, q_idx)


def _polar_operating_point(x_free, v_mag_base, theta_base, ybus, p_idx, q_idx):
    """Voltage magnitude, unit phasor and calculated complex bus injection."""
    theta = theta_base.at[p_idx].set(x_free[:p_idx.size])
    magnitude = v_mag_base.at[q_idx].set(x_free[p_idx.size:])
    phasor = jnp.exp(1j * theta)
    voltage = magnitude * phasor
    power = voltage * jnp.conj(ybus @ voltage)
    return magnitude, phasor, power


def _power_mismatch(power, p_inj, q_inj, p_idx, q_idx):
    return jnp.concatenate(((power.real - p_inj)[..., p_idx], (power.imag - q_inj)[..., q_idx]), axis=-1)


def _transmission_residual(x_free, injections, model_context):
    _, _, power = _polar_operating_point(x_free, *model_context)
    return _power_mismatch(power, *injections, *model_context[-2:])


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
            "Krylov updates require linear_solver='native_gmres' or 'native_bicgstab'."
        )
    return jnp.where(jnp.all(jnp.isfinite(dx)), dx, jnp.zeros_like(dx))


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
        linear_solver="native_lu",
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
        self.ybus = jsparse.BCOO(
            (jnp.asarray(data, dtype=jnp.complex128), indices), shape=(self.n_buses, self.n_buses),
        )

        # The Krylov preconditioner uses dense conductance and susceptance blocks.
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
        self.jacobian_terms = None
        self.adjoint_identity = None
        self.cudss = None
        self._direct_solve_jit = None
        if self.linear_solver in DIRECT_LINEAR_SOLVERS:
            y_csr = sp.csr_matrix(Ybus, dtype=np.complex128)
            y_structure = y_csr.copy()
            y_structure.data = np.ones_like(y_structure.data, dtype=bool)
            # Even when Y_ii is zero, local power terms enter all four Jacobian blocks.
            y_structure.setdiag(True)
            jacobian_mask = sp.bmat([
                [y_structure[p_idx_np][:, p_idx_np], y_structure[p_idx_np][:, q_idx_np]],
                [y_structure[q_idx_np][:, p_idx_np], y_structure[q_idx_np][:, q_idx_np]],
            ], format="csr")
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
            # Sorting forward entries by column, then row, gives CSR order for J.T.
            transpose_value_indices = np.lexsort((jacobian_rows, jacobian_columns)).astype(np.int32)
            reduced_bus_order = np.concatenate([p_idx_np, q_idx_np])
            equation_buses = reduced_bus_order[jacobian_rows]
            variable_buses = reduced_bus_order[jacobian_columns]

            self.direct_identity = jnp.asarray(jacobian_rows == jacobian_columns, self.real_dtype)
            self.jacobian_rows = jnp.asarray(jacobian_rows, jnp.int32)
            self.jacobian_columns = jnp.asarray(jacobian_columns, jnp.int32)
            self.jacobian_offsets = jnp.asarray(jacobian_offsets, jnp.int32)
            self.transpose_rows = jnp.asarray(transpose_rows, jnp.int32)
            self.transpose_columns = jnp.asarray(transpose_columns, jnp.int32)
            self.transpose_offsets = jnp.asarray(transpose_offsets, jnp.int32)
            self.transpose_value_indices = transpose_value_indices
            self.adjoint_identity = jnp.asarray(transpose_rows == transpose_columns, self.real_dtype)
            # The real part gives P. Multiplication by -j selects Q.
            # An angle derivative also contributes -j on the conjugate side.
            reactive = jacobian_rows >= self.n_p
            angle = jacobian_columns < self.n_p
            admittance = np.asarray(y_csr[equation_buses, variable_buses]).ravel()
            rotation = np.where(reactive, -1j, 1.) * np.where(angle, -1j, 1.)
            # Entries between different buses have no local power term.
            offset = self.n_buses * (reactive.astype(np.int32) + 2 * (~angle))
            local = np.where(equation_buses == variable_buses, equation_buses + offset, 4 * self.n_buses)
            self.jacobian_terms = (equation_buses, variable_buses, angle, rotation * admittance.conj(),
                                   local.astype(np.int32))
        if self.linear_solver == "native_lu":
            self.native_lu, self.transpose_lu = SparseLU.pair(
                jacobian_rows, jacobian_columns, transpose_rows, transpose_columns, reduced_bus_order)
            self._solve_jacobian = self.native_lu.transmission_solve
            self._solve_transposed_jacobian = self.transpose_lu.transmission_solve
        elif self.linear_solver == "sparsax_klu":
            klu_solve = load_sparsax().lu_solve
            self._solve_jacobian = partial(klu_solve, self.jacobian_rows, self.jacobian_columns)
            self._solve_transposed_jacobian = partial(klu_solve, self.transpose_rows, self.transpose_columns)
        elif self.linear_solver == "spineax_cudss":
            initial_values = self.direct_identity
            initial_transpose_values = self.adjoint_identity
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
            # Forward and reverse share the batching rule. Only reverse needs root factors.
            direct_solve_primal = custom_vmap(partial(self._solve_cudss, prepare_adjoint=False))
            direct_solve_for_gradient = custom_vmap(partial(self._solve_cudss, prepare_adjoint=True))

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

                def broadcast(leaf, mapped):
                    return leaf if mapped else jnp.broadcast_to(leaf, (axis_size,) + leaf.shape)

                p_inj, q_inj, initial_x, solver_state = jax.tree.map(
                    broadcast, (p_inj, q_inj, initial_x, solver_state),
                    (p_is_batched, q_is_batched, initial_is_batched, state_is_batched),
                )
                if adjoint_diagnostic is not None:
                    adjoint_diagnostic = broadcast(adjoint_diagnostic, diagnostic_is_batched)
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
                    return self._attach_root_gradient(root, active_power, reactive_power, forward_is_converged,
                                                      adjoint_factor, diagnostic)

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

        self._model_context = (self.V_mag_base, self.Theta_base, self.ybus, self.p_idx, self.q_idx)
        if self.linear_solver in DIRECT_LINEAR_SOLVERS:
            self._transpose_solve = self._solve_transpose_direct
        else:
            linear_solve = (partial(jax.scipy.sparse.linalg.gmres, restart=_ADJOINT_RESTART)
                            if self.linear_solver == "native_gmres" else jax.scipy.sparse.linalg.bicgstab)
            self._transpose_solve = partial(
                solve_krylov_adjoint, partial(linear_solve, maxiter=_ADJOINT_MAX_ITERATIONS),
                relative_tolerance=self.native_adjoint_tolerance,
                regularization=self.native_adjoint_regularization,
            )
        self._single_jit = jax.jit(self._single_solve_impl, static_argnums=(3,))

    @property
    def Ybus_real_sparse(self):
        """Conductance matrix used by the split-admittance reference utilities."""
        return jsparse.BCOO((self.ybus.data.real, self.ybus.indices), shape=self.ybus.shape)

    @property
    def Ybus_imag_sparse(self):
        """Susceptance matrix used by the split-admittance reference utilities."""
        return jsparse.BCOO((self.ybus.data.imag, self.ybus.indices), shape=self.ybus.shape)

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

    def _jacobian_at(self, magnitude, phasor, power, *, adjoint=False):
        """Assemble the polar Jacobian in CSR order (nnz,).

        Magnitude, unit phasor and complex power have shape (n_buses,).
        In S = V * conj(Y @ V), the network term differentiates conj(V).
        The local term differentiates V at the equation bus.
        """
        # Reorder only the static terms when JAX traces the adjoint solve.
        # The derivative still uses the original equation and variable buses.
        terms = self.jacobian_terms
        if adjoint:
            terms = tuple(term[self.transpose_value_indices] for term in terms)
        rows, columns, angle, admittance, local_index = map(jnp.asarray, terms)
        phase = phasor[rows] * jnp.conj(phasor[columns])
        relative = jnp.where(rows == columns, 1., phase)
        scale = magnitude[rows] * jnp.where(angle, magnitude[columns], 1.)
        network = scale * (admittance * relative).real
        # At the same bus the angle derivative adds j S, and magnitude adds S / |V|.
        local = jnp.concatenate((-power.imag, power.real, power.real / magnitude,
                                 power.imag / magnitude, jnp.zeros(1, magnitude.dtype)))
        return network + local[local_index]

    def _direct_jacobian_values(self, x_free):
        return self._jacobian_at(*_polar_operating_point(x_free, *self._model_context))

    def _solve_transpose_direct(self, apply_transpose_jacobian, output_cotangent, root, parameters,
                                model_context, solver_context):
        if self.cudss is not None:
            return self.cudss.solve(solver_context, output_cotangent)
        # A failed member still needs a finite matrix in a batched factorization.
        converged = solver_context
        safe_root = jnp.where(converged, root, self.x_free_init)
        point = _polar_operating_point(safe_root, *self._model_context)
        transpose = jnp.where(converged, self._jacobian_at(*point, adjoint=True), self.adjoint_identity)
        return self._solve_transposed_jacobian(transpose, output_cotangent)

    def _attach_root_gradient(self, root, p, q, converged, solver_context, diagnostic=None):
        return attach_implicit_vjp(_transmission_residual, self._transpose_solve, root, (p, q),
                                   self._model_context, solver_context, converged, diagnostic)

    def _solve_cudss(self, p_inj, q_inj, solver_state, initial_x, max_iterations, damping,
                     convergence_tolerance, adjoint_diagnostic, *, prepare_adjoint):
        """Carry the exact-batch cuDSS tokens through Newton and factor the root for a VJP."""
        batch_shape = p_inj.shape[:-1]
        batch_size = int(np.prod(batch_shape))
        p_inj_flat = p_inj.reshape((batch_size, p_inj.shape[-1]))
        q_inj_flat = q_inj.reshape((batch_size, q_inj.shape[-1]))
        forward_p_injection = jax.lax.stop_gradient(p_inj_flat)
        forward_q_injection = jax.lax.stop_gradient(q_inj_flat)
        # A singleton axis keeps scalar and vmapped token layouts identical at the FFI boundary.
        forward_factor, adjoint_factor = jax.tree.map(lambda leaf: jax.lax.stop_gradient(leaf)[None], solver_state)
        initial_x = jax.lax.stop_gradient(initial_x.reshape((batch_size, -1)))

        x_free, final_residual, iterations, forward_factor = self._newton(
            initial_x, forward_p_injection, forward_q_injection, max_iterations, damping,
            convergence_tolerance, forward_factor,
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
            forward_values = jnp.where(forward_is_converged[:, None], jax.vmap(self._direct_jacobian_values)(factor_x),
                                       self.direct_identity).reshape(forward_factor.values.shape)
            transpose_values = forward_values[..., self.transpose_value_indices]
            forward_factor = self.cudss.refactorize(
                forward_factor,
                forward_values,
            )
            adjoint_factor = self.cudss.refactorize(
                adjoint_factor,
                transpose_values,
            )

        return (
            x_free.reshape(batch_shape + (x_free.shape[-1],)),
            final_residual.reshape(batch_shape),
            iterations.reshape(batch_shape),
            jax.tree.map(lambda leaf: leaf[0], (forward_factor, adjoint_factor)),
        )

    def _solve_newton_system(self, x, point, injections, active, factor):
        """Solve J dx = mismatch at the current voltage and carry any cuDSS factor."""
        mismatch, magnitude, phasor, power = point
        if self.linear_solver in DIRECT_LINEAR_SOLVERS:
            jacobian_at = self._jacobian_at if self.cudss is None else jax.vmap(self._jacobian_at)
            # Stopped members contribute an identity system while their neighbors continue.
            coefficients = jnp.where(active[..., None], jacobian_at(magnitude, phasor, power), self.direct_identity)
            rhs = jnp.where(active[..., None], mismatch, 0.)
            if self.cudss is None:
                return self._solve_jacobian(coefficients, rhs), factor
            factor = self.cudss.refactorize(factor, coefficients.reshape(factor.values.shape))
            return self.cudss.solve(factor, rhs), factor

        def mismatch_at(coordinates):
            return _transmission_residual(coordinates, injections, self._model_context)
        _, jvp = jax.linearize(mismatch_at, x)
        dx = _solve_linear_system_jvp(
            jvp, mismatch, self.gmres_tol, self.gmres_atol, self.gmres_maxiter, self.gmres_restart,
            self.inv_b_prime, self.inv_b_double, self.G_block, magnitude[self.p_idx], magnitude[self.q_idx],
            self.n_p, self.linear_solver,
        )
        return dx, factor

    def _newton(self, initial_x, p, q, max_iterations, damping, tolerance, factor=()):
        """Apply damped Newton updates until each grid converges or reaches its budget."""
        start = self._fixed_start if initial_x is None else None
        if initial_x is None:
            initial_x = self.x_free_init

        def evaluate(x):
            return _polar_operating_point(x, *self._model_context)
        operating_point = jax.vmap(evaluate) if initial_x.ndim == 2 else evaluate

        def equations(x):
            magnitude, phasor, power = operating_point(x)
            mismatch = _power_mismatch(power, p, q, self.p_idx, self.q_idx)
            return mismatch, magnitude, phasor, power

        def is_active(count, residual):
            return (count < max_iterations) & jnp.isfinite(residual) & (residual > tolerance)

        def advance(carry):
            count, x, residual, point, factor = carry
            active = is_active(count, residual)
            dx, factor = self._solve_newton_system(x, point, (p, q), active, factor)
            x = jnp.where(active[..., None], x - damping * dx, x)
            point = equations(x)
            return count + active.astype(jnp.int32), x, jnp.max(jnp.abs(point[0]), axis=-1), point, factor

        if start is not None:
            power, coefficients, substitute = start
            mismatch = _power_mismatch(power, p, q, self.p_idx, self.q_idx)
            start_residual = jnp.max(jnp.abs(mismatch))
            active = is_active(0, start_residual)
            rhs = jnp.where(active, mismatch, 0.)
            estimate = jnp.where(active, substitute(rhs), 0.)
            dx = estimate
            if coefficients is not None:
                dx = self.native_lu._checked_solution(coefficients, rhs, estimate, substitute)
            initial_x = jnp.where(active, self.x_free_init - damping * dx, self.x_free_init)
            point = equations(initial_x)
            residual = jnp.where(active, jnp.max(jnp.abs(point[0])), start_residual)
            count = active.astype(jnp.int32)
        else:
            point = equations(initial_x)
            residual = jnp.max(jnp.abs(point[0]), axis=-1)
            count = jnp.zeros(residual.shape, jnp.int32)
        iterations, x, residual, _, factor = jax.lax.while_loop(
            lambda carry: jnp.any(is_active(carry[0], carry[2])), advance,
            (count, initial_x, residual, point, factor),
        )
        return x, residual, iterations, factor

    def _single_solve_impl(self, p_inj, q_inj, initial_x, max_iterations, damping, convergence_tolerance,
                           adjoint_diagnostic=None):
        x_free, residual, iterations, _ = self._newton(
            initial_x, jax.lax.stop_gradient(p_inj), jax.lax.stop_gradient(q_inj),
            max_iterations, damping, convergence_tolerance,
        )
        converged = jnp.isfinite(residual) & (residual <= convergence_tolerance)
        solver_context = converged if self.linear_solver in DIRECT_LINEAR_SOLVERS else ()
        x_free = self._attach_root_gradient(x_free, p_inj, q_inj, converged, solver_context, adjoint_diagnostic)
        return x_free, residual, iterations

    @cached_property
    def _fixed_start(self):
        """Reuse the Jacobian at the default voltage for different injections.

        Store the initial powers (buses,), optional sparse entries (nnz,)
        and the solve (n,) -> (n,). Supplied starts bypass this property.
        """
        if self.linear_solver != "native_lu":
            return None
        n = self.native_lu.dimension
        dense, prepare = self.native_lu.fixed_response()
        if not dense and prepare is None:
            return None

        def initial_jacobian(x):
            """Return bus powers and a dense solve or (nnz,) Jacobian entries at x (n,)."""
            point = _polar_operating_point(x, *self._model_context)
            coefficients = self._jacobian_at(*point)
            if dense:
                jacobian = jnp.zeros((n, n), coefficients.dtype)
                jacobian = jacobian.at[self.native_lu.rows, self.native_lu.columns].set(coefficients)
                if n <= UNROLLED_ORDER:
                    factors, _, permutation = jax.lax.linalg.lu(jacobian)
                    return point[-1], jax.tree_util.Partial(solve_initial_lu, factors, permutation)
                lu = jax.scipy.linalg.lu_factor(jacobian)
                return point[-1], jax.tree_util.Partial(jax.scipy.linalg.lu_solve, lu)
            return point[-1], coefficients

        def at_case_start(operation, vector):
            """Evaluate a fixed map on the (n,) voltage or (nnz,) entries once.

            The first call can occur inside jit or vmap. Compile the setup
            separately so the outer trace never stores a tracer in the
            solver. Eager execution uses the same equations.
            """
            if jax.config.jax_disable_jit:
                with jax.ensure_compile_time_eval():
                    return operation(vector)
            return jax.jit(operation).lower(vector).compile()(vector)

        power, first = at_case_start(initial_jacobian, self.x_free_init)
        if dense:
            return power, None, first
        substitute = at_case_start(prepare, first)
        if substitute is None:
            return None
        return power, first, substitute

    def _initial_coordinates(self, initial_voltage_pu, initial_angle_rad, max_iterations):
        """Take only free angles and PQ magnitudes from the voltage guess."""
        if initial_voltage_pu is None and initial_angle_rad is None:
            if max_iterations > 0 and self._fixed_start is not None:
                return None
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
        initial_x = self._initial_coordinates(initial_voltage_pu, initial_angle_rad, max_iterations)
        return self._solve_from_coordinates(
            p_inj, q_inj, initial_x, solver_state, int(max_iterations), float(damping),
            float(convergence_tolerance), adjoint_diagnostic,
        )

    def _solve_from_coordinates(self, p_inj, q_inj, initial_x, solver_state, max_iterations,
                                damping, convergence_tolerance, adjoint_diagnostic=None):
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
                max_iterations,
                damping,
                convergence_tolerance,
                adjoint_diagnostic,
            )
            if device_id != 0:
                solver_state = tuple(replace(factor, device_id=0) for factor in solver_state)
        else:
            x_free, residual, iterations = self._single_jit(
                p_inj,
                q_inj,
                initial_x,
                max_iterations,
                damping,
                convergence_tolerance,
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
        p = jnp.asarray(P_inj_batch, self.real_dtype)
        q = jnp.asarray(Q_inj_batch, self.real_dtype)
        initial_x = self._initial_coordinates(initial_voltage_pu, initial_angle_rad, max_iterations)
        states = jax.tree.map(lambda x: jnp.broadcast_to(x, (p.shape[0],) + x.shape), self.initial_state())
        if initial_x is not None:
            initial_x = jnp.broadcast_to(initial_x, (p.shape[0], self.x_free_init.size))
        members = (p, q, initial_x, states)
        return self._solve_batch(
            members, max_iterations=int(max_iterations), use_vmap=use_vmap,
            damping=float(self.newton_damping if damping is None else damping),
            convergence_tolerance=float(convergence_tolerance),
        )

    @partial(jax.jit, static_argnames=("self", "use_vmap", "max_iterations"))
    def _solve_batch(self, members, *, use_vmap, max_iterations, damping, convergence_tolerance):
        """Compile each batch schedule once, including the serial JAX map."""
        def solve_member(member):
            return self._solve_from_coordinates(*member, max_iterations, damping, convergence_tolerance)[:4]

        if use_vmap or self.cudss is not None:
            return jax.vmap(solve_member)(members)
        return jax.lax.map(solve_member, members)

    def mismatch_inf_norm_batch(self, V_mag_batch, Theta_batch, P_inj_batch, Q_inj_batch):
        V_mag_batch = jnp.asarray(V_mag_batch, dtype=self.real_dtype)
        Theta_batch = jnp.asarray(Theta_batch, dtype=self.real_dtype)
        P_inj_batch = jnp.asarray(P_inj_batch, dtype=self.real_dtype)
        Q_inj_batch = jnp.asarray(Q_inj_batch, dtype=self.real_dtype)

        def single_case(v_mag, theta, p_inj, q_inj):
            v_complex = v_mag * jnp.exp(1j * theta)
            i_complex = self.ybus @ v_complex
            s_calc = v_complex * jnp.conj(i_complex)
            return jnp.max(jnp.abs(_power_mismatch(s_calc, p_inj, q_inj, self.p_idx, self.q_idx)))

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
