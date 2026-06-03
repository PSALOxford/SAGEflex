"""Sparse Newton-Raphson AC transmission power-flow utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
from jax.experimental import sparse as jsparse


USE_X64 = os.getenv("PF_JAX_ENABLE_X64", "1").lower() not in {"0", "false", "no"}
jax.config.update("jax_enable_x64", USE_X64)

_SPARSE_DOT_DIMS = (((1,), (0,)), ((), ()))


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


def _solve_linear_system_jvp_gmres(
    jvp_fn,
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
):
    def left_precond(residual):
        r_theta = residual[:n_p]
        r_v = residual[n_p:]
        z_theta = jnp.matmul(inv_b_prime, r_theta / (v_current_p_idx + 1e-8))
        r_v_corr = r_v - jnp.matmul(g_block, z_theta)
        z_v = jnp.matmul(inv_b_double, r_v_corr / (v_current_q_idx + 1e-8))
        return jnp.concatenate([z_theta, z_v], axis=0)

    tol_k = jnp.maximum(jnp.minimum(0.01, jnp.linalg.norm(mismatch, ord=jnp.inf)), tol)
    dx, _ = jax.scipy.sparse.linalg.gmres(
        jvp_fn,
        mismatch,
        tol=tol_k,
        atol=atol,
        restart=restart,
        maxiter=maxiter,
        M=left_precond,
    )
    return jnp.where(jnp.all(jnp.isfinite(dx)), dx, jnp.zeros_like(dx))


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
    ):
        self.n_buses = int(Ybus.shape[0])
        x64_enabled = bool(jax.config.read("jax_enable_x64"))
        self.real_dtype = jnp.float64 if x64_enabled else jnp.float32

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

        ybus_dense = np.asarray(Ybus.toarray() if hasattr(Ybus, "toarray") else Ybus)
        y_imag = np.asarray(np.imag(ybus_dense), dtype=np.float64 if x64_enabled else np.float32)
        y_real = np.asarray(np.real(ybus_dense), dtype=np.float64 if x64_enabled else np.float32)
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

        self._single_solve_jit = jax.jit(self._single_solve_impl, static_argnums=(2,))
        self._batch_map_jit = jax.jit(self._batch_solve_map_impl, static_argnums=(2,))
        self._batch_vmap_jit = jax.jit(self._batch_solve_vmap_impl, static_argnums=(2,))

    def _single_solve_impl(self, p_inj, q_inj, num_iterations, damping):
        def step_fn(x_free, _):
            def mismatch_fn(x_state):
                return calc_mismatch(
                    x_state,
                    self.V_mag_base,
                    self.Theta_base,
                    self.Ybus_real_sparse,
                    self.Ybus_imag_sparse,
                    p_inj,
                    q_inj,
                    self.p_idx,
                    self.q_idx,
                )

            mismatch, jvp_fn = jax.linearize(mismatch_fn, x_free)
            v_pq = x_free[self.n_p :]
            v_full = self.V_mag_base.at[self.q_idx].set(v_pq)
            dx = _solve_linear_system_jvp_gmres(
                jvp_fn,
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
            )
            return x_free - damping * dx, jnp.max(jnp.abs(mismatch))

        return jax.lax.scan(step_fn, self.x_free_init, None, length=num_iterations)

    def _batch_solve_map_impl(self, P_inj_batch, Q_inj_batch, num_iterations, damping):
        return jax.lax.map(
            lambda x: self._single_solve_impl(x[0], x[1], num_iterations, damping),
            (P_inj_batch, Q_inj_batch),
        )

    def _batch_solve_vmap_impl(self, P_inj_batch, Q_inj_batch, num_iterations, damping):
        return jax.vmap(
            lambda p_inj, q_inj: self._single_solve_impl(
                p_inj,
                q_inj,
                num_iterations,
                damping,
            )
        )(P_inj_batch, Q_inj_batch)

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

    def solve(self, num_iterations=8, damping=None):
        if damping is None:
            damping = self.newton_damping
        x_free_final, errors = self._single_solve_jit(
            self.P_inj,
            self.Q_inj,
            int(num_iterations),
            float(damping),
        )
        v_mag, theta = self._reconstruct_states(x_free_final)
        return v_mag, theta, errors

    def solve_batch(self, P_inj_batch, Q_inj_batch, num_iterations=8, use_vmap=False, damping=None):
        if damping is None:
            damping = self.newton_damping
        P_inj_batch = jnp.asarray(P_inj_batch, dtype=self.real_dtype)
        Q_inj_batch = jnp.asarray(Q_inj_batch, dtype=self.real_dtype)
        if use_vmap:
            x_free_batch, errors_batch = self._batch_vmap_jit(
                P_inj_batch,
                Q_inj_batch,
                int(num_iterations),
                float(damping),
            )
        else:
            x_free_batch, errors_batch = self._batch_map_jit(
                P_inj_batch,
                Q_inj_batch,
                int(num_iterations),
                float(damping),
            )

        v_mag_batch, theta_batch = self._reconstruct_states_batch(x_free_batch)
        return v_mag_batch, theta_batch, errors_batch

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


def _build_ybus(base_mva: float, bus: np.ndarray, branch: np.ndarray):
    n_bus = bus.shape[0]
    status = branch[:, 10]
    r = branch[:, 2]
    x = branch[:, 3]
    b = branch[:, 4]
    tap = branch[:, 8].copy()
    tap[tap == 0.0] = 1.0
    shift = np.deg2rad(branch[:, 9])
    tap = tap * np.exp(1j * shift)
    y_series = status / (r + 1j * x)
    y_shunt = status * 1j * b / 2.0

    ytt = y_series + y_shunt
    yff = ytt / (tap * np.conj(tap))
    yft = -y_series / np.conj(tap)
    ytf = -y_series / tap

    f = branch[:, 0].astype(np.int32) - 1
    t = branch[:, 1].astype(np.int32) - 1
    rows = np.concatenate([f, f, t, t])
    cols = np.concatenate([f, t, f, t])
    data = np.concatenate([yff, yft, ytf, ytt])
    ybus = sp.coo_matrix((data, (rows, cols)), shape=(n_bus, n_bus)).tocsr()
    ybus = ybus + sp.diags((bus[:, 4] + 1j * bus[:, 5]) / base_mva, format="csr")
    ybus.sum_duplicates()
    return ybus, f, t, yff, yft, ytf, ytt


def load_transmission_case(case_name: str = "case14") -> TransmissionCase:
    if str(case_name).lower() != "case14":
        raise ValueError("Built-in transmission cases currently support only 'case14'.")

    base_mva, bus, gen, branch = _case14_raw()
    ybus, f, t, yff, yft, ytf, ytt = _build_ybus(base_mva, bus, branch)
    n_bus = bus.shape[0]

    p_gen = np.zeros(n_bus, dtype=np.float64)
    q_gen = np.zeros(n_bus, dtype=np.float64)
    online = gen[:, 7] > 0
    np.add.at(p_gen, gen[online, 0].astype(np.int32) - 1, gen[online, 1])
    np.add.at(q_gen, gen[online, 0].astype(np.int32) - 1, gen[online, 2])

    p_inj = (p_gen - bus[:, 2]) / base_mva
    q_inj = (q_gen - bus[:, 3]) / base_mva
    bus_types = bus[:, 1].astype(np.int32)
    slack_idx = np.where(bus_types == 3)[0].astype(np.int32)
    pv_idx = np.where(bus_types == 2)[0].astype(np.int32)
    pq_idx = np.where(bus_types == 1)[0].astype(np.int32)

    v_mag_init = np.ones(n_bus, dtype=np.float64)
    theta_init = np.zeros(n_bus, dtype=np.float64)
    v_mag_init[np.concatenate([slack_idx, pv_idx])] = bus[np.concatenate([slack_idx, pv_idx]), 7]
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


def _resolve_case_bus_idx(case: TransmissionCase, connection_bus: int, case_name: str) -> int:
    """Return the row index for a case bus id."""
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


def make_pv_connection_case(case_name: str, connection_bus: int) -> TransmissionCase:
    case = load_transmission_case(case_name)
    connection_bus_idx = _resolve_case_bus_idx(case, connection_bus, case_name)
    if connection_bus_idx in set(int(i) for i in case.slack_idx):
        raise ValueError("The hierarchical connection bus cannot be the slack bus.")
    load_mw = float(case.bus[connection_bus_idx, 2])
    load_mvar = float(case.bus[connection_bus_idx, 3])
    if abs(load_mw) <= 1e-9 and abs(load_mvar) <= 1e-9:
        raise ValueError(
            f"connection_bus={connection_bus} has no fixed load in {case_name}; choose an existing load bus."
        )

    pv_idx = np.unique(
        np.concatenate([case.pv_idx, np.array([connection_bus_idx], dtype=np.int32)])
    ).astype(np.int32)
    pq_idx = case.pq_idx[case.pq_idx != connection_bus_idx].astype(np.int32)
    v_mag_init = case.v_mag_init.copy()
    v_mag_init[connection_bus_idx] = case.bus[connection_bus_idx, 7]
    return TransmissionCase(
        **{
            **case.__dict__,
            "pv_idx": pv_idx,
            "pq_idx": pq_idx,
            "v_mag_init": v_mag_init,
        }
    )
