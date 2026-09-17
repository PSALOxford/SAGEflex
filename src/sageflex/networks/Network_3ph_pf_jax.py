import numpy as np
import matplotlib.pyplot as plt
import os
from functools import partial  # Essential for performance

import jax
import jax.experimental.sparse as jsparse
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab, gmres
import scipy.sparse as scipy_sparse

from sageflex.numerics.implicit import attach_implicit_vjp
from sageflex.numerics.linear_solvers import load_spineax_cudss
from .Network_3ph_pf import Network_3ph
from .precision import (
    POWER_FLOW_COMPLEX_DTYPE,
    POWER_FLOW_COMPLEX_NUMPY_DTYPE,
    require_power_flow_x64,
)

try:
    from jaxopt import AndersonAcceleration
except ImportError:
    AndersonAcceleration = None


_IMPLICIT_ADJOINT_RELATIVE_TOLERANCE = 1.0e-10
_IMPLICIT_ADJOINT_ABSOLUTE_TOLERANCE = 1.0e-12
_IMPLICIT_ADJOINT_MAX_ITERATIONS = 500
_IMPLICIT_ADJOINT_RESIDUAL_TOLERANCE = 1.0e-9
_SPARSE_Y_RELATIVE_TOLERANCE = 1.0e-10
_SPARSE_Y_ABSOLUTE_TOLERANCE = 1.0e-12
_SPARSE_Y_MAX_ITERATIONS = 500

def _safe_div(num, den):
    mask = jnp.abs(den) > 1e-6
    safe_den = jnp.where(mask, den, 1.0 + 0j)  # Already done this, ✓
    div_result = num / safe_den
    # Key: also stop_gradient the zero-value part of the result
    return jnp.where(mask, div_result, jax.lax.stop_gradient(jnp.zeros_like(div_result)))



def _calc_current_injections(v_curr, S_PQ_wye, S_PQ_del):
    # Wye Loads: I = -conj(S / V)
    i_wye = -jnp.conj(_safe_div(S_PQ_wye, v_curr))

    # Delta Loads: I = f(V_line_to_line)
    v_reshaped = v_curr.reshape(-1, 3)
    va, vb, vc = v_reshaped[:, 0], v_reshaped[:, 1], v_reshaped[:, 2]

    # Line-to-line voltages
    v_ab = va - vb
    v_bc = vb - vc
    v_ca = vc - va

    s_del_reshaped = S_PQ_del.reshape(-1, 3)
    s_ab, s_bc, s_ca = s_del_reshaped[:, 0], s_del_reshaped[:, 1], s_del_reshaped[:, 2]

    i_L_ab = -jnp.conj(_safe_div(s_ab, v_ab))
    i_L_bc = -jnp.conj(_safe_div(s_bc, v_bc))
    i_L_ca = -jnp.conj(_safe_div(s_ca, v_ca))

    i_del_a = i_L_ab - i_L_ca
    i_del_b = i_L_bc - i_L_ab
    i_del_c = i_L_ca - i_L_bc

    i_del = jnp.stack([i_del_a, i_del_b, i_del_c], axis=1).flatten()
    return i_wye + i_del


def _finalize_pf_outputs(
    v_final,
    Ysn,
    Yss,
    vs_pattern,
    line_idx_from,
    line_idx_to,
    line_Yseries,
):
    i_slack = jnp.matmul(Ysn, v_final) + jnp.matmul(Yss, vs_pattern)
    S_slack = vs_pattern * jnp.conj(i_slack) / 1e3

    v_total_flat = jnp.concatenate([vs_pattern, v_final])
    V_bus_all = v_total_flat.reshape(-1, 3)
    V_i = V_bus_all[line_idx_from]
    V_j = V_bus_all[line_idx_to]

    matmul_vec = lambda M, v: jnp.matmul(M, v)
    i_lines_res = jax.vmap(matmul_vec)(line_Yseries, V_i - V_j)
    S_lines_res = V_i * jnp.conj(i_lines_res) / 1e3
    return v_total_flat, i_slack, S_slack, i_lines_res, S_lines_res


def _fixed_point_map_implicit(v_curr, Z, v0, S_PQ_wye, S_PQ_del):
    """The equation V = F(V) that defines the implicit gradient."""
    i_inj = _calc_current_injections(v_curr, S_PQ_wye, S_PQ_del)
    return jnp.matmul(Z, i_inj) + v0


def _complex_primal_to_real(complex_vector):
    return jnp.concatenate([complex_vector.real, complex_vector.imag])


def _real_to_complex_primal(real_vector):
    vector_length = real_vector.shape[0] // 2
    return real_vector[:vector_length] + 1j * real_vector[vector_length:]


def _attach_implicit_vjp(
    v_star_real,
    Z,
    v0,
    S_PQ_wye,
    S_PQ_del,
    is_forward_converged,
    linear_solver,
):
    """Attach the checked fixed-point IFT used by explicit Z-bus."""
    transpose_solve = (
        _solve_transpose_gmres
        if linear_solver == "native_gmres"
        else _solve_transpose_bicgstab
    )
    return attach_implicit_vjp(
        _explicit_zbus_residual,
        transpose_solve,
        v_star_real,
        (S_PQ_wye, S_PQ_del),
        (Z, v0),
        (),
        is_forward_converged,
        _IMPLICIT_ADJOINT_RESIDUAL_TOLERANCE,
        _IMPLICIT_ADJOINT_ABSOLUTE_TOLERANCE,
    )


def _explicit_zbus_residual(voltage_real, powers, model_context):
    """Real fixed-point residual for the explicit dense-Z formulation."""
    wye_power, delta_power = powers
    Z, v0 = model_context
    voltage = _real_to_complex_primal(voltage_real)
    updated_voltage = _fixed_point_map_implicit(
        voltage,
        Z,
        v0,
        wye_power,
        delta_power,
    )
    return voltage_real - _complex_primal_to_real(updated_voltage)


def _solve_transpose_bicgstab(
    apply_transpose_jacobian,
    output_cotangent,
    root,
    parameters,
    model_context,
    solver_context,
):
    del root, parameters, model_context, solver_context
    solution, _ = bicgstab(
        apply_transpose_jacobian,
        output_cotangent,
        tol=_IMPLICIT_ADJOINT_RELATIVE_TOLERANCE,
        atol=_IMPLICIT_ADJOINT_ABSOLUTE_TOLERANCE,
        maxiter=_IMPLICIT_ADJOINT_MAX_ITERATIONS,
    )
    return solution


def _solve_transpose_gmres(
    apply_transpose_jacobian,
    output_cotangent,
    root,
    parameters,
    model_context,
    solver_context,
):
    del root, parameters, model_context, solver_context
    solution, _ = gmres(
        apply_transpose_jacobian,
        output_cotangent,
        tol=_IMPLICIT_ADJOINT_RELATIVE_TOLERANCE,
        atol=_IMPLICIT_ADJOINT_ABSOLUTE_TOLERANCE,
        maxiter=_IMPLICIT_ADJOINT_MAX_ITERATIONS,
    )
    return solution

# ==============================================================================
# 1. PURE FUNCTION: The Core Mathematical Logic
#    - No 'self'
#    - Only accepts JAX arrays
#    - Will be JIT compiled
# ==============================================================================
def _zbus_pf_core(
    # Static Data (Baked in via partial)
    Z, Yns, Ysn, Yss, 
    vs_pattern, 
    line_idx_from, line_idx_to, 
    line_Yseries, line_Yshunt,
    N_iter,
    tol_v,
    tol_i,
    # Dynamic Inputs (Arguments at runtime)
    S_PQ_wye, 
    S_PQ_del,
):
    """
    Core Z-Bus Power Flow calculation.
    """
    n_phases_total = Z.shape[0]
    n_buses_ns = n_phases_total // 3 
    
    # 1. Initialization
    # Replicate slack voltage pattern for all PQ buses for flat start
    vs_initial = jnp.tile(vs_pattern, n_buses_ns)
    
    # Calculate no-load voltage (constant vector)
    # v0 = -Z * Yns * Vs_slack
    v0 = jnp.matmul(-Z, jnp.matmul(Yns, vs_pattern))
    
    # Initial Step
    i_pq_init = _calc_current_injections(vs_initial, S_PQ_wye, S_PQ_del)
    dv_init = jnp.sum(jnp.abs(vs_initial))
    di_init = jnp.sum(jnp.abs(i_pq_init))

    # 2. Iteration Loop (lax.while_loop for early stopping)
    def condition(carry):
        k, _, _, dv_prev, di_prev = carry
        not_converged = (dv_prev > tol_v) | (di_prev > tol_i)
        return (k < N_iter) & not_converged

    def body(carry):
        k, v_prev, i_pq_prev, _, _ = carry
        v_new = jnp.matmul(Z, i_pq_prev) + v0
        i_pq_new = _calc_current_injections(v_new, S_PQ_wye, S_PQ_del)
        dv_step = jnp.sum(jnp.abs(v_new - v_prev))
        di_step = jnp.sum(jnp.abs(i_pq_new - i_pq_prev))
        return (k + 1, v_new, i_pq_new, dv_step, di_step)

    init_carry = (0, vs_initial, i_pq_init, dv_init, di_init)
    iterations, v_final, _, dv_final, di_final = jax.lax.while_loop(
        condition, body, init_carry
    )

    v_total_flat, i_slack, S_slack, i_lines_res, S_lines_res = _finalize_pf_outputs(
        v_final, Ysn, Yss, vs_pattern, line_idx_from, line_idx_to, line_Yseries
    )
    return (
        v_total_flat,
        dv_final,
        di_final,
        i_slack,
        S_slack,
        i_lines_res,
        S_lines_res,
        jnp.asarray(iterations, dtype=jnp.int32),
    )


def _anderson_pf_core(
    Z, Yns, Ysn, Yss,
    vs_pattern,
    line_idx_from, line_idx_to,
    line_Yseries, line_Yshunt,
    N_iter,
    tol_v,
    tol_i,
    anderson_history,
    S_PQ_wye,
    S_PQ_del,
):
    if AndersonAcceleration is None:
        raise ImportError("jaxopt is not installed, cannot run Anderson power flow.")

    n_phases_total = Z.shape[0]
    n_buses_ns = n_phases_total // 3
    vs_initial = jnp.tile(vs_pattern, n_buses_ns)
    v0 = jnp.matmul(-Z, jnp.matmul(Yns, vs_pattern))

    def fixed_point_map(v_curr):
        i_curr = _calc_current_injections(v_curr, S_PQ_wye, S_PQ_del)
        return jnp.matmul(Z, i_curr) + v0

    solver = AndersonAcceleration(
        fixed_point_fun=fixed_point_map,
        maxiter=N_iter,
        tol=max(tol_v, tol_i),
        history_size=anderson_history,
        ridge=1e-10,
    )
    sol = solver.run(vs_initial)
    v_final = sol.params

    i_final = _calc_current_injections(v_final, S_PQ_wye, S_PQ_del)
    v_next = fixed_point_map(v_final)
    i_next = _calc_current_injections(v_next, S_PQ_wye, S_PQ_del)
    dv_final = jnp.sum(jnp.abs(v_next - v_final))
    di_final = jnp.sum(jnp.abs(i_next - i_final))

    v_total_flat, i_slack, S_slack, i_lines_res, S_lines_res = _finalize_pf_outputs(
        v_final, Ysn, Yss, vs_pattern, line_idx_from, line_idx_to, line_Yseries
    )
    return v_total_flat, dv_final, di_final, i_slack, S_slack, i_lines_res, S_lines_res


def _zbus_pf_core_scan(
    Z, Yns, Ysn, Yss, 
    vs_pattern, 
    line_idx_from, line_idx_to, 
    line_Yseries, line_Yshunt,
    N_iter,
    # Dynamic Inputs
    S_PQ_wye, 
    S_PQ_del,
):
    """
    Core Z-Bus PF using lax.scan (fixed iterations) for Direct Unrolling (BPTT).
    Unlike _zbus_pf_core (while_loop), this is differentiable via unrolling.
    """
    n_phases_total = Z.shape[0]
    n_buses_ns = n_phases_total // 3 
    
    # 1. Initialization
    vs_initial = jnp.tile(vs_pattern, n_buses_ns)
    v0 = jnp.matmul(-Z, jnp.matmul(Yns, vs_pattern))
    
    i_pq_init = _calc_current_injections(vs_initial, S_PQ_wye, S_PQ_del)

    # 2. Key difference: scan loop
    def step_function(carry, _):
        v_prev, i_pq_prev, _, _ = carry
        
        # v[k] = Z * I[k-1] + v0
        v_new = jnp.matmul(Z, i_pq_prev) + v0
        
        # I[k] = f(v[k])
        i_pq_new = _calc_current_injections(v_new, S_PQ_wye, S_PQ_del)
        
        # Convergence metrics (computed but not used for stopping)
        dv_step = jnp.sum(jnp.abs(v_new - v_prev))
        di_step = jnp.sum(jnp.abs(i_pq_new - i_pq_prev))
        
        return (v_new, i_pq_new, dv_step, di_step), None

    init_carry = (
        vs_initial,
        i_pq_init,
        jnp.asarray(jnp.inf, dtype=vs_initial.real.dtype),
        jnp.asarray(jnp.inf, dtype=vs_initial.real.dtype),
    )
    
    # Run loop
    iteration_budget = min(N_iter, 20)
    (v_final, _, dv_final, di_final), _ = jax.lax.scan(
        step_function,
        init_carry,
        None,
        length=iteration_budget,
    )

    v_total_flat, i_slack, S_slack, i_lines_res, S_lines_res = _finalize_pf_outputs(
        v_final, Ysn, Yss, vs_pattern, line_idx_from, line_idx_to, line_Yseries
    )
    
    return (
        v_total_flat,
        dv_final,
        di_final,
        i_slack,
        S_slack,
        i_lines_res,
        S_lines_res,
        jnp.asarray(iteration_budget, dtype=jnp.int32),
    )

def _zbus_pf_imp_core_dscan(
    # Static Data (Baked in via partial)
    Z, Yns, Ysn, Yss, 
    vs_pattern, 
    line_idx_from, line_idx_to, 
    line_Yseries, line_Yshunt,
    N_iter,
    tol_v,
    tol_i,
    # Dynamic Inputs (Arguments at runtime)
    S_PQ_wye, 
    S_PQ_del,
):
    """
    Direct Unrolling version of Z-Bus PF (Backprop through Time).
    Simply calls the scan-based core.
    """
    return _zbus_pf_core_scan(
        Z, Yns, Ysn, Yss, vs_pattern, line_idx_from, line_idx_to, line_Yseries, line_Yshunt,
        N_iter, S_PQ_wye, S_PQ_del
    )





def _zbus_pf_imp_core(
    # Static Data (Baked in via partial)
    Z, Yns, Ysn, Yss, 
    vs_pattern, 
    line_idx_from, line_idx_to, 
    line_Yseries, line_Yshunt,
    N_iter,
    tol_v,
    tol_i,
    linear_solver,
    # Dynamic Inputs (Arguments at runtime)
    S_PQ_wye, 
    S_PQ_del,
):
    """
    Implicit Differentiation version of Z-Bus PF.
    Runs forward pass (Adaptive while_loop), stops gradient on INPUTS to allow while_loop, 
    attaches the implicit VJP, and reconstructs outputs.
    """
    # 1. Run Original Solver (Black Box Forward Pass)
    # CRITICAL OPTIMIZATION: Stop gradients on INPUTS passed to the solver.
    # This prevents JAX from trying to differentiate through the `while_loop` (which fails in reverse mode).
    # Since we use implicit differentiation, we don't need gradients through the solver loop anyway.
    S_w_detached = jax.lax.stop_gradient(S_PQ_wye)
    S_d_detached = jax.lax.stop_gradient(S_PQ_del)
    
    # Use standard core function (with while_loop)
    (
        v_total_flat_original,
        dv_final,
        di_final,
        _,
        _,
        _,
        _,
        iterations,
    ) = _zbus_pf_core(
        Z, Yns, Ysn, Yss, vs_pattern, line_idx_from, line_idx_to, line_Yseries, line_Yshunt,
        N_iter, tol_v, tol_i, S_w_detached, S_d_detached
    )

    # jax.debug.print("PF convergence: dv={}, di={}", dv_final, di_final)
    
    # 2. Prepare Constants for Jacobian
    v0 = jnp.matmul(-Z, jnp.matmul(Yns, vs_pattern))
    is_forward_converged = (
        jnp.isfinite(dv_final)
        & jnp.isfinite(di_final)
        & (dv_final <= tol_v)
        & (di_final <= tol_i)
    )
    
    # 3. Attach the implicit VJP to the solved non-slack voltage.
    solved_voltage = v_total_flat_original[3:]
    # Attach the implicit gradient through an explicitly real identity. The
    # returned complex voltage is value-wise identical to the converged solve.
    v_ns_imp_real = _attach_implicit_vjp(
        _complex_primal_to_real(solved_voltage),
        Z,
        v0,
        S_PQ_wye,
        S_PQ_del,
        is_forward_converged,
        linear_solver,
    )
    v_ns_imp = _real_to_complex_primal(v_ns_imp_real)
    
    # 4. Reconstruct Outputs (Differentiable Post-Processing)
    # We must recalculate line currents/powers using 'v_ns_imp' 
    # so they inherit the efficient implicit gradient.
    
    v_total_flat, i_slack, S_slack, i_lines_res, S_lines_res = _finalize_pf_outputs(
        v_ns_imp,
        Ysn,
        Yss,
        vs_pattern,
        line_idx_from,
        line_idx_to,
        line_Yseries
    )
    
    return (
        v_total_flat,
        dv_final,
        di_final,
        i_slack,
        S_slack,
        i_lines_res,
        S_lines_res,
        iterations,
    )


def _solve_sparse_y_native(y_sparse, right_hand_side, linear_solver):
    """Solve one fixed sparse-Y system with a JAX-native Krylov method."""
    matvec = lambda voltage: y_sparse @ voltage
    if linear_solver == "native_gmres":
        voltage, _ = gmres(
            matvec,
            right_hand_side,
            tol=_SPARSE_Y_RELATIVE_TOLERANCE,
            atol=_SPARSE_Y_ABSOLUTE_TOLERANCE,
            maxiter=_SPARSE_Y_MAX_ITERATIONS,
        )
    else:
        voltage, _ = bicgstab(
            matvec,
            right_hand_side,
            tol=_SPARSE_Y_RELATIVE_TOLERANCE,
            atol=_SPARSE_Y_ABSOLUTE_TOLERANCE,
            maxiter=_SPARSE_Y_MAX_ITERATIONS,
        )
    return voltage


def _implicit_y_fixed_point_core(
    solve_y,
    y_sparse,
    Yns,
    Ysn,
    Yss,
    vs_pattern,
    line_idx_from,
    line_idx_to,
    line_Yseries,
    N_iter,
    tol_v,
    tol_i,
    S_PQ_wye,
    S_PQ_del,
):
    """Z-bus fixed point evaluated by sparse solves with ``Y``."""
    n_buses_ns = S_PQ_wye.shape[0] // 3
    initial_voltage = jnp.tile(vs_pattern, n_buses_ns)
    initial_current = _calc_current_injections(
        initial_voltage,
        S_PQ_wye,
        S_PQ_del,
    )
    slack_current = jnp.matmul(Yns, vs_pattern)

    def should_continue(carry):
        iteration, _, _, voltage_change, current_change = carry
        has_not_converged = (
            (voltage_change > tol_v) | (current_change > tol_i)
        )
        return (iteration < N_iter) & has_not_converged

    def iteration_step(carry):
        iteration, previous_voltage, previous_current, _, _ = carry
        voltage = solve_y(previous_current - slack_current)
        current = _calc_current_injections(
            voltage,
            S_PQ_wye,
            S_PQ_del,
        )
        voltage_change = jnp.sum(jnp.abs(voltage - previous_voltage))
        current_change = jnp.sum(jnp.abs(current - previous_current))
        return (
            iteration + 1,
            voltage,
            current,
            voltage_change,
            current_change,
        )

    iteration, voltage, current, voltage_change, current_change = jax.lax.while_loop(
        should_continue,
        iteration_step,
        (
            jnp.asarray(0, dtype=jnp.int32),
            initial_voltage,
            initial_current,
            jnp.sum(jnp.abs(initial_voltage)),
            jnp.sum(jnp.abs(initial_current)),
        ),
    )
    outputs = _finalize_pf_outputs(
        voltage,
        Ysn,
        Yss,
        vs_pattern,
        line_idx_from,
        line_idx_to,
        line_Yseries,
    )
    kcl_residual = jnp.max(
        jnp.abs(y_sparse @ voltage + slack_current - current)
    )
    current_residual = jnp.maximum(current_change, kcl_residual)
    return (
        outputs[0],
        voltage_change,
        current_residual,
        outputs[1],
        outputs[2],
        outputs[3],
        outputs[4],
        iteration,
    )


def _implicit_y_fixed_trace_core(
    solve_y,
    y_sparse,
    Yns,
    Ysn,
    Yss,
    vs_pattern,
    line_idx_from,
    line_idx_to,
    line_Yseries,
    N_iter,
    S_PQ_wye,
    S_PQ_del,
):
    """Readable fixed nonlinear trace used by direct unrolling."""
    iteration_count = min(N_iter, 20)
    n_buses_ns = S_PQ_wye.shape[0] // 3
    initial_voltage = jnp.tile(vs_pattern, n_buses_ns)
    initial_current = _calc_current_injections(
        initial_voltage,
        S_PQ_wye,
        S_PQ_del,
    )
    slack_current = jnp.matmul(Yns, vs_pattern)

    def iteration_step(carry, _):
        previous_voltage, previous_current, _, _ = carry
        voltage = solve_y(previous_current - slack_current)
        current = _calc_current_injections(
            voltage,
            S_PQ_wye,
            S_PQ_del,
        )
        voltage_change = jnp.sum(jnp.abs(voltage - previous_voltage))
        current_change = jnp.sum(jnp.abs(current - previous_current))
        return (voltage, current, voltage_change, current_change), None

    (voltage, current, voltage_change, current_change), _ = jax.lax.scan(
        iteration_step,
        (
            initial_voltage,
            initial_current,
            jnp.sum(jnp.abs(initial_voltage)),
            jnp.sum(jnp.abs(initial_current)),
        ),
        None,
        length=iteration_count,
    )
    outputs = _finalize_pf_outputs(
        voltage,
        Ysn,
        Yss,
        vs_pattern,
        line_idx_from,
        line_idx_to,
        line_Yseries,
    )
    kcl_residual = jnp.max(
        jnp.abs(y_sparse @ voltage + slack_current - current)
    )
    current_residual = jnp.maximum(current_change, kcl_residual)
    return (
        outputs[0],
        voltage_change,
        current_residual,
        outputs[1],
        outputs[2],
        outputs[3],
        outputs[4],
        iteration_count,
    )


def _solve_ybus_transpose_cudss(
    apply_transpose_jacobian,
    output_cotangent,
    root,
    parameters,
    model_context,
    solver_context,
):
    """Solve the KCL adjoint by repeated direct ``Y.H`` solves."""
    wye_power, delta_power = parameters
    cudss = load_spineax_cudss()

    def current_from_voltage(voltage_real):
        return _complex_primal_to_real(
            _calc_current_injections(
                _real_to_complex_primal(voltage_real),
                wye_power,
                delta_power,
            )
        )

    _, current_pullback = jax.vjp(current_from_voltage, root)

    def should_continue(carry):
        iteration, _, relative_change = carry
        return (
            (iteration < _IMPLICIT_ADJOINT_MAX_ITERATIONS)
            & (relative_change > _IMPLICIT_ADJOINT_RELATIVE_TOLERANCE)
        )

    def iteration_step(carry):
        iteration, previous_adjoint, _ = carry
        right_hand_side = output_cotangent + current_pullback(
            previous_adjoint
        )[0]
        adjoint = _complex_primal_to_real(
            cudss.solve(
                solver_context,
                _real_to_complex_primal(right_hand_side),
            )
        )
        relative_change = jnp.linalg.norm(
            adjoint - previous_adjoint
        ) / jnp.maximum(jnp.linalg.norm(adjoint), 1.0)
        return iteration + 1, adjoint, relative_change

    _, adjoint, _ = jax.lax.while_loop(
        should_continue,
        iteration_step,
        (
            jnp.asarray(0, dtype=jnp.int32),
            jnp.zeros_like(output_cotangent),
            jnp.asarray(jnp.inf, dtype=output_cotangent.dtype),
        ),
    )
    return adjoint


def _implicit_y_vjp_core(
    solve_y,
    transpose_solve,
    solver_context,
    y_sparse,
    Yns,
    Ysn,
    Yss,
    vs_pattern,
    line_idx_from,
    line_idx_to,
    line_Yseries,
    N_iter,
    tol_v,
    tol_i,
    S_PQ_wye,
    S_PQ_del,
):
    """Sparse-Y forward solve with a checked converged-root VJP."""
    detached_wye = jax.lax.stop_gradient(S_PQ_wye)
    detached_delta = jax.lax.stop_gradient(S_PQ_del)
    (
        full_voltage,
        voltage_change,
        current_residual,
        _,
        _,
        _,
        _,
        iterations,
    ) = _implicit_y_fixed_point_core(
        solve_y,
        y_sparse,
        Yns,
        Ysn,
        Yss,
        vs_pattern,
        line_idx_from,
        line_idx_to,
        line_Yseries,
        N_iter,
        tol_v,
        tol_i,
        detached_wye,
        detached_delta,
    )
    solved_voltage = full_voltage[3:]
    forward_is_converged = (
        jnp.isfinite(voltage_change)
        & jnp.isfinite(current_residual)
        & (voltage_change <= tol_v)
        & (current_residual <= tol_i)
    )
    slack_current = jnp.matmul(Yns, vs_pattern)

    voltage_real = attach_implicit_vjp(
        _implicit_y_kcl_residual,
        transpose_solve,
        _complex_primal_to_real(solved_voltage),
        (S_PQ_wye, S_PQ_del),
        (y_sparse, slack_current),
        solver_context,
        forward_is_converged,
        _IMPLICIT_ADJOINT_RESIDUAL_TOLERANCE,
        _IMPLICIT_ADJOINT_ABSOLUTE_TOLERANCE,
    )
    outputs = _finalize_pf_outputs(
        _real_to_complex_primal(voltage_real),
        Ysn,
        Yss,
        vs_pattern,
        line_idx_from,
        line_idx_to,
        line_Yseries,
    )
    return (
        outputs[0],
        voltage_change,
        current_residual,
        outputs[1],
        outputs[2],
        outputs[3],
        outputs[4],
        iterations,
    )


def _implicit_y_kcl_residual(voltage_real, powers, model_context):
    """Real KCL residual for an implicit sparse-Y Z-bus solve."""
    wye_power, delta_power = powers
    y_sparse, slack_current = model_context
    voltage = _real_to_complex_primal(voltage_real)
    current = _calc_current_injections(
        voltage,
        wye_power,
        delta_power,
    )
    return _complex_primal_to_real(
        y_sparse @ voltage + slack_current - current
    )



# ==============================================================================
# 2. CLASS WRAPPER: Manages State and Compiles the Function
# ==============================================================================
class Network_3ph_jax(Network_3ph):
    def __init__(
        self,
        network_name='ieee13',
        power_flow='explicit_zbus',
        linear_solver='native_bicgstab',
    ):
        require_power_flow_x64()
        # Default construction
        self.Vslack = 4.16e3
        self.Vslack_ph = self.Vslack/np.sqrt(3)
        self.N_iter = 100
        self.tol_v = 1e-3 # this is generally enough because the unit is in V and A
        self.tol_i = 1e-3
        self.anderson_history = 8
        self.diff_method = "implicit"
        self.power_flow = power_flow
        self.linear_solver = linear_solver
        
        # The legacy file loaders reuse these empty table schemas.
        self.setup_network_ieee13()
        if network_name == 'eulv_reduced':
            self.setup_network_eulv_reduced(updateYZ=False)
        elif network_name == 'eulv':
            self.setup_network_eulv(updateYZ=False)
        elif network_name == 'ieee123':
            self.setup_network_ieee123(updateYZ=False)
        elif network_name != 'ieee13':
            raise ValueError(f"Unknown network name: {network_name}")
        
        self.update_YandZ()
        self.set_pf_limits(0.95*self.Vslack_ph,
                           1.05*self.Vslack_ph,
                           1000e3/self.Vslack_ph)
        
        # --- OPTIMIZATION START ---
        # Move static matrices to JAX Device (GPU) immediately
        # This prevents CPU-GPU data transfer overhead during the loop
        self.Z_jax = (
            jax.device_put(jnp.array(self.Z))
            if power_flow == "explicit_zbus"
            else None
        )
        self.Yns_jax = jax.device_put(jnp.array(self.Yns))
        self.Ysn_jax = jax.device_put(jnp.array(self.Ysn))
        self.Yss_jax = jax.device_put(jnp.array(self.Yss))
        self.Y_sparse_jax = None
        self.y_factor = None
        self.yh_factor = None
        if power_flow == "implicit_zbus":
            y_csr = scipy_sparse.csr_matrix(np.asarray(self.Y))
            y_csr.eliminate_zeros()
            y_csr.sort_indices()
            self.Y_sparse_jax = jsparse.BCSR(
                (
                    jax.device_put(
                        jnp.asarray(y_csr.data, dtype=jnp.complex128)
                    ),
                    jax.device_put(
                        jnp.asarray(y_csr.indices, dtype=jnp.int32)
                    ),
                    jax.device_put(
                        jnp.asarray(y_csr.indptr, dtype=jnp.int32)
                    ),
                ),
                shape=y_csr.shape,
            )
        if power_flow == "implicit_zbus" and linear_solver == "spineax_cudss":
            cudss = load_spineax_cudss()
            self.y_factor = cudss.factorize(
                cudss.analyze(
                    self.Y_sparse_jax.data,
                    self.Y_sparse_jax.indptr,
                    self.Y_sparse_jax.indices,
                    mtype_id="general",
                    mview_id="full",
                ),
                self.Y_sparse_jax.data,
            )
            y_hermitian_csr = scipy_sparse.csr_matrix(
                np.asarray(self.Y).conj().T
            )
            y_hermitian_csr.eliminate_zeros()
            y_hermitian_csr.sort_indices()
            yh_values = jax.device_put(
                jnp.asarray(y_hermitian_csr.data, dtype=jnp.complex128)
            )
            yh_offsets = jax.device_put(
                jnp.asarray(y_hermitian_csr.indptr, dtype=jnp.int32)
            )
            yh_columns = jax.device_put(
                jnp.asarray(y_hermitian_csr.indices, dtype=jnp.int32)
            )
            self.yh_factor = cudss.factorize(
                cudss.analyze(
                    yh_values,
                    yh_offsets,
                    yh_columns,
                    mtype_id="general",
                    mview_id="full",
                ),
                yh_values,
            )
        
        aaa = np.exp(1j*np.pi*2/3)
        self.vs_pattern_jax = jax.device_put(
            jnp.array(
                [1, aaa**2, aaa], dtype=POWER_FLOW_COMPLEX_DTYPE
            ) * self.Vslack_ph
        )
        self.vs = np.array(
            [1, aaa**2, aaa], dtype=POWER_FLOW_COMPLEX_NUMPY_DTYPE
        ) * self.Vslack_ph
        
        # Placeholder for the compiled function
        self.fast_pf = None
        self.fast_pf_imp = None
        self.fast_pf_dscan = None
        self.fast_pf_anderson = None

        # Prepare line constants and compile the JIT function
        self.prepare_line_constants()

    def prepare_line_constants(self):
        """
        Prepares topology arrays and compiles the JIT function.
        """
        # 1. Create Mapping: Bus Name -> Integer Index
        bus_map = dict(zip(self.bus_df['name'], self.bus_df['number']))
        
        from_buses = []
        to_buses = []
        
        for i in range(len(self.line_df)):
            busA = self.line_df.iloc[i]['busA']
            busB = self.line_df.iloc[i]['busB']
            from_buses.append(bus_map[busA])
            to_buses.append(bus_map[busB])
            
        # 2. Store as JAX Arrays (Constants)
        self.line_idx_from = jax.device_put(jnp.array(from_buses, dtype=jnp.int32))
        self.line_idx_to = jax.device_put(jnp.array(to_buses, dtype=jnp.int32))
        
        self.line_Yseries = jax.device_put(jnp.array(self.list_Yseries))
        self.line_Yshunt = jax.device_put(jnp.array(self.list_Yshunt))

        # 3. COMPILE the function
        self.compile_pf()

    def compile_pf(self):
        """
        Binds static data to the core function using Partial, then JIT compiles.
        """
        print("Compiling JAX Power Flow...")
        
        # 'Partial' freezes the static arguments (network topology & impedance)
        # JAX will treat these as constants, enabling heavy optimization.
        if self.power_flow == "implicit_zbus":
            if self.linear_solver == "spineax_cudss":
                cudss = load_spineax_cudss()
                solve_y = lambda right_hand_side: cudss.solve(
                    self.y_factor,
                    right_hand_side,
                )
                transpose_solve = _solve_ybus_transpose_cudss
                solver_context = self.yh_factor
            else:
                solve_y = lambda right_hand_side: _solve_sparse_y_native(
                    self.Y_sparse_jax,
                    right_hand_side,
                    self.linear_solver,
                )
                transpose_solve = (
                    _solve_transpose_gmres
                    if self.linear_solver == "native_gmres"
                    else _solve_transpose_bicgstab
                )
                solver_context = ()
            common_y_arguments = (
                solve_y,
                self.Y_sparse_jax,
                self.Yns_jax,
                self.Ysn_jax,
                self.Yss_jax,
                self.vs_pattern_jax,
                self.line_idx_from,
                self.line_idx_to,
                self.line_Yseries,
            )
            self.fast_pf = jax.jit(
                partial(
                    _implicit_y_fixed_point_core,
                    *common_y_arguments,
                    self.N_iter,
                    self.tol_v,
                    self.tol_i,
                )
            )
            self.fast_pf_dscan = jax.jit(
                partial(
                    _implicit_y_fixed_trace_core,
                    *common_y_arguments,
                    self.N_iter,
                )
            )
            self.fast_pf_imp = jax.jit(
                partial(
                    _implicit_y_vjp_core,
                    solve_y,
                    transpose_solve,
                    solver_context,
                    self.Y_sparse_jax,
                    self.Yns_jax,
                    self.Ysn_jax,
                    self.Yss_jax,
                    self.vs_pattern_jax,
                    self.line_idx_from,
                    self.line_idx_to,
                    self.line_Yseries,
                    self.N_iter,
                    self.tol_v,
                    self.tol_i,
                )
            )
            self.fast_pf_anderson = None
            return

        pf_with_constants = partial(
            _zbus_pf_core,
            self.Z_jax, 
            self.Yns_jax, 
            self.Ysn_jax, 
            self.Yss_jax, 
            self.vs_pattern_jax,
            self.line_idx_from, 
            self.line_idx_to, 
            self.line_Yseries, 
            self.line_Yshunt,
            self.N_iter,
            self.tol_v,
            self.tol_i,
        )
        self.fast_pf = jax.jit(pf_with_constants)

        # Compile Implicit Version as well
        pf_imp_with_constants = partial(
            _zbus_pf_imp_core,
            self.Z_jax, 
            self.Yns_jax, 
            self.Ysn_jax, 
            self.Yss_jax, 
            self.vs_pattern_jax,
            self.line_idx_from, 
            self.line_idx_to, 
            self.line_Yseries, 
            self.line_Yshunt,
            self.N_iter,
            self.tol_v,
            self.tol_i,
            self.linear_solver,
        )
        self.fast_pf_imp = jax.jit(pf_imp_with_constants)

        # Compile Direct Unfold Version
        pf_dscan_with_constants = partial(
            _zbus_pf_imp_core_dscan,
            self.Z_jax, 
            self.Yns_jax, 
            self.Ysn_jax, 
            self.Yss_jax, 
            self.vs_pattern_jax,
            self.line_idx_from, 
            self.line_idx_to, 
            self.line_Yseries, 
            self.line_Yshunt,
            self.N_iter,
            self.tol_v,
            self.tol_i,
        )
        self.fast_pf_dscan = jax.jit(pf_dscan_with_constants)

        if AndersonAcceleration is not None:
            anderson_pf_with_constants = partial(
                _anderson_pf_core,
                self.Z_jax,
                self.Yns_jax,
                self.Ysn_jax,
                self.Yss_jax,
                self.vs_pattern_jax,
                self.line_idx_from,
                self.line_idx_to,
                self.line_Yseries,
                self.line_Yshunt,
                self.N_iter,
                self.tol_v,
                self.tol_i,
                self.anderson_history,
            )
            self.fast_pf_anderson = jax.jit(anderson_pf_with_constants)

        else:
            self.fast_pf_anderson = None

    def update_YandZ(self):
        # Z is still needed once for voltage-sensitivity metadata; neither JAX
        # solver uses the full-network inverse Znet (which includes the slack).
        super().update_YandZ(include_network_impedance=False)

    def release_dense_impedance(self):
        """Discard the build-only dense impedance in implicit-Y mode."""
        if self.power_flow == "implicit_zbus" and hasattr(self, "Z"):
            del self.Z

    def zbus_pf_jax(self, S_loads=None, S_PQ_wye=None, S_PQ_del=None):
        """
        Wrapper to call the pre-compiled JIT function.
        """
        # Ensure inputs are present (handling optional arguments if needed)
        if S_PQ_wye is None or S_PQ_del is None:
             raise ValueError("S_PQ_wye and S_PQ_del must be provided")

        # Call the compiled function
        # We do NOT pass self.Z, self.Y, etc., because they are already baked in.
        return self.fast_pf(S_PQ_wye, S_PQ_del)

    def anderson_pf_jax(self, S_loads=None, S_PQ_wye=None, S_PQ_del=None):
        if self.fast_pf_anderson is None:
            raise ImportError("jaxopt is not installed, Anderson power flow is unavailable.")
        if S_PQ_wye is None or S_PQ_del is None:
             raise ValueError("S_PQ_wye and S_PQ_del must be provided")
        return self.fast_pf_anderson(S_PQ_wye, S_PQ_del)

    def zbus_pf_jax_imp(self, S_loads=None, S_PQ_wye=None, S_PQ_del=None, method=None):
        """
        Runs differentiable power flow.
        
        Args:
            method: ``"implicit"`` or ``"unrolled"``.
                    If None, uses self.diff_method.
        """
        # Ensure inputs are present (handling optional arguments if needed)
        if S_PQ_wye is None or S_PQ_del is None:
             raise ValueError("S_PQ_wye and S_PQ_del must be provided")

        if method is None:
            method = self.diff_method
            
        if method == "implicit":
            # Call the compiled implicitly differentiated function
            return self.fast_pf_imp(S_PQ_wye, S_PQ_del)
        elif method == "unrolled":
             # Call the compiled directly unrolled function
            return self.fast_pf_dscan(S_PQ_wye, S_PQ_del)
        else:
            raise ValueError(
                f"Unknown method details: {method}. Use "
                "'implicit' or 'unrolled'."
            )


    def get_zbus_pf_inps_from_bus_df(self):
        """
        Prepares input arrays for Z-Bus PF from DataFrame.
        """
        # Logic matches previous version, extracting data from Pandas
        # Note: This part runs on CPU because Pandas is CPU-bound
        pa = self.bus_df['Pa'].iloc[1:].values.astype(float) * 1e3
        pb = self.bus_df['Pb'].iloc[1:].values.astype(float) * 1e3
        pc = self.bus_df['Pc'].iloc[1:].values.astype(float) * 1e3
        qa = self.bus_df['Qa'].iloc[1:].values.astype(float) * 1e3
        qb = self.bus_df['Qb'].iloc[1:].values.astype(float) * 1e3
        qc = self.bus_df['Qc'].iloc[1:].values.astype(float) * 1e3
        
        S_loads = np.zeros(
            len(pa) * 3, dtype=POWER_FLOW_COMPLEX_NUMPY_DTYPE
        )
        S_loads[0::3] = pa + 1j * qa
        S_loads[1::3] = pb + 1j * qb
        S_loads[2::3] = pc + 1j * qc
        S_loads = np.nan_to_num(S_loads)
        
        S_PQ_wye = np.zeros_like(S_loads)
        S_PQ_del = np.zeros_like(S_loads)
        
        connect = self.bus_df['connect'].iloc[1:].values
        is_wye = (connect == 'Y')
        is_delta = (connect == 'D')
        
        is_wye_flat = np.repeat(is_wye, 3)
        is_delta_flat = np.repeat(is_delta, 3)
        
        np.putmask(S_PQ_wye, is_wye_flat, S_loads)
        np.putmask(S_PQ_del, is_delta_flat, S_loads)
        
        # Convert to JAX arrays (Input for the JIT function)
        return jnp.array(S_loads), jnp.array(S_PQ_wye), jnp.array(S_PQ_del)
# ==============================================================================

if __name__ == "__main__":
    '''
    The following content is for 1) init env, 2) send action to env, and 3) update env, which are core to a RL task.
    '''
    # initialise the network (environment)
    network = Network_3ph_jax()

    # set power injections at buses (send actions to env). The bus_df indices need to be >= 1, because bus 0 is the slack bus
    network.bus_df.loc[[5, 8, 10], 'Pa'] = 400 # 0--400
    network.bus_df.loc[[5, 8, 10], 'Qa'] = 200 # 0--200

    # update environment (env step)
    S_loads, S_PQ_wye, S_PQ_del = network.get_zbus_pf_inps_from_bus_df()
    (
        v,
        dv,
        di,
        i_slack,
        S_slack,
        i_lines_res,
        S_lines_res,
        _,
    ) = network.zbus_pf_jax(S_loads, S_PQ_wye, S_PQ_del)

    '''
    The following content is for visualisation and analysis of the results.
    '''
    ### get the voltage
    v = jnp.abs(v[3:])
    non_zero_index = jnp.nonzero(v)[0]
    v = v[non_zero_index]
    v = v / network.Vslack_ph  # normalise
    print('Voltage at buses:', v)
    # make a strip plot of the voltage for all buses
    plt.figure()
    plt.plot(v, 'o')
    plt.title('Voltage at buses')
    plt.xlabel('Bus number')
    plt.ylabel('Voltage (pu)')
    plt.grid(True)
    # save the figure to the parent folder of the script
    import os
    path = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(path, 'figures', 'voltage_at_buses_jax.png'))
