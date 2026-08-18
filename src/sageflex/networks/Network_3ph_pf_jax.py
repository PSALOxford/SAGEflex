import numpy as np
import matplotlib.pyplot as plt
import os
from functools import partial  # Essential for performance

import jax
import jax.numpy as jnp
from jax import custom_vjp
from jax.scipy.sparse.linalg import bicgstab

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


# --- The Identity Function with Custom Gradient ---

@custom_vjp
def _inject_implicit_gradient(v_star, Z, v0, S_PQ_wye, S_PQ_del):
    """
    Forward: Returns v_star as is (Identity).
    Backward: Ignores how v_star was calculated, computes dV/dS using Fixed Point Theorem.
    """
    return v_star

def _inject_implicit_gradient_fwd(v_star, Z, v0, S_PQ_wye, S_PQ_del):
    # Save inputs for backward pass
    # Z and v0 are Tracers here, so we pass them along
    return v_star, (v_star, Z, v0, S_PQ_wye, S_PQ_del)

def _inject_implicit_gradient_bwd(res, g):
    v_star, Z, v0, S_PQ_wye, S_PQ_del = res

    # --- Helper functions: complex <-> real conversion ---
    # GMRES must run in the real domain, because Power Flow (with conj) is not linear in the complex domain
    def to_real_flat(c_vec):
        return jnp.concatenate([c_vec.real, c_vec.imag])

    def to_complex(r_vec):
        n = r_vec.shape[0] // 2
        return r_vec[:n] + 1j * r_vec[n:]

    # 2. Perform complex VJP computation inside JAX
    # JAX's vjp correctly handles real gradient flow for non-holomorphic functions
    _, vjp_fun = jax.vjp(
        lambda v: _fixed_point_map_implicit(v, Z, v0, S_PQ_wye, S_PQ_del), 
        v_star
    )

    # --- Define the linear operator on the real domain A(x) = x - J^T x ---
    def apply_transpose_jacobian_real(vec_real):
        # 1. 还原为复数向量
        vec_c = to_complex(vec_real)
        
        j_t_vec_c = vjp_fun(vec_c)[0] # this computes (dF/dV)^H * vec
        
        # 3. 计算残差并转回实数
        out_c = vec_c - j_t_vec_c
        
        return to_real_flat(out_c) + 1e-5 * vec_real # for numerical stability

    # --- Solve the linear equation (I - J^T) * lambda = g ---
    g_real = to_real_flat(g)
    
    # Increase maxiter and use restart to improve robustness
    lambda_real, info = bicgstab(
        apply_transpose_jacobian_real, 
        g_real, 
        tol=1e-2, # can be lower for more accuracy, but for learning this is not necessary
        maxiter=100, 
        # restart=20
    )
    
    # If you are in debug mode, you can uncomment to view info (0 means success)
    # jax.debug.print("GMRES info: {}", info)

    # NaN Check for GMRES solution
    idx_nan = jnp.isnan(lambda_real)
    lambda_real = jnp.where(idx_nan, 0.0, lambda_real)
    
    # If info != 0 (failed to converge), we might want to mask gradients too, 
    # but GMRES often gives a usable approximate. 
    # However, let's zero out if it completely failed (NaNs).
    
    lambda_adj = to_complex(lambda_real)
    
    # --- Compute downstream gradients w.r.t. Input S ---
    _, vjp_fun_inputs = jax.vjp(
        lambda s_w, s_d: _fixed_point_map_implicit(v_star, Z, v0, s_w, s_d),
        S_PQ_wye, S_PQ_del
    )
    d_S_wye, d_S_del = vjp_fun_inputs(lambda_adj)
    
    # Z and v0 are treated as constant w.r.t the loop (for now), so None gradient
    return (None, None, None, d_S_wye, d_S_del)

_inject_implicit_gradient.defvjp(_inject_implicit_gradient_fwd, _inject_implicit_gradient_bwd)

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
    # Dynamic Inputs (Arguments at runtime)
    S_PQ_wye, 
    S_PQ_del,
):
    """
    Implicit Differentiation version of Z-Bus PF.
    Runs forward pass (Adaptive while_loop), stops gradient on INPUTS to allow while_loop, 
    injects implicit gradient, and reconstructs outputs.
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
    
    # 3. Detach and Reattach Gradient
    # Extract Non-Slack Voltages
    v_ns_original = v_total_flat_original[3:]
    
    # Although inputs were detached, the output is technically detached too. 
    # But for clarity and explicit correctness for `_inject_implicit_gradient` contract:
    v_ns_fixed = v_ns_original # Already no-grad
    
    # ATTACH the new implicit gradient
    # This function returns v_ns_fixed value-wise, but computes analytic gradients 
    # in the backward pass using ORIGINAL inputs (S_PQ_wye, S_PQ_del).
    v_ns_imp = _inject_implicit_gradient(
        v_ns_fixed, Z, v0, S_PQ_wye, S_PQ_del
    )
    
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



# ==============================================================================
# 2. CLASS WRAPPER: Manages State and Compiles the Function
# ==============================================================================
class Network_3ph_jax(Network_3ph):
    def __init__(self, network_name='ieee13'):
        require_power_flow_x64()
        # Default construction
        self.Vslack = 4.16e3
        self.Vslack_ph = self.Vslack/np.sqrt(3)
        self.N_iter = 100
        self.tol_v = 1e-3 # this is generally enough because the unit is in V and A
        self.tol_i = 1e-3
        self.anderson_history = 8
        self.diff_method = 'gmres_solver' # Default method: 'gmres_solver' or 'direct_unfold'
        
        self.setup_network_ieee13()
        if network_name == 'ieee13':
            self.setup_network_ieee13()
        elif network_name == 'eulv_reduced':
            self.setup_network_eulv_reduced()
        elif network_name == 'eulv':
            self.setup_network_eulv()
        elif network_name == 'ieee123':
            self.setup_network_ieee123()
        else:
            raise ValueError(f"Unknown network name: {network_name}")
        
        self.update_YandZ()
        self.set_pf_limits(0.95*self.Vslack_ph,
                           1.05*self.Vslack_ph,
                           1000e3/self.Vslack_ph)
        
        # --- OPTIMIZATION START ---
        # Move static matrices to JAX Device (GPU) immediately
        # This prevents CPU-GPU data transfer overhead during the loop
        self.Z_jax = jax.device_put(jnp.array(self.Z))
        self.Yns_jax = jax.device_put(jnp.array(self.Yns))
        self.Ysn_jax = jax.device_put(jnp.array(self.Ysn))
        self.Yss_jax = jax.device_put(jnp.array(self.Yss))
        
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
            method: 'gmres_solver' (Implicit Diff) or 'direct_unfold' (Scan Unrolling).
                    If None, uses self.diff_method.
        """
        # Ensure inputs are present (handling optional arguments if needed)
        if S_PQ_wye is None or S_PQ_del is None:
             raise ValueError("S_PQ_wye and S_PQ_del must be provided")

        if method is None:
            method = self.diff_method
            
        if method == 'gmres_solver':
            # Call the compiled implicitly differentiated function
            return self.fast_pf_imp(S_PQ_wye, S_PQ_del)
        elif method == 'direct_unfold':
             # Call the compiled directly unrolled function
            return self.fast_pf_dscan(S_PQ_wye, S_PQ_del)
        else:
            raise ValueError(f"Unknown method details: {method}. Use 'gmres_solver' or 'direct_unfold'.")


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
