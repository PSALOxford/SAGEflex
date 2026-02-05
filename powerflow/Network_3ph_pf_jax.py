import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import copy
import warnings
from functools import partial  # Essential for performance
warnings.simplefilter(action='ignore', category=FutureWarning)

import jax
import jax.numpy as jnp

# Assuming oplem is available in your environment
from oplem.Network_3ph_pf import Network_3ph

jax.config.update("jax_enable_x64", True)

__version__ = "1.0.0"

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
    
    # Helper for safe division
    def safe_div(num, den):
        return jnp.where(jnp.abs(den) > 1e-6, num / den, 0j)

    # Function to calculate current injections based on voltage
    def calc_current_injections(v_curr):
        # Wye Loads: I = -conj(S / V)
        i_wye = -jnp.conj(safe_div(S_PQ_wye, v_curr))

        # Delta Loads: I = f(V_line_to_line)
        v_reshaped = v_curr.reshape(-1, 3)
        va, vb, vc = v_reshaped[:, 0], v_reshaped[:, 1], v_reshaped[:, 2]
        
        # Line-to-line voltages
        v_ab = va - vb
        v_bc = vb - vc
        v_ca = vc - va
        
        s_del_reshaped = S_PQ_del.reshape(-1, 3)
        s_ab, s_bc, s_ca = s_del_reshaped[:, 0], s_del_reshaped[:, 1], s_del_reshaped[:, 2]
        
        i_L_ab = -jnp.conj(safe_div(s_ab, v_ab))
        i_L_bc = -jnp.conj(safe_div(s_bc, v_bc))
        i_L_ca = -jnp.conj(safe_div(s_ca, v_ca))
        
        i_del_a = i_L_ab - i_L_ca
        i_del_b = i_L_bc - i_L_ab
        i_del_c = i_L_ca - i_L_bc
        
        i_del = jnp.stack([i_del_a, i_del_b, i_del_c], axis=1).flatten()
        
        return i_wye + i_del

    # Initial Step
    i_pq_init = calc_current_injections(vs_initial)
    dv_init = jnp.sum(jnp.abs(vs_initial))
    di_init = jnp.sum(jnp.abs(i_pq_init))

    # 2. Iteration Loop (lax.while_loop for early stopping)
    def cond_fn(carry):
        k, _, _, dv_prev, di_prev = carry
        not_converged = (dv_prev > tol_v) | (di_prev > tol_i)
        return (k < N_iter) & not_converged

    def body_fn(carry):
        k, v_prev, i_pq_prev, _, _ = carry
        v_new = jnp.matmul(Z, i_pq_prev) + v0
        i_pq_new = calc_current_injections(v_new)
        dv_step = jnp.sum(jnp.abs(v_new - v_prev))
        di_step = jnp.sum(jnp.abs(i_pq_new - i_pq_prev))
        return (k + 1, v_new, i_pq_new, dv_step, di_step)

    init_carry = (0, vs_initial, i_pq_init, dv_init, di_init)
    _, v_final, i_pq_final, dv_final, di_final = jax.lax.while_loop(
        cond_fn, body_fn, init_carry
    )
    
    # Slack bus calculations (Post-convergence)
    i_slack = jnp.matmul(Ysn, v_final) + jnp.matmul(Yss, vs_pattern)
    S_slack = vs_pattern * jnp.conj(i_slack) / 1e3 # in kVA
    
    # 4. Line Flow Calculations (Vectorized)
    v_final_nonslack = v_final
    v_total_flat = jnp.concatenate([vs_pattern, v_final_nonslack])
    V_bus_all = v_total_flat.reshape(-1, 3)
    
    # Gather voltages using indices
    V_i = V_bus_all[line_idx_from] 
    V_j = V_bus_all[line_idx_to]
    
    # Vectorized matrix multiplication for lines
    matmul_vec = lambda M, v: jnp.matmul(M, v)
    
    I_series_ij = jax.vmap(matmul_vec)(line_Yseries, V_i - V_j)
    # I_shunt_i = jax.vmap(matmul_vec)(line_Yshunt, V_i * 0.5)
    # I_shunt_j = jax.vmap(matmul_vec)(line_Yshunt, V_j * 0.5)
    
    # i_lines_res = I_series_ij + I_shunt_i
    # i_lines_res_rev = -I_series_ij + I_shunt_j
    i_lines_res = I_series_ij
    
    S_lines_res = V_i * jnp.conj(i_lines_res) / 1e3
    # S_lines_res_rev = V_j * jnp.conj(i_lines_res_rev) / 1e3
    
    return v_total_flat, dv_final, di_final, i_slack, S_slack, i_lines_res, S_lines_res


# ==============================================================================
# 2. CLASS WRAPPER: Manages State and Compiles the Function
# ==============================================================================
class Network_3ph_jax(Network_3ph):
    def __init__(self, network_name='ieee13'):
        # Default construction
        self.Vslack = 4.16e3
        self.Vslack_ph = self.Vslack/np.sqrt(3)
        self.N_iter = 50
        self.tol_v = 1e-3 # this is generally enough because the unit is in V and A
        self.tol_i = 1e-3
        self.min_iter = 1
        self.setup_network_ieee13()
        if network_name == 'ieee13':
            self.setup_network_ieee13()
        elif network_name == 'eulv_reduced':
            self.setup_network_eulv_reduced()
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
            jnp.array([1, aaa**2, aaa], dtype=np.complex128) * self.Vslack_ph
        )
        
        # Placeholder for the compiled function
        self.fast_pf = None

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
        
        # JIT compile the partial function
        self.fast_pf = jax.jit(pf_with_constants)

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
        
        S_loads = np.zeros(len(pa)*3, dtype=np.complex128)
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
    v, dv, di, i_slack, S_slack, i_lines_res, S_lines_res = network.zbus_pf_jax(S_loads, S_PQ_wye, S_PQ_del)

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
