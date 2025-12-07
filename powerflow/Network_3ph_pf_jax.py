import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import block_diag
import os#, sys, time
import copy
import importlib.resources
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

import jax
import jax.numpy as jnp

from oplem.Network_3ph_pf import Network_3ph

jax.config.update("jax_enable_x64", True)

__version__ = "1.0.0"

def strCpx2cpx(X):
    i=0
    for x in X:
        X[i] = complex(x)
        i+=1
    return X

class Network_3ph_jax(Network_3ph):
    def __init__(self):
        #Default constructor, which sets up the IEEE 13 bus network
        self.Vslack = 4.16e3 #slack bus line-to-line voltage
        self.Vslack_ph = self.Vslack/np.sqrt(3) #slack bus phase voltage
        self.N_iter = 20 #Z bus power flow iterations
        self.setup_network_ieee13() #by default set up the IEEE 13 bus network
        self.update_YandZ() #setup the Z and Y bus matricies
        #set bus voltage and line current limits
        self.set_pf_limits(0.8*self.Vslack_ph,
                           1.2*self.Vslack_ph,1000e3/self.Vslack_ph) 
        

        """
        Solves the nonlinear power flow problem using the Z-bus method 
        from M. Bazrafshan, N. Gatsis [4]_
        """
        
        S_loads = np.zeros([self.Y.shape[0]],dtype=np.complex128) 
        #S of PQ loads (wye)
        S_PQ_wye = np.zeros([self.Y.shape[0]],dtype=np.complex128) 
        #S of PQ loads (delta)
        S_PQ_del = np.zeros([self.Y.shape[0]],dtype=np.complex128) 

        S_loads[0::3]=(self.bus_df['Pa']+ self.bus_df['Qa']*1j)[1:].values*1e3
        S_loads[1::3]=(self.bus_df['Pb']+ self.bus_df['Qb']*1j)[1:].values*1e3
        S_loads[2::3]=(self.bus_df['Pc']+ self.bus_df['Qc']*1j)[1:].values*1e3

        S_loads = np.nan_to_num(S_loads)

        for bus_i in range(1,len(self.bus_df)):
#            #not including slack bus (bus 0)
            aph_index = (bus_i-1)*3
            bph_index = (bus_i-1)*3+1
            cph_index = (bus_i-1)*3+2
#            S_loads[aph_index] = (self.bus_df.iloc[bus_i]['Pa'] 
#                                   + self.bus_df.iloc[bus_i]['Qa']*1j)*1e3
#            S_loads[bph_index] = (self.bus_df.iloc[bus_i]['Pb'] 
#                                   + self.bus_df.iloc[bus_i]['Qb']*1j)*1e3
#            S_loads[cph_index] = (self.bus_df.iloc[bus_i]['Pc'] 
#                                   + self.bus_df.iloc[bus_i]['Qc']*1j)*1e3
            if self.bus_df.iloc[bus_i]['connect'] == 'Y': 
                #bus_df.iloc[bus_i]['load_type'] == 'PQ' and 
                S_PQ_wye[aph_index] = S_loads[aph_index]
                S_PQ_wye[bph_index] = S_loads[bph_index]
                S_PQ_wye[cph_index] = S_loads[cph_index]
            elif self.bus_df.iloc[bus_i]['connect'] == 'D': 
                #bus_df.iloc[bus_i]['load_type'] == 'PQ' and 
                S_PQ_del[aph_index] = S_loads[aph_index] #[Sab]
                S_PQ_del[bph_index] = S_loads[bph_index] #[Sbc]
                S_PQ_del[cph_index] = S_loads[cph_index] #[Scb] 
        
        #elapsed = time.time() - t
        #print('Add loads time: ' + str(elapsed))
        #t = time.time() 
        
        #Z bus method (PQ buses only)
        aaa = np.exp(1j*np.pi*2/3)
        # NB: order matters. Positive sequence order is not [1 aaa aaa**2]
        self.vs = np.array([1,aaa**2,aaa],dtype=np.complex128)*self.Vslack_ph 
        #slack node voltage. 
        v = np.zeros([self.N_iter,self.Y.shape[0]],dtype=np.complex128)

        for phase_i in range(self.Y.shape[0]):    
            v[0,phase_i] = self.vs[phase_i%3]
        dv = np.zeros([self.N_iter])
        dv[0] = np.sum(np.abs(v[0,:]))
        #Get initial current injections
        i_PQ = np.zeros([self.N_iter,self.Y.shape[0]],dtype=np.complex128)
        #del_mat = np.array([[1,-1,0],[0,1,-1],[-1,0,1]],dtype=np.complex128)
        #del_blkmat = block_diag(*([del_mat]*(len(self.bus_df)-1)))

        #del_blkmat = del_mat
        #for i in range(2,len(self.bus_df)):   
        #    del_blkmat = block_diag(del_blkmat,del_mat)
        #Initital current injections
        for phase_i in range(self.Y.shape[0]):    
            if np.abs(S_PQ_wye[phase_i]) > 0:
                i_PQ[0,phase_i] = -np.conj(S_PQ_wye[phase_i]/v[0,phase_i])
            if np.abs(S_PQ_del[phase_i]) > 0:
                phase_i_mod = phase_i%3
                if phase_i_mod == 0:
                    i_PQ[0,phase_i] = \
                    -np.conj(S_PQ_del[phase_i]/(v[0,phase_i]-v[0,phase_i+1]))\
                    -np.conj(S_PQ_del[phase_i+2]/(v[0,phase_i]-v[0,phase_i+2])) 
                elif phase_i_mod == 1:
                    i_PQ[0,phase_i] = \
                -np.conj(S_PQ_del[phase_i-1]/(v[0,phase_i]-v[0,phase_i-1]))\
                    -np.conj(S_PQ_del[phase_i]/(v[0,phase_i]-v[0,phase_i+1])) 
                else:
                    i_PQ[0,phase_i] = \
                    -np.conj(S_PQ_del[phase_i]/(v[0,phase_i]-v[0,phase_i-2]))\
                    -np.conj(S_PQ_del[phase_i-1]/(v[0,phase_i]-v[0,phase_i-1]))         
        di = np.zeros([self.N_iter]) 
        di[0] = np.sum(np.abs(i_PQ[0,:]))        
        #Iteratively:
        v0 = np.matmul(-self.Z,np.matmul(self.Yns,self.vs))
        for k in range(1,self.N_iter):
            #update the bus voltages
            v[k,:] = np.matmul(self.Z,i_PQ[k-1,:]) + v0
            dv[k] = np.sum(np.abs(v[k,:]-v[k-1,:])) 
            if k == self.N_iter - 1 and dv[k] > 1e-3:
                warnings.warn(f'Warning: Voltage change at the last iteration is {dv[k]}', RuntimeWarning)
                #change in |V| sum during the iteration
            #update current injections
            for phase_i in range(self.Y.shape[0]):    
                if np.abs(v[k,phase_i]) > 0:
                    i_PQ[k,phase_i] = i_PQ[k,phase_i] \
                        -np.conj(S_PQ_wye[phase_i]/v[k,phase_i])
                phase_i_mod = phase_i%3
                if phase_i_mod == 0: #i_a
                    if np.abs(v[k,phase_i+1]) > 0:
                        i_PQ[k,phase_i] = i_PQ[k,phase_i] - \
                            np.conj(S_PQ_del[phase_i]/
                                    (v[k,phase_i]-v[k,phase_i+1]))#a,b
                    if np.abs(v[k,phase_i+2]) > 0:
                        i_PQ[k,phase_i] = i_PQ[k,phase_i] - \
                           np.conj(S_PQ_del[phase_i+2]/
                                    (v[k,phase_i]-v[k,phase_i+2]))#a,c
                elif phase_i_mod == 1: #i_b
                    if np.abs(v[k,phase_i-1]) > 0:
                        i_PQ[k,phase_i] = i_PQ[k,phase_i] \
                            - np.conj(S_PQ_del[phase_i-1]/
                                  (v[k,phase_i]-v[k,phase_i-1]))#b,a
                    if np.abs(v[k,phase_i+1]) > 0:
                        i_PQ[k,phase_i] = i_PQ[k,phase_i] \
                            - np.conj(S_PQ_del[phase_i]/
                                (v[k,phase_i]-v[k,phase_i+1]))#b,c 
                else: #i_c
                    if np.abs(v[k,phase_i-2]) > 0:
                        i_PQ[k,phase_i] = i_PQ[k,phase_i] \
                            - np.conj(S_PQ_del[phase_i]/
                                  (v[k,phase_i]-v[k,phase_i-2]))#c,a
                    if np.abs(v[k,phase_i-1]) > 0:
                        i_PQ[k,phase_i] = i_PQ[k,phase_i] \
                            - np.conj(S_PQ_del[phase_i-1]/
                                  (v[k,phase_i]-v[k,phase_i-1]))#c,b 
            di[k] = np.sum(np.abs(i_PQ[k,:]-i_PQ[k-1,:])) #change in |I| sum during the iteration

        #elapsed = time.time() - t
        #print('Solution time: ' + str(elapsed))
        #t = time.time() 

        #Results
        self.i_PQ_iter = i_PQ
        self.v_iter = v
        self.dv_iter = dv
        self.di_iter = di
        self.i_PQ_res = i_PQ[k,:] #current injections
        self.i_slack_res = np.matmul(self.Ysn,v[k,:]) \
                               + np.matmul(self.Yss,self.vs)
        self.v_res = v[k,:]
        self.v_net_res = np.concatenate((self.vs,self.v_res))
        self.i_net_res = np.concatenate((self.i_slack_res,self.i_PQ_res))
        self.S_net_res = self.v_net_res*np.conj(self.i_net_res)/1e3
        self.S_PQloads_wye_res = S_PQ_wye/1e3
        self.S_PQloads_del_res = S_PQ_del/1e3
        #Create the bus results data frame
        res_bus_columns = ['name','number','load_type','connect',
                           'Sa','Sb','Sc','Va','Vb','Vc','Ia','Ib','Ic']
        self.res_bus_df = pd.DataFrame(index = range(self.N_buses),
                                       columns = res_bus_columns)
        self.res_bus_df= pd.DataFrame({'name':self.bus_df['name'],
                                       'number':self.bus_df['number'],
                                       'load_type':self.bus_df['load_type'],
                                       'connect':self.bus_df['connect'],
                                       'Sa':self.S_net_res[0::3],
                                       'Sb':self.S_net_res[1::3],
                                       'Sc':self.S_net_res[2::3],
                                       'Va':self.v_net_res[0::3],
                                       'Vb':self.v_net_res[1::3],
                                       'Vc':self.v_net_res[2::3],
                                       'Ia':self.i_net_res[0::3],
                                       'Ib':self.i_net_res[1::3],
                                       'Ic':self.i_net_res[2::3]})     

        #elapsed = time.time() - t
        #print('Results time: ' + str(elapsed))

    def prepare_line_constants(self):
        """
        [INIT] Prepares topology arrays. Run this ONCE after setting up the network.
        This allows zbus_pf to compute line flows internally.
        """
        # 1. Create Mapping: Bus Name -> Integer Index (0 to N_bus-1)
        # Note: Bus 0 is Slack, Bus 1..N are PQ
        bus_map = dict(zip(self.bus_df['name'], self.bus_df['number']))
        
        from_buses = []
        to_buses = []
        
        # 2. Extract Data in Line Order
        for i in range(len(self.line_df)):
            busA = self.line_df.iloc[i]['busA']
            busB = self.line_df.iloc[i]['busB']
            
            from_buses.append(bus_map[busA])
            to_buses.append(bus_map[busB])
            
            
        # 3. Store as JAX Arrays (Constants for the computation graph)
        # Indices for looking up voltages
        self.line_idx_from = jnp.array(from_buses, dtype=jnp.int32)
        self.line_idx_to = jnp.array(to_buses, dtype=jnp.int32)
        
        # Impedance Matrices: Shape (N_lines, 3, 3), convert to JAX arrays
        self.line_Yseries = jnp.array(self.list_Yseries) # Or complex64
        self.line_Yshunt = jnp.array(self.list_Yshunt)



    def get_zbus_pf_inps_from_bus_df(self):
        """
        Prepares input arrays for Z-Bus PF.
        MOVED load splitting logic here to avoid DataFrame access inside JIT.
        """
        # 1. First calc flat S_loads (Complex power)
        # Note: Indexing starts from 0 in output array, but corresponds to bus index i
        # buses are offset by 3 phases.
        
        N_total_phases = self.Y.shape[0]
        S_loads = np.zeros(N_total_phases, dtype=np.complex128)
        
        # We start from bus 1 (index 1) because bus 0 is slack
        # phases index mapping: bus_i -> (bus_i-1)*3 to (bus_i-1)*3+2
        
        # Vectorized extraction from DataFrame
        # Pa, Pb, Pc, Qa, Qb, Qc columns excluding slack bus (row 0)
        pa = self.bus_df['Pa'].iloc[1:].values.astype(float) * 1e3
        pb = self.bus_df['Pb'].iloc[1:].values.astype(float) * 1e3
        pc = self.bus_df['Pc'].iloc[1:].values.astype(float) * 1e3
        qa = self.bus_df['Qa'].iloc[1:].values.astype(float) * 1e3
        qb = self.bus_df['Qb'].iloc[1:].values.astype(float) * 1e3
        qc = self.bus_df['Qc'].iloc[1:].values.astype(float) * 1e3
        
        # Interleave into S_loads
        # S_loads structure: [Sa1, Sb1, Sc1, Sa2, Sb2, Sc2, ...]
        S_loads[0::3] = pa + 1j * qa
        S_loads[1::3] = pb + 1j * qb
        S_loads[2::3] = pc + 1j * qc
        
        S_loads = np.nan_to_num(S_loads)
        
        # 2. Split into Wye and Delta arrays based on 'connect' column
        # Initialize output arrays
        S_PQ_wye = np.zeros_like(S_loads)
        S_PQ_del = np.zeros_like(S_loads)
        
        connect = self.bus_df['connect'].iloc[1:].values # Skip slack
        
        # Mask for Y and D connections
        is_wye = (connect == 'Y')
        is_delta = (connect == 'D')
        
        # Since S_loads is flat (phases interleaved), we need to broadcast masks
        # Mask shape (N_bus,). S_loads shape (N_bus*3,)
        # Repeat each mask element 3 times: [T, T, T, F, F, F, ...]
        is_wye_flat = np.repeat(is_wye, 3)
        is_delta_flat = np.repeat(is_delta, 3)
        
        # Assign values
        np.putmask(S_PQ_wye, is_wye_flat, S_loads)
        np.putmask(S_PQ_del, is_delta_flat, S_loads)
        
        # Convert to JAX arrays
        return jnp.array(S_loads), jnp.array(S_PQ_wye), jnp.array(S_PQ_del)
    
    def zbus_pf(self, S_loads, S_PQ_wye, S_PQ_del):
        """
        Optimized Z-bus power flow (Corrected for Data Alignment).
        Identical math to original loop, just vectorized.
        """
        # Constants
        n_phases_total = self.Y.shape[0]
        n_buses_ns = n_phases_total // 3 # Number of non-slack buses
        
        # --- 1. Initialization (Iter 0) ---
        aaa = jnp.exp(1j * jnp.pi * 2 / 3)
        # Sequence: [1, aaa**2, aaa] -> [A, B, C]
        vs_pattern = jnp.array([1, aaa**2, aaa]) * self.Vslack_ph
        # Initial Voltage (Flat Start) - matches v[0] in original
        vs_initial = jnp.tile(vs_pattern, n_buses_ns)
        
        # Pre-calculate No-load voltage vector (V0)
        # v0 = -Z * Yns * Vs_slack
        v0 = jnp.matmul(-self.Z, jnp.matmul(self.Yns, vs_pattern))
        
        # Helper: Safe division
        # Here we use safe_div to achieve the same: if den ~ 0, return 0.
        def safe_div(num, den):
            return jnp.where(jnp.abs(den) > 1e-6, num / den, 0j)

        # Vectorized Current Calculation
        def calc_current_injections(v_curr):
            # 1. Wye Loads: I = -conj(S / V)
            i_wye = -jnp.conj(safe_div(S_PQ_wye, v_curr))

            # 2. Delta Loads
            # Reshape inputs to (N_bus, 3)
            v_reshaped = v_curr.reshape(-1, 3)
            va, vb, vc = v_reshaped[:, 0], v_reshaped[:, 1], v_reshaped[:, 2]
            
            # Line-to-line voltages
            v_ab = va - vb
            v_bc = vb - vc
            v_ca = vc - va
            
            # Reshape Powers (assuming S_PQ_del is flattened [Sab, Sbc, Sca...])
            s_del_reshaped = S_PQ_del.reshape(-1, 3)
            s_ab, s_bc, s_ca = s_del_reshaped[:, 0], s_del_reshaped[:, 1], s_del_reshaped[:, 2]
            
            # Branch Currents
            i_L_ab = -jnp.conj(safe_div(s_ab, v_ab))
            i_L_bc = -jnp.conj(safe_div(s_bc, v_bc))
            i_L_ca = -jnp.conj(safe_div(s_ca, v_ca))
            
            # Node Injections (KCL)
            # Checked against original logic: Matches exactly.
            i_del_a = i_L_ab - i_L_ca
            i_del_b = i_L_bc - i_L_ab
            i_del_c = i_L_ca - i_L_bc
            
            # Flatten back
            i_del = jnp.stack([i_del_a, i_del_b, i_del_c], axis=1).flatten()
            
            return i_wye + i_del

        # Calculate Initial Current (i_PQ[0])
        i_pq_init = calc_current_injections(vs_initial)
        
        # Calculate Initial Metrics (dv[0], di[0])
        # In original: dv[0] = sum(abs(v[0])), di[0] = sum(abs(i[0]))
        dv_init = jnp.sum(jnp.abs(vs_initial))
        di_init = jnp.sum(jnp.abs(i_pq_init))

        # --- 2. Iteration Loop (k=1 to N_iter-1) ---
        
        def step_fn(carry, _):
            v_prev, i_pq_prev = carry
            
            # v[k] update
            v_new = jnp.matmul(self.Z, i_pq_prev) + v0
            
            # i[k] update (using v[k])
            i_pq_new = calc_current_injections(v_new)
            
            # Metrics
            dv_step = jnp.sum(jnp.abs(v_new - v_prev))
            di_step = jnp.sum(jnp.abs(i_pq_new - i_pq_prev))
            
            new_carry = (v_new, i_pq_new)
            output = (v_new, i_pq_new, dv_step, di_step)
            return new_carry, output

        # Only run N_iter - 1 steps to match Python range(1, N)
        scan_length = self.N_iter - 1
        
        init_carry = (vs_initial, i_pq_init)
        
        # Run Scan
        _, (v_calc, i_calc, dv_calc, di_calc) = jax.lax.scan(
            step_fn, init_carry, None, length=scan_length
        )
        
        # --- 3. Reconstruct History (Align with Original Shapes) ---
        # Stack Initial State (Index 0) with Calculated States (Indices 1..N-1)
        
        # Reshape initial scalars/vectors to match stack dimensions
        v_full = jnp.vstack([vs_initial[None, :], v_calc])
        i_pq_full = jnp.vstack([i_pq_init[None, :], i_calc])
        
        dv_full = jnp.concatenate([jnp.array([dv_init]), dv_calc])
        di_full = jnp.concatenate([jnp.array([di_init]), di_calc])
        
        # Calculate the slack bus flow
        i_slack = jnp.matmul(self.Ysn, v_full[-1, :]) + jnp.matmul(self.Yss, vs_pattern)
        S_slack = vs_pattern * jnp.conj(i_slack) / 1e3  # in kVA
        
        # ========================================================
        # NEW PART: Post-Convergence Line Flow Calculation
        # ========================================================
        
        # 1. Get the FINAL voltage vector (Last iteration)
        v_final_nonslack = v_calc[-1] # Shape (N_pq_phases, )
        
        # 2. Reconstruct Total System Voltage (Slack + Non-Slack)
        # vs_pattern is Bus 0. v_final_nonslack is Bus 1..N
        # We need a flat vector of ALL phases: [Va0, Vb0, Vc0, Va1, Vb1, Vc1, ...]
        v_total_flat = jnp.concatenate([vs_pattern, v_final_nonslack])
        
        # 3. Reshape to (N_bus, 3) for easy line indexing
        V_bus_all = v_total_flat.reshape(-1, 3)
        
        # 4. Gather Voltages for all lines
        # self.line_idx_from/to were prepared by `prepare_line_constants`
        V_i = V_bus_all[self.line_idx_from] # Shape (N_lines, 3)
        V_j = V_bus_all[self.line_idx_to]   # Shape (N_lines, 3)
        
        # 5. Vectorized Line Calculation (vmap logic inline)
        # I_ij = Ysh @ Vi + Yser @ (Vi - Vj)
        
        # Helper: (3,3) @ (3,) -> (3,)
        matmul_vec = lambda M, v: jnp.matmul(M, v)
        
        I_series_ij = jax.vmap(matmul_vec)(self.line_Yseries, V_i - V_j)
        I_shunt_i = jax.vmap(matmul_vec)(self.line_Yshunt, V_i*0.5) # *0.5 is for the shunt at each end, which is split equally
        I_shunt_j = jax.vmap(matmul_vec)(self.line_Yshunt, V_j*0.5)
        
        i_lines_res = I_series_ij + I_shunt_i # Shape (N_lines, 3) for [Ia, Ib, Ic]
        i_lines_res_rev = -I_series_ij + I_shunt_j
        
        # 6. Power Calculation
        # S = V * conj(I) / 1000
        S_lines_res = V_i * jnp.conj(i_lines_res) / 1e3
        S_lines_res_rev = V_j * jnp.conj(i_lines_res_rev) / 1e3
        
        # --- Return Everything ---
        return v_total_flat, dv_full, di_full, i_slack, S_slack, i_lines_res, S_lines_res, i_lines_res_rev, S_lines_res_rev

    # def load_zbus_pf_results_to_bus_df(self, v, vs, dv, di, i_PQ, S_PQ_wye, S_PQ_del):

    #     #Results
    #     self.i_PQ_iter = i_PQ
    #     self.v_iter = v
    #     self.dv_iter = dv
    #     self.di_iter = di
    #     k = self.N_iter - 1 #last iteration
    #     self.i_PQ_res = i_PQ[k,:] #current injections
    #     self.i_slack_res = jnp.matmul(self.Ysn,v[k,:]) \
    #                            + jnp.matmul(self.Yss, vs)
    #     self.v_res = v[k,:]
    #     self.v_net_res = jnp.concatenate((vs,self.v_res))
    #     self.i_net_res = jnp.concatenate((self.i_slack_res,self.i_PQ_res))
    #     self.S_net_res = self.v_net_res*jnp.conj(self.i_net_res)/1e3
    #     self.S_PQloads_wye_res = S_PQ_wye/1e3
    #     self.S_PQloads_del_res = S_PQ_del/1e3
    #     #Create the bus results data frame
    #     res_bus_columns = ['name','number','load_type','connect',
    #                        'Sa','Sb','Sc','Va','Vb','Vc','Ia','Ib','Ic']
    #     self.res_bus_df = pd.DataFrame(index = range(self.N_buses),
    #                                    columns = res_bus_columns)
    #     self.res_bus_df= pd.DataFrame({'name':self.bus_df['name'],
    #                                    'number':self.bus_df['number'],
    #                                    'load_type':self.bus_df['load_type'],
    #                                    'connect':self.bus_df['connect'],
    #                                    'Sa':self.S_net_res[0::3],
    #                                    'Sb':self.S_net_res[1::3],
    #                                    'Sc':self.S_net_res[2::3],
    #                                    'Va':self.v_net_res[0::3],
    #                                    'Vb':self.v_net_res[1::3],
    #                                    'Vc':self.v_net_res[2::3],
    #                                    'Ia':self.i_net_res[0::3],
    #                                    'Ib':self.i_net_res[1::3],
    #                                    'Ic':self.i_net_res[2::3]})     


if __name__ == "__main__":
    '''
    The following content is for 1) init env, 2) send action to env, and 3) update env, which are core to a RL task.
    '''
    # initialise the network (environment)
    network = Network_3ph_jax()
    network.setup_network_ieee13()
    network.prepare_line_constants()

    # set power injections at buses (send actions to env). The bus_df indices need to be >= 1, because bus 0 is the slack bus
    network.bus_df.loc[[5, 8, 10], 'Pa'] = 400 # 0--400
    network.bus_df.loc[[5, 8, 10], 'Qa'] = 200 # 0--200

    # update environment (env step)
    S_loads, S_PQ_wye, S_PQ_del = network.get_zbus_pf_inps_from_bus_df()
    zbuf_pf_fn = jax.jit(network.zbus_pf)  # JIT compile the zbus_pf function
    v, dv, di, i_slack, S_slack, i_lines_res, S_lines_res, i_lines_res_rev, S_lines_res_rev = zbuf_pf_fn(S_loads, S_PQ_wye, S_PQ_del)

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