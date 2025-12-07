import numpy as np
import jax
import jax.numpy as jnp
import pandas as pd
import time
import sys
import os
import matplotlib.pyplot as plt  
import seaborn as sns            

# Import modules
try:
    from Network_3ph_pf import Network_3ph as Network_NumPy
    from Network_3ph_pf_jax import Network_3ph_jax as Network_JAX
except ImportError:
    print("Error: Please ensure 'ieee13_powerflow.py' and 'ieee13_powerflow_jax.py' are in the same directory.")
    sys.exit(1)

# ==========================================
# Configuration
# ==========================================
NUM_TESTS = 100          
TOLERANCE = 1e-3         
RANDOM_SEED = 42
NETWORK = 'eulv_reduced'  # ieee13, eulv_reduced, ieee123

HIGH_PRECISION = True  # Use float64 in JAX if True
if HIGH_PRECISION:
    pass
else:
    raise ValueError("Currently only HIGH_PRECISION=True is supported. Otherwise the results are not accurate")

# Load Scaling Factors (percentage of base load)
SCALE_MIN = -1.5  # -150% of base load
SCALE_MAX = 1.5  # 150% of base load

def get_base_load_data(network):
    """
    Extracts the base load configuration from the initialized network.
    Returns:
        P_base: DataFrame of Active Power (Pa, Pb, Pc)
        Q_base: DataFrame of Reactive Power (Qa, Qb, Qc)
        load_mask: Boolean DataFrame indicating where loads effectively exist
    """
    # We focus on non-slack buses (usually index 1 onwards for IEEE13 setup in this code)
    # But slicing carefully using the bus_df structure
    
    # Columns of interest
    p_cols = ['Pa', 'Pb', 'Pc']
    q_cols = ['Qa', 'Qb', 'Qc']
    
    # Extract values as floats to ensure math ops work
    P_base = network.bus_df[p_cols].astype(float).copy()
    Q_base = network.bus_df[q_cols].astype(float).copy()
    
    # Create a mask: True where ANY base load exists (either P or Q is non-zero)
    # We treat P and Q locations as coupled for simplicity in valid spot detection
    # (i.e., if a phase has load, we can modify both P and Q there)
    load_mask = (np.abs(P_base) > 1e-6) | (np.abs(Q_base) > 1e-6)
    
    return P_base, Q_base, load_mask

def apply_random_loads(network, P_base, Q_base, load_mask, rng):
    """
    Applies random scaling to the base loads.
    
    Args:
        network: The network object to modify
        P_base, Q_base: Original load DataFrames
        load_mask: Boolean mask of valid load locations
        rng: NumPy random generator
    """
    # 1. Generate Random Scales (0.5 to 1.5)
    # Generate one scale factor per valid load entry
    scale_factors = rng.uniform(SCALE_MIN, SCALE_MAX, size=P_base.shape)
    
    # 2. Apply scaling ONLY where mask is True
    # If mask is False, we keep it as 0 (which P_base has)
    
    P_new = P_base * scale_factors
    Q_new = Q_base * scale_factors # Apply same scale or different? Let's use same array shape for randomness
    
    # To make P and Q independent, we should probably generate separate scales
    scale_factors_Q = rng.uniform(SCALE_MIN, SCALE_MAX, size=Q_base.shape)
    Q_new = Q_base * scale_factors_Q
    
    # Enforce zeros where there was no load originally (redundant if P_base was 0, but safe)
    # Using DataFrame 'where' or numpy multiplying
    P_new = P_new.where(load_mask, 0.0)
    Q_new = Q_new.where(load_mask, 0.0)
    
    # 3. Update Network Bus DF
    network.bus_df[['Pa', 'Pb', 'Pc']] = P_new
    network.bus_df[['Qa', 'Qb', 'Qc']] = Q_new

def main():
    print("="*60)
    print(f"{NETWORK}: JAX vs NumPy (Safe Load Perturbation)")
    print(f"Tests: {NUM_TESTS} | Range: {SCALE_MIN*100}% - {SCALE_MAX*100}% of Base Load")
    print("="*60)
    
    # --- 1. Initialize ---
    net_numpy = Network_NumPy()
    net_jax = Network_JAX()
    net_numpy.N_iter = net_jax.N_iter # Ensure same max iterations

    if NETWORK == 'ieee13':
        net_numpy.setup_network_ieee13()
        net_jax.setup_network_ieee13()
    elif NETWORK == 'eulv_reduced':
        net_numpy.setup_network_eulv_reduced()
        net_jax.setup_network_eulv_reduced()
    elif NETWORK == 'ieee123':
        net_numpy.setup_network_ieee123()
        net_jax.setup_network_ieee123()

    net_jax.prepare_line_constants()

    # print network size
    print(f"Network initialized. Buses: {net_numpy.N_buses}, Lines: {net_numpy.N_lines}")
    
    # --- 2. Capture Base Topology ---
    # We use NumPy net as the 'Source of Truth' for base loads
    P_base, Q_base, load_mask = get_base_load_data(net_numpy)
    
    total_load_spots = load_mask.sum().sum()
    print(f"Base Load Analysis: Found {total_load_spots} active phase-loads.")
    # print("Active Load Mask (Head):\n", load_mask.head())
    
    # --- 3. JIT Warmup ---
    print("Compiling JAX (Warmup)...")
    S, Sw, Sd = net_jax.get_zbus_pf_inps_from_bus_df()
    t0 = time.perf_counter()
    jax_pf_fn = jax.jit(net_jax.zbus_pf, static_argnames=('ret_conv',))
    _ = jax_pf_fn(S, Sw, Sd, ret_conv=True) # Run once
    t_compile = time.perf_counter() - t0
    print("JAX Compiled. Compilation Time: {:.4f} s".format(t_compile))
    
    # --- 4. Main Loop ---
    rng = np.random.default_rng(RANDOM_SEED)
    
    results = {
        'passed': 0,
        'failed': 0,
        'diverged_skipped': 0,
        'time_numpy': [],
        'time_jax': [],
        'v_min': [],
        'v_max': []
    }
    
    print(f"\nRunning {NUM_TESTS} cases...\n")
    
    for i in range(NUM_TESTS):
        # A. Apply Loads
        # Calculate random loads based on base topology
        apply_random_loads(net_numpy, P_base, Q_base, load_mask, rng)
        
        # Sync JAX network to exact same inputs
        # (We just copy the columns to ensure they are identical bits)
        cols_to_sync = ['Pa', 'Pb', 'Pc', 'Qa', 'Qb', 'Qc']
        net_jax.bus_df[cols_to_sync] = net_numpy.bus_df[cols_to_sync].copy()
        
        # B. NumPy Run
        t0 = time.perf_counter()
        net_numpy.zbus_pf() 
        net_numpy.update_line_pf_results()
        t_numpy = (time.perf_counter() - t0) * 1000
        # judge whether converged
        conv_mask_np = np.abs(net_numpy.dv_iter[-1]) < TOLERANCE and np.abs(net_numpy.di_iter[-1]) < TOLERANCE
        
        # C. JAX Run
        S_loads, S_wye, S_del = net_jax.get_zbus_pf_inps_from_bus_df()
        
        t0 = time.perf_counter()
        # v_full contains history. Last element is result.
        v_res_jax, dv_full, di_full, i_slack, S_slack, i_lines_res, S_lines_res, i_lines_res_rev, S_lines_res_rev = jax_pf_fn(S_loads, S_wye, S_del, ret_conv=True)
        S_lines_res_rev.block_until_ready() # Important for timing
        t_jax = (time.perf_counter() - t0) * 1000
        # judge whether converged
        conv_mask_jax = jnp.abs(dv_full[-1]) < TOLERANCE and jnp.abs(di_full[-1]) < TOLERANCE
        
        v_res_jax = v_res_jax[3:] # Last iteration
        
        # D. Validate
        
        # 1. Convergence Check (Skip if NumPy failed to solve)
        if not conv_mask_np:
            results['diverged_skipped'] += 1
            sys.stdout.write('S') # S for Skipped, print to stay in line
            continue
            
        # 2. Compare Values
        # JAX v_res_jax shape: (N_phases,) e.g. 39
        # NumPy v_res shape: (N_phases,)
        
        v_res_np = net_numpy.v_res
        diff = np.abs(v_res_np - v_res_jax)
        max_err = np.max(diff)

        i_slack_np = net_numpy.i_slack_res
        S_slack_np = net_numpy.S_net_res[:3]  # First 3 entries for slack bus
        i_lines_res_np = net_numpy.res_lines_df[['Ia', 'Ib', 'Ic']].to_numpy()
        S_lines_res_np = net_numpy.res_lines_df[['Sa', 'Sb', 'Sc']].to_numpy()
        i_lines_res_rev_np = net_numpy.res_lines_df[['Ia_rev', 'Ib_rev', 'Ic_rev']].to_numpy()
        S_lines_res_rev_np = net_numpy.res_lines_df[['Sa_rev', 'Sb_rev', 'Sc_rev']].to_numpy()

        diff_i_slack = np.abs(i_slack_np - np.array(i_slack))
        diff_S_slack = np.abs(S_slack_np - np.array(S_slack))
        diff_i_lines = np.abs(i_lines_res_np - np.array(i_lines_res))
        diff_S_lines = np.abs(S_lines_res_np - np.array(S_lines_res))
        diff_i_lines_rev = np.abs(i_lines_res_rev_np - np.array(i_lines_res_rev))
        diff_S_lines_rev = np.abs(S_lines_res_rev_np - np.array(S_lines_res_rev))
        max_err = max(max_err,
                      np.max(diff_i_slack),
                      np.max(diff_S_slack),
                      np.max(diff_i_lines),
                      np.max(diff_S_lines),
                      np.max(diff_i_lines_rev),
                      np.max(diff_S_lines_rev))
        
        if max_err < TOLERANCE:
            results['passed'] += 1
            results['time_numpy'].append(t_numpy)
            results['time_jax'].append(t_jax)
            sys.stdout.write('.')
        else:
            results['failed'] += 1
            sys.stdout.write('F')
            print(f"\n[Fail Case {i}] Max Diff: {max_err:.6f}")
            
        sys.stdout.flush()
        
    # --- 5. Report ---
    print("\n\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"Passed:  {results['passed']}")
    print(f"Failed:  {results['failed']}")
    print(f"Skipped: {results['diverged_skipped']}")
    
    if len(results['time_jax']) > 0:
        avg_np = np.mean(results['time_numpy'])
        avg_jax = np.mean(results['time_jax'])
        print("-" * 30)
        print(f"Avg Time NumPy: {avg_np:.3f} ms")
        print(f"Avg Time JAX:   {avg_jax:.3f} ms")
        print(f"Speedup:        {avg_np / avg_jax:.2f}x")
    print("="*60)
    
    if results['failed'] == 0:
        print("✅ PASSED")
    else:
        print("❌ FAILED")

    # ==========================================
    # 6. Visualization (Seaborn Boxplot)
    # ==========================================
    if len(results['time_jax']) > 0:
        print("\nGenerating performance plot using Seaborn...")
        
        # 1. Prepare data
        df_plot = pd.DataFrame({
            'Implementation': ['NumPy'] * len(results['time_numpy']) + ['JAX'] * len(results['time_jax']),
            'Time (ms)': results['time_numpy'] + results['time_jax']
        })
        
        # 2. Set plotting style
        sns.set_theme(style="whitegrid", context="talk")
        plt.figure(figsize=(9, 6))
        
        # 3. Draw Boxplot
        ax = sns.boxplot(x='Implementation', y='Time (ms)', data=df_plot, 
                         palette=["#82acef", "#93eda8"],
                         width=0.5, linewidth=2, 
                         showfliers=True) 
        
        # 4. Draw Stripplot (Replaces Swarmplot to fix crowding warning)
        # jitter=True adds random horizontal noise to separate points
        # sns.stripplot(x='Implementation', y='Time (ms)', data=df_plot, 
        #               color=".25", alpha=0.5, size=4, jitter=True, ax=ax)
        
        # make the y-axis logarithmic
        # ax.set_yscale('log')
        
        # 5. Add titles and annotations
        plt.title(f'{NETWORK} Power Flow Time (N={len(results["time_jax"])}){" highJAXprecision" if HIGH_PRECISION else ""}', pad=20)
        
        avg_np = np.mean(results['time_numpy'])
        avg_jax = np.mean(results['time_jax'])
        speedup = avg_np / avg_jax
        
        # Annotate mean values
        plt.text(0, avg_np, f'{avg_np:.3f} ms', 
                 ha='center', va='bottom', color='#4c72b0', fontweight='bold')
        
        plt.text(1, avg_jax, f'{avg_jax:.3f} ms', 
                 ha='center', va='bottom', color='#55a868', fontweight='bold')
        
        # Speedup text (Removed Emoji to fix font warning)
        plt.text(0.95, 0.95, f'Speedup: {speedup:.1f}x', 
                 transform=plt.gca().transAxes, 
                 ha='right', va='top', 
                 fontsize=16,
                 bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='gray', alpha=0.9))
        
        # mark the compilation time on the plot
        plt.text(0.5, 0.5, f'JAX Compilation Time: {t_compile:.4f}s', 
                 transform=plt.gca().transAxes, 
                 ha='center', va='top', 
                 fontsize=15,
                 bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='gray', alpha=0.9))

        # 6. Save figure
        folder = os.path.join(os.path.dirname(__file__), 'figures')
        os.makedirs(folder, exist_ok=True)
        output_file = os.path.join(folder, f'{NETWORK}_performance_seaborn{"_highJAXprecision" if HIGH_PRECISION else ""}.png')
        plt.tight_layout()
        plt.savefig(output_file, dpi=300)
        print(f"📊 Seaborn plot saved to '{output_file}'")

if __name__ == "__main__":
    main()