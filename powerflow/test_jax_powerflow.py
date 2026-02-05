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

try:
    import jaxopt  # noqa: F401
    HAS_JAXOPT = True
except ImportError:
    HAS_JAXOPT = False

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
    net_jax = Network_JAX(network_name=NETWORK)

    # net_jax.N_iter = 100
    net_numpy.N_iter = net_jax.N_iter  # Sync iteration count

    if NETWORK == 'ieee13':
        net_numpy.setup_network_ieee13()
    elif NETWORK == 'eulv_reduced':
        net_numpy.setup_network_eulv_reduced()
    elif NETWORK == 'ieee123':
        net_numpy.setup_network_ieee123()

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
    # generate pseudo inputs to trigger compilation
    S = Sw = Sd = jnp.zeros((net_jax.Y.shape[0],), dtype=jnp.complex128)
    t0 = time.perf_counter()
    # S, Sw, Sd = net_jax.get_zbus_pf_inps_from_bus_df()
    _ = net_jax.zbus_pf_jax(S, Sw, Sd)  # First call to trigger compilation
    t_compile = time.perf_counter() - t0
    print("JAX Compiled. Compilation Time: {:.4f} s".format(t_compile))
    t_compile_anderson = None
    if HAS_JAXOPT and net_jax.fast_pf_anderson is not None:
        t0 = time.perf_counter()
        _ = net_jax.anderson_pf_jax(S, Sw, Sd)
        t_compile_anderson = time.perf_counter() - t0
        print("JAX Anderson Compiled. Compilation Time: {:.4f} s".format(t_compile_anderson))
    else:
        print("JAX Anderson skipped: jaxopt not available.")
    
    # --- 4. Main Loop ---
    rng = np.random.default_rng(RANDOM_SEED)
    
    results = {
        'passed': 0,
        'failed': 0,
        'passed_anderson': 0,
        'failed_anderson': 0,
        'diverged_skipped': 0,
        'time_numpy': [],
        'time_jax': [],
        'time_jax_anderson': [],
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
        # dv/di are final convergence metrics (scalars)
        v_res_jax, dv_final, di_final, i_slack, S_slack, i_lines_res, S_lines_res = net_jax.zbus_pf_jax(S_loads, S_wye, S_del)
        S_lines_res.block_until_ready() # Important for timing
        t_jax = (time.perf_counter() - t0) * 1000
        # judge whether converged
        conv_mask_jax = jnp.abs(dv_final) < TOLERANCE and jnp.abs(di_final) < TOLERANCE
        
        v_res_jax = v_res_jax[3:] # Last iteration

        # C2. JAX Anderson Run (optional)
        anderson_available = HAS_JAXOPT and net_jax.fast_pf_anderson is not None
        if anderson_available:
            t0 = time.perf_counter()
            v_res_jax_aa, dv_final_aa, di_final_aa, i_slack_aa, S_slack_aa, i_lines_res_aa, S_lines_res_aa = \
                net_jax.anderson_pf_jax(S_loads, S_wye, S_del)
            S_lines_res_aa.block_until_ready()
            t_jax_anderson = (time.perf_counter() - t0) * 1000
            conv_mask_jax_aa = jnp.abs(dv_final_aa) < TOLERANCE and jnp.abs(di_final_aa) < TOLERANCE
            v_res_jax_aa = v_res_jax_aa[3:]
        else:
            t_jax_anderson = None
            conv_mask_jax_aa = False
        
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

        diff_i_slack = np.abs(i_slack_np - np.array(i_slack))
        diff_S_slack = np.abs(S_slack_np - np.array(S_slack))
        diff_i_lines = np.abs(i_lines_res_np - np.array(i_lines_res))
        diff_S_lines = np.abs(S_lines_res_np - np.array(S_lines_res))
        max_err = max(max_err,
                      np.max(diff_i_slack),
                      np.max(diff_S_slack),
                      np.max(diff_i_lines),
                      np.max(diff_S_lines),)
        
        if max_err < TOLERANCE and conv_mask_jax:
            results['passed'] += 1
            results['time_numpy'].append(t_numpy)
            results['time_jax'].append(t_jax)
        else:
            results['failed'] += 1
            print(f"\n[Fail Case {i}] JAX-ZBus Max Diff: {max_err:.6f}, converged={bool(conv_mask_jax)}")

        anderson_case_ok = False
        if anderson_available and conv_mask_jax_aa:
            diff_aa = np.abs(v_res_np - v_res_jax_aa)
            max_err_aa = np.max(diff_aa)
            diff_i_slack_aa = np.abs(i_slack_np - np.array(i_slack_aa))
            diff_S_slack_aa = np.abs(S_slack_np - np.array(S_slack_aa))
            diff_i_lines_aa = np.abs(i_lines_res_np - np.array(i_lines_res_aa))
            diff_S_lines_aa = np.abs(S_lines_res_np - np.array(S_lines_res_aa))
            max_err_aa = max(max_err_aa,
                             np.max(diff_i_slack_aa),
                             np.max(diff_S_slack_aa),
                             np.max(diff_i_lines_aa),
                             np.max(diff_S_lines_aa),)
            if max_err_aa < TOLERANCE:
                results['passed_anderson'] += 1
                results['time_jax_anderson'].append(t_jax_anderson)
                anderson_case_ok = True
            else:
                results['failed_anderson'] += 1
                print(f"\n[Fail Case {i}] JAX-Anderson Max Diff: {max_err_aa:.6f}, converged=True")
        elif anderson_available:
            results['failed_anderson'] += 1
            print(f"\n[Fail Case {i}] JAX-Anderson did not converge")

        if max_err < TOLERANCE and (not anderson_available or anderson_case_ok):
            sys.stdout.write('.')
        elif anderson_available and anderson_case_ok:
            sys.stdout.write('F')
        elif anderson_available:
            sys.stdout.write('A')
        else:
            sys.stdout.write('F')
            
        sys.stdout.flush()
        
    # --- 5. Report ---
    print("\n\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    print(f"Passed:  {results['passed']}")
    print(f"Failed:  {results['failed']}")
    if HAS_JAXOPT:
        print(f"Passed Anderson:  {results['passed_anderson']}")
        print(f"Failed Anderson:  {results['failed_anderson']}")
    print(f"Skipped: {results['diverged_skipped']}")
    
    if len(results['time_jax']) > 0:
        avg_np = np.mean(results['time_numpy'])
        avg_jax = np.mean(results['time_jax'])
        print("-" * 30)
        print(f"Avg Time NumPy: {avg_np:.3f} ms")
        print(f"Avg Time JAX:   {avg_jax:.3f} ms")
        print(f"Speedup:        {avg_np / avg_jax:.2f}x")
        if len(results['time_jax_anderson']) > 0:
            avg_jax_aa = np.mean(results['time_jax_anderson'])
            print(f"Avg Time JAX Anderson: {avg_jax_aa:.3f} ms")
            print(f"Speedup Anderson:      {avg_np / avg_jax_aa:.2f}x")
    print("="*60)
    
    if results['failed'] == 0 and (not HAS_JAXOPT or results['failed_anderson'] == 0):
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
            'Implementation': (
                ['NumPy'] * len(results['time_numpy']) +
                ['JAX-ZBus'] * len(results['time_jax']) +
                ['JAX-Anderson'] * len(results['time_jax_anderson'])
            ),
            'Time (ms)': results['time_numpy'] + results['time_jax'] + results['time_jax_anderson']
        })
        
        # 2. Set plotting style
        sns.set_theme(style="whitegrid", context="talk")
        plt.figure(figsize=(9, 6))
        
        # 3. Draw Boxplot
        ax = sns.boxplot(x='Implementation', y='Time (ms)', data=df_plot, 
                         palette=["#82acef", "#93eda8", "#f2bc6f"],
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
        avg_jax_aa = np.mean(results['time_jax_anderson']) if len(results['time_jax_anderson']) > 0 else None
        
        # Annotate mean values
        plt.text(0, avg_np, f'{avg_np:.3f} ms', 
                 ha='center', va='bottom', color='#4c72b0', fontweight='bold')
        
        plt.text(1, avg_jax, f'{avg_jax:.3f} ms', 
                 ha='center', va='bottom', color='#55a868', fontweight='bold')
        if avg_jax_aa is not None:
            plt.text(2, avg_jax_aa, f'{avg_jax_aa:.3f} ms',
                     ha='center', va='bottom', color='#9a6a1f', fontweight='bold')
        
        # Speedup text (Removed Emoji to fix font warning)
        plt.text(0.95, 0.95, f'Speedup: {speedup:.1f}x', 
                 transform=plt.gca().transAxes, 
                 ha='right', va='top', 
                 fontsize=16,
                 bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='gray', alpha=0.9))
        if avg_jax_aa is not None:
            plt.text(0.95, 0.86, f'Speedup (Anderson): {avg_np / avg_jax_aa:.1f}x',
                     transform=plt.gca().transAxes,
                     ha='right', va='top',
                     fontsize=14,
                     bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='gray', alpha=0.9))
        
        # mark the compilation time on the plot
        plt.text(0.5, 0.5, f'JAX Compilation Time: {t_compile:.4f}s', 
                 transform=plt.gca().transAxes, 
                 ha='center', va='top', 
                 fontsize=15,
                 bbox=dict(boxstyle='round,pad=0.5', fc='white', ec='gray', alpha=0.9))
        if t_compile_anderson is not None:
            plt.text(0.5, 0.42, f'JAX Anderson Compilation Time: {t_compile_anderson:.4f}s',
                     transform=plt.gca().transAxes,
                     ha='center', va='top',
                     fontsize=13,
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
