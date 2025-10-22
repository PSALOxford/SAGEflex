"""
Test file to compare JAX and NumPy versions of IEEE 13-bus powerflow calculations.

This test generates random power injections and verifies that both implementations
produce the same results within numerical tolerance.
"""

import numpy as np
import jax.numpy as jnp
import jax
import sys
import os
import time
import logging
from datetime import datetime
from pathlib import Path

"""
Test file to compare JAX and NumPy versions of IEEE 13-bus powerflow calculations.

Each run creates a timestamped log file under
`test_results/` next to this script capturing all console output.
"""

MASK_DIVERGENT_RESULTS = True  # If True, mask out divergent outputs in comparisons
MASK_DIVERGENT_THRESHOLD = 1e5  # Threshold to consider a result as divergent


# Add the powerflow directory to path to import the modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------------------------------------------------------
# Logging setup
# -----------------------------------------------------------------------------
_RESULTS_DIR = Path(__file__).resolve().parent / "test_results"
_RESULTS_DIR.mkdir(exist_ok=True)
_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
_LOG_FILE = _RESULTS_DIR / f"powerflow_test_{_TIMESTAMP}.log"

if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        # format="%(asctime)s %(levelname)s | %(message)s",
        format="%(message)s",
        handlers=[
            logging.FileHandler(_LOG_FILE, mode="w"),
            logging.StreamHandler(sys.stdout)
        ]
    )
else:
    # Ensure file handler is still added if logger already configured
    _fh = logging.FileHandler(_LOG_FILE, mode="w")
    # _fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s | %(message)s"))
    _fh.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger().addHandler(_fh)

logger = logging.getLogger(__name__)

def log_message(msg: str = ""):
    """Log a message at INFO level (replacement for print)."""
    logger.info(msg)

log_message(f"Logging to {_LOG_FILE}")

# Import both implementations
from ieee13_powerflow import Network_3ph as Network_3ph_numpy
from ieee13_powerflow_jax import Network_3ph as Network_3ph_jax


# def generate_random_power_injections(network, seed=42, max_power_kw=500):
#     """
#     Generate random power injections for all non-slack buses.
    
#     Args:
#         network: Either Network_3ph_numpy or Network_3ph_jax instance
#         seed: Random seed for reproducibility
#         max_power_kw: Maximum power injection in kW
    
#     Returns:
#         None (modifies network.bus_df in place)
#     """
#     np.random.seed(seed)
    
#     # Get non-slack bus indices (exclude bus 0 which is slack)
#     non_slack_buses = list(range(1, len(network.bus_df)))
    
#     # Generate random power injections for each bus and phase
#     for bus_idx in non_slack_buses:
#         # Active power injections (kW) - can be positive (generation) or negative (load)
#         pa = np.random.uniform(-max_power_kw, max_power_kw)
#         pb = np.random.uniform(-max_power_kw, max_power_kw) 
#         pc = np.random.uniform(-max_power_kw, max_power_kw)
        
#         # Reactive power injections (kVAR) - typically smaller than active power
#         qa = np.random.uniform(-max_power_kw*0.5, max_power_kw*0.5)
#         qb = np.random.uniform(-max_power_kw*0.5, max_power_kw*0.5)
#         qc = np.random.uniform(-max_power_kw*0.5, max_power_kw*0.5)
        
#         # Set the power injections in the bus dataframe
#         network.bus_df.loc[bus_idx, 'Pa'] = pa
#         network.bus_df.loc[bus_idx, 'Pb'] = pb  
#         network.bus_df.loc[bus_idx, 'Pc'] = pc
#         network.bus_df.loc[bus_idx, 'Qa'] = qa
#         network.bus_df.loc[bus_idx, 'Qb'] = qb
#         network.bus_df.loc[bus_idx, 'Qc'] = qc


def run_numpy_powerflow(power_injections_dict):
    """
    Run the NumPy version of the powerflow calculation.
    
    Args:
        power_injections_dict: Dictionary with bus indices as keys and 
                             (Pa, Pb, Pc, Qa, Qb, Qc) tuples as values
    
    Returns:
        dict: Results dictionary with voltage magnitudes and phases
    """
    # Initialize NumPy network
    network_numpy = Network_3ph_numpy()
    network_numpy.setup_network_ieee13()
    
    # Set power injections
    for bus_idx, (pa, pb, pc, qa, qb, qc) in power_injections_dict.items():
        network_numpy.bus_df.loc[bus_idx, 'Pa'] = pa
        network_numpy.bus_df.loc[bus_idx, 'Pb'] = pb
        network_numpy.bus_df.loc[bus_idx, 'Pc'] = pc
        network_numpy.bus_df.loc[bus_idx, 'Qa'] = qa
        network_numpy.bus_df.loc[bus_idx, 'Qb'] = qb
        network_numpy.bus_df.loc[bus_idx, 'Qc'] = qc
    
    # Run powerflow calculation
    conv_mask = network_numpy.zbus_pf(ret_conv=True)
    
    # Extract results
    results = {
        'v_res': network_numpy.v_res.copy(),
        'v_mag': np.abs(network_numpy.v_res),
        'v_phase': np.angle(network_numpy.v_res),
        'i_PQ_res': network_numpy.i_PQ_res.copy(),
        'v_net_res': network_numpy.v_net_res.copy(),
        'conv_mask': conv_mask.copy()
    }
    
    return results


# Initialize JAX network
# This is done outside the function to avoid re-initialization on every call
network_jax = Network_3ph_jax()
network_jax.setup_network_ieee13()
# JIT compile and run powerflow calculation
zbuf_pf_fn = jax.jit(network_jax.zbus_pf, static_argnames=('ret_conv',))


def run_jax_powerflow(power_injections_dict):
    """
    Run the JAX version of the powerflow calculation.
    
    Args:
        power_injections_dict: Dictionary with bus indices as keys and 
                             (Pa, Pb, Pc, Qa, Qb, Qc) tuples as values
    
    Returns:
        dict: Results dictionary with voltage magnitudes and phases
    """
    # Initialize JAX network
    
    # Set power injections
    for bus_idx, (pa, pb, pc, qa, qb, qc) in power_injections_dict.items():
        network_jax.bus_df.loc[bus_idx, 'Pa'] = pa
        network_jax.bus_df.loc[bus_idx, 'Pb'] = pb
        network_jax.bus_df.loc[bus_idx, 'Pc'] = pc
        network_jax.bus_df.loc[bus_idx, 'Qa'] = qa
        network_jax.bus_df.loc[bus_idx, 'Qb'] = qb
        network_jax.bus_df.loc[bus_idx, 'Qc'] = qc
    
    # Get inputs for JAX powerflow
    S_loads, S_PQ_wye, S_PQ_del = network_jax.get_zbus_pf_inps_from_bus_df()
    
    v, vs, dv, di, i_PQ, conv_mask = zbuf_pf_fn(S_loads, S_PQ_wye, S_PQ_del, ret_conv=True)
    
    # Load results back to bus dataframe
    network_jax.load_zbus_pf_results_to_bus_df(v, vs, dv, di, i_PQ, S_PQ_wye, S_PQ_del)
    
    # Extract results (convert JAX arrays to numpy for comparison)
    results = {
        'v_res': np.array(network_jax.v_res),
        'v_mag': np.array(jnp.abs(network_jax.v_res)),
        'v_phase': np.array(jnp.angle(network_jax.v_res)),
        'i_PQ_all': np.array(i_PQ),
        'i_PQ_res': np.array(network_jax.i_PQ_res),
        'v_net_res': np.array(network_jax.v_net_res),
        'conv_mask': np.array(conv_mask)
    }
    
    return results


def compare_results(numpy_results, jax_results, tolerance=1e-6):
    """
    Compare the results from NumPy and JAX implementations.
    
    Args:
        numpy_results: Results dictionary from NumPy implementation
        jax_results: Results dictionary from JAX implementation  
        tolerance: Numerical tolerance for comparison
    
    Returns:
        bool: True if results match within tolerance, False otherwise
    """
    log_message("\n" + "="*60)
    log_message("COMPARING NUMPY AND JAX POWERFLOW RESULTS")
    log_message("="*60)
    
    all_match = True
    
    log_message(f"JAX convergence mask: {jax_results['conv_mask']}")
    log_message(f"NumPy convergence mask: {numpy_results['conv_mask']}")

    for key in numpy_results.keys():
        if key == 'conv_mask':
            continue
        if key in jax_results:
            numpy_val = numpy_results[key]
            jax_val = jax_results[key]
            
            # Handle complex numbers
            if np.iscomplexobj(numpy_val):
                # Compare real and imaginary parts separately
                if MASK_DIVERGENT_RESULTS:
                    reals_mask = (np.abs(numpy_val.real) < MASK_DIVERGENT_THRESHOLD) | (np.abs(jax_val.real) < MASK_DIVERGENT_THRESHOLD)
                    imags_mask = (np.abs(numpy_val.imag) < MASK_DIVERGENT_THRESHOLD) | (np.abs(jax_val.imag) < MASK_DIVERGENT_THRESHOLD)
                    numpy_reals = numpy_val.real * reals_mask
                    numpy_imags = numpy_val.imag * imags_mask
                    jax_reals = jax_val.real * reals_mask
                    jax_imags = jax_val.imag * imags_mask
                else:
                    numpy_reals = numpy_val.real
                    numpy_imags = numpy_val.imag
                    jax_reals = jax_val.real
                    jax_imags = jax_val.imag
                real_diff = np.abs(numpy_reals - jax_reals)
                imag_diff = np.abs(numpy_imags - jax_imags)
                log_message(f"Matching percentage: {100 * (0.5 * np.mean(real_diff < tolerance) + 0.5 * np.mean(imag_diff < tolerance)):.2f}%")
                max_diff = max(np.max(real_diff), np.max(imag_diff))
            else:
                if MASK_DIVERGENT_RESULTS:
                    mask = (np.abs(numpy_val) < MASK_DIVERGENT_THRESHOLD) | (np.abs(jax_val) < MASK_DIVERGENT_THRESHOLD)
                    numpy_val = numpy_val * mask
                    jax_val = jax_val * mask
                else:
                    pass
                diff = np.abs(numpy_val - jax_val)
                log_message(f"Matching percentage: {100 * np.mean(diff < tolerance):.2f}%")
                max_diff = np.max(diff)
            
            match = max_diff < tolerance
            all_match = all_match and match

            log_message(f"{key:15s}: Max difference = {max_diff:.2e} {'✓' if match else '✗'}")
            
            # Print some sample values for verification
            if len(numpy_val.shape) > 0 and numpy_val.size > 0:
                # Find non-zero indices
                non_zero_idx = np.nonzero(np.abs(numpy_val))[0]
                if len(non_zero_idx) > 0:
                    sample_idx = non_zero_idx[:3]  # Show first 3 non-zero values
                    log_message("  Sample comparisons (first 3 non-zero indices):")
                    log_message(f"    NumPy samples: {numpy_val[sample_idx]} (Shape {numpy_val.shape})")
                    log_message(f"    JAX samples:   {jax_val[sample_idx]} (Shape {jax_val.shape})")
                    log_message()

            if not match:
                log_message(f"Failed comparison for key: {key}")
        else:
            log_message(f"{key:15s}: Missing in JAX results")
            all_match = False
    
    log_message("-"*60)
    if all_match:
        log_message("✓ ALL RESULTS MATCH WITHIN TOLERANCE!")
    else:
        log_message("✗ SOME RESULTS DO NOT MATCH!")
    log_message("-"*60)
    
    return all_match


def test_single_case(power_injections_dict, case_name="", tolerance=1e-6):
    """
    Test a single case with given power injections.
    """
    log_message(f"\nTesting case: {case_name}")
    log_message(f"Power injections: {power_injections_dict}")
    
    # Run both implementations
    log_message("Running NumPy powerflow...")
    start_time = time.time()
    numpy_results = run_numpy_powerflow(power_injections_dict)
    log_message(f"NumPy powerflow completed in {time.time() - start_time:.6f} seconds")


    log_message("Running JAX powerflow...")
    start_time = time.time()
    jax_results = run_jax_powerflow(power_injections_dict)
    log_message(f"JAX powerflow completed in {time.time() - start_time:.6f} seconds")

    # Compare results
    match = compare_results(numpy_results, jax_results, tolerance)
    
    return match


def test_random_cases(num_cases=5, seed=42, tolerance=1e-6):
    """
    Test multiple random cases.
    """
    log_message("\n" + "="*80)
    log_message(f"TESTING {num_cases} RANDOM CASES")
    log_message("="*80)
    
    np.random.seed(seed)
    all_cases_pass = True
    
    for case_num in range(num_cases):
        log_message(f"\n{'='*20} RANDOM CASE {case_num + 1} {'='*20}")
        
        # Generate random power injections
        power_injections = {}
        non_slack_buses = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # Assuming 13 buses (0-12), bus 0 is slack
        
        for bus_idx in non_slack_buses:
            # Random power injections
            pa = np.random.uniform(-300, 300)
            pb = np.random.uniform(-300, 300)
            pc = np.random.uniform(-300, 300)
            qa = np.random.uniform(-150, 150)
            qb = np.random.uniform(-150, 150)
            qc = np.random.uniform(-150, 150)
            
            power_injections[bus_idx] = (pa, pb, pc, qa, qb, qc)
        
        # Test this case
        case_passes = test_single_case(power_injections, f"Random Case {case_num + 1}", tolerance)
        all_cases_pass = all_cases_pass and case_passes
    
    log_message("\n" + "="*80)
    if all_cases_pass:
        log_message("🎉 ALL RANDOM CASES PASSED!")
    else:
        log_message("⚠️  SOME RANDOM CASES FAILED!")
    log_message("="*80)
    
    return all_cases_pass


def main():
    """
    Main test function.
    """
    log_message("IEEE 13-Bus Powerflow: JAX vs NumPy Comparison Test")
    log_message("="*60)
    
    log_message(f"Mask Divergent Results: {MASK_DIVERGENT_RESULTS}")
    log_message(f"Mask Divergent Threshold: {MASK_DIVERGENT_THRESHOLD}")
    log_message()

    # Test 1: Simple case from the original examples
    log_message("\n" + "="*50)
    log_message("TEST 1: SIMPLE CASE (from examples)")
    log_message("="*50)
    
    simple_case = {
        5: (400, 0, 0, 200, 0, 0),   # Bus 5: 400kW + 200kVAR on phase A
        8: (400, 0, 0, 200, 0, 0),   # Bus 8: 400kW + 200kVAR on phase A  
        10: (400, 0, 0, 200, 0, 0)   # Bus 10: 400kW + 200kVAR on phase A
    }
    
    TOLERANCE = 1e-3

    simple_passes = test_single_case(simple_case, "Simple Example Case", tolerance=TOLERANCE)
    
    log_message("\n" + "="*80)
    log_message("🎉 SIMPLE CASE PASSED!" if simple_passes else "⚠️  SIMPLE CASE FAILED!")


    # Test 2: Random cases
    random_passes = test_random_cases(num_cases=3, seed=42, tolerance=TOLERANCE)
    
    # Test 3: Edge cases
    log_message("\n" + "="*50)
    log_message("TEST 3: EDGE CASES")
    log_message("="*50)
    
    # Zero loading
    zero_case = {i: (0, 0, 0, 0, 0, 0) for i in range(1, 13)}
    zero_passes = test_single_case(zero_case, "Zero Loading", tolerance=TOLERANCE)
    
    # High loading on single bus
    high_single_case = {6: (1000, 1000, 1000, 500, 500, 500)}
    high_single_passes = test_single_case(high_single_case, "High Loading Single Bus", tolerance=TOLERANCE)
    
    # Final summary
    log_message("\n" + "="*80)
    log_message("FINAL TEST SUMMARY")
    log_message("="*80)
    
    tests = [
        ("Simple Case", simple_passes),
        ("Random Cases", random_passes), 
        ("Zero Loading", zero_passes),
        ("High Single Loading", high_single_passes)
    ]
    
    all_pass = True
    for test_name, result in tests:
        status = "PASS" if result else "FAIL"
        emoji = "✓" if result else "✗"
        log_message(f"{emoji} {test_name:20s}: {status}")
        all_pass = all_pass and result
    
    log_message("-"*80)
    if all_pass:
        log_message("🎉 ALL TESTS PASSED! JAX and NumPy implementations are equivalent.")
    else:
        log_message("⚠️  SOME TESTS FAILED! Check the implementations for differences.")
        log_message("="*80)
    
    return all_pass


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
