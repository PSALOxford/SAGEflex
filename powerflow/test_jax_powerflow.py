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

# Add the powerflow directory to path to import the modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import both implementations
from ieee13_powerflow import Network_3ph as Network_3ph_numpy
from ieee13_powerflow_jax import Network_3ph as Network_3ph_jax


def generate_random_power_injections(network, seed=42, max_power_kw=500):
    """
    Generate random power injections for all non-slack buses.
    
    Args:
        network: Either Network_3ph_numpy or Network_3ph_jax instance
        seed: Random seed for reproducibility
        max_power_kw: Maximum power injection in kW
    
    Returns:
        None (modifies network.bus_df in place)
    """
    np.random.seed(seed)
    
    # Get non-slack bus indices (exclude bus 0 which is slack)
    non_slack_buses = list(range(1, len(network.bus_df)))
    
    # Generate random power injections for each bus and phase
    for bus_idx in non_slack_buses:
        # Active power injections (kW) - can be positive (generation) or negative (load)
        pa = np.random.uniform(-max_power_kw, max_power_kw)
        pb = np.random.uniform(-max_power_kw, max_power_kw) 
        pc = np.random.uniform(-max_power_kw, max_power_kw)
        
        # Reactive power injections (kVAR) - typically smaller than active power
        qa = np.random.uniform(-max_power_kw*0.5, max_power_kw*0.5)
        qb = np.random.uniform(-max_power_kw*0.5, max_power_kw*0.5)
        qc = np.random.uniform(-max_power_kw*0.5, max_power_kw*0.5)
        
        # Set the power injections in the bus dataframe
        network.bus_df.loc[bus_idx, 'Pa'] = pa
        network.bus_df.loc[bus_idx, 'Pb'] = pb  
        network.bus_df.loc[bus_idx, 'Pc'] = pc
        network.bus_df.loc[bus_idx, 'Qa'] = qa
        network.bus_df.loc[bus_idx, 'Qb'] = qb
        network.bus_df.loc[bus_idx, 'Qc'] = qc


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
    network_numpy.zbus_pf()
    
    # Extract results
    results = {
        'v_res': network_numpy.v_res.copy(),
        'v_mag': np.abs(network_numpy.v_res),
        'v_phase': np.angle(network_numpy.v_res),
        'i_PQ_res': network_numpy.i_PQ_res.copy(),
        'v_net_res': network_numpy.v_net_res.copy()
    }
    
    return results


# Initialize JAX network
# This is done outside the function to avoid re-initialization on every call
# This allows JIT compilation to be effective
network_jax = Network_3ph_jax()
network_jax.setup_network_ieee13()
# JIT compile and run powerflow calculation
zbuf_pf_fn = jax.jit(network_jax.zbus_pf)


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
    
    v, vs, dv, di, i_PQ = zbuf_pf_fn(S_loads, S_PQ_wye, S_PQ_del)
    
    # Load results back to bus dataframe
    network_jax.load_zbus_pf_results_to_bus_df(v, vs, dv, di, i_PQ, S_PQ_wye, S_PQ_del)
    
    # Extract results (convert JAX arrays to numpy for comparison)
    results = {
        'v_res': np.array(network_jax.v_res),
        'v_mag': np.array(jnp.abs(network_jax.v_res)),
        'v_phase': np.array(jnp.angle(network_jax.v_res)),
        'i_PQ_res': np.array(network_jax.i_PQ_res),
        'v_net_res': np.array(network_jax.v_net_res)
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
    print("\n" + "="*60)
    print("COMPARING NUMPY AND JAX POWERFLOW RESULTS")
    print("="*60)
    
    all_match = True
    
    for key in numpy_results.keys():
        if key in jax_results:
            numpy_val = numpy_results[key]
            jax_val = jax_results[key]
            
            # Handle complex numbers
            if np.iscomplexobj(numpy_val):
                # Compare real and imaginary parts separately
                real_diff = np.max(np.abs(numpy_val.real - jax_val.real))
                imag_diff = np.max(np.abs(numpy_val.imag - jax_val.imag))
                max_diff = max(real_diff, imag_diff)
            else:
                max_diff = np.max(np.abs(numpy_val - jax_val))
            
            match = max_diff < tolerance
            all_match = all_match and match
            
            print(f"{key:15s}: Max difference = {max_diff:.2e} {'✓' if match else '✗'}")
            
            # Print some sample values for verification
            if len(numpy_val.shape) > 0 and numpy_val.size > 0:
                # Find non-zero indices
                non_zero_idx = np.nonzero(np.abs(numpy_val))[0]
                if len(non_zero_idx) > 0:
                    sample_idx = non_zero_idx[:3]  # Show first 3 non-zero values
                    print(f"    NumPy samples: {numpy_val[sample_idx]}")
                    print(f"    JAX samples:   {jax_val[sample_idx]}")
                    print()
        else:
            print(f"{key:15s}: Missing in JAX results")
            all_match = False
    
    print("-"*60)
    if all_match:
        print("✓ ALL RESULTS MATCH WITHIN TOLERANCE!")
    else:
        print("✗ SOME RESULTS DO NOT MATCH!")
    print("-"*60)
    
    return all_match


def test_single_case(power_injections_dict, case_name="", tolerance=1e-6):
    """
    Test a single case with given power injections.
    """
    print(f"\nTesting case: {case_name}")
    print(f"Power injections: {power_injections_dict}")
    
    # Run both implementations
    print("Running NumPy powerflow...")
    start_time = time.time()
    numpy_results = run_numpy_powerflow(power_injections_dict)
    print(f"NumPy powerflow completed in {time.time() - start_time:.6f} seconds")


    print("Running JAX powerflow...")
    start_time = time.time()
    jax_results = run_jax_powerflow(power_injections_dict)
    print(f"JAX powerflow completed in {time.time() - start_time:.6f} seconds")

    # Compare results
    match = compare_results(numpy_results, jax_results, tolerance)
    
    return match


def test_random_cases(num_cases=5, seed=42, tolerance=1e-6):
    """
    Test multiple random cases.
    """
    print("\n" + "="*80)
    print(f"TESTING {num_cases} RANDOM CASES")
    print("="*80)
    
    np.random.seed(seed)
    all_cases_pass = True
    
    for case_num in range(num_cases):
        print(f"\n{'='*20} RANDOM CASE {case_num + 1} {'='*20}")
        
        # Generate random power injections
        power_injections = {}
        non_slack_buses = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # Assuming 13 buses (0-12), bus 0 is slack
        
        for bus_idx in non_slack_buses:
            # Random power injections
            pa = np.random.uniform(-300, 300)  # kW
            pb = np.random.uniform(-300, 300)
            pc = np.random.uniform(-300, 300)
            qa = np.random.uniform(-150, 150)  # kVAR
            qb = np.random.uniform(-150, 150)
            qc = np.random.uniform(-150, 150)
            
            power_injections[bus_idx] = (pa, pb, pc, qa, qb, qc)
        
        # Test this case
        case_passes = test_single_case(power_injections, f"Random Case {case_num + 1}", tolerance)
        all_cases_pass = all_cases_pass and case_passes
    
    print("\n" + "="*80)
    if all_cases_pass:
        print("🎉 ALL RANDOM CASES PASSED!")
    else:
        print("⚠️  SOME RANDOM CASES FAILED!")
    print("="*80)
    
    return all_cases_pass


def main():
    """
    Main test function.
    """
    print("IEEE 13-Bus Powerflow: JAX vs NumPy Comparison Test")
    print("="*60)
    
    # Test 1: Simple case from the original examples
    print("\n" + "="*50)
    print("TEST 1: SIMPLE CASE (from examples)")
    print("="*50)
    
    simple_case = {
        5: (400, 0, 0, 200, 0, 0),   # Bus 5: 400kW + 200kVAR on phase A
        8: (400, 0, 0, 200, 0, 0),   # Bus 8: 400kW + 200kVAR on phase A  
        10: (400, 0, 0, 200, 0, 0)   # Bus 10: 400kW + 200kVAR on phase A
    }
    
    TOLERANCE = 1e-3  # Set a reasonable tolerance for floating point comparisons

    simple_passes = test_single_case(simple_case, "Simple Example Case", tolerance=TOLERANCE)
    
    print("\n" + "="*80)
    print("🎉 SIMPLE CASE PASSED!" if simple_passes else "⚠️  SIMPLE CASE FAILED!")


    # Test 2: Random cases
    random_passes = test_random_cases(num_cases=3, seed=42, tolerance=TOLERANCE)
    
    # Test 3: Edge cases
    print("\n" + "="*50)
    print("TEST 3: EDGE CASES")
    print("="*50)
    
    # Zero loading
    zero_case = {i: (0, 0, 0, 0, 0, 0) for i in range(1, 13)}
    zero_passes = test_single_case(zero_case, "Zero Loading", tolerance=TOLERANCE)
    
    # High loading on single bus
    high_single_case = {6: (1000, 1000, 1000, 500, 500, 500)}
    high_single_passes = test_single_case(high_single_case, "High Loading Single Bus", tolerance=TOLERANCE)
    
    # Final summary
    print("\n" + "="*80)
    print("FINAL TEST SUMMARY")
    print("="*80)
    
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
        print(f"{emoji} {test_name:20s}: {status}")
        all_pass = all_pass and result
    
    print("-"*80)
    if all_pass:
        print("🎉 ALL TESTS PASSED! JAX and NumPy implementations are equivalent.")
    else:
        print("⚠️  SOME TESTS FAILED! Check the implementations for differences.")
    print("="*80)
    
    return all_pass


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
