"""Solve IEEE8500 and draw its bus-level topology with heterogeneous resources."""

import argparse
from pathlib import Path

import jax
import numpy as np

from sageflex.networks import DistributionNetwork
from sageflex.viz_tools import plot_network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solver', default='native_lu', choices=['native_lu', 'sparsax_klu', 'spineax_cudss'])
    parser.add_argument('--meters', type=int, default=3000)
    parser.add_argument('--network', default='ieee8500')
    parser.add_argument('--output', type=Path, default=Path('ieee8500.png'))
    arguments = parser.parse_args()
    network = DistributionNetwork.create(
        network_name=arguments.network,
        num_meters=arguments.meters, seed=42,
        feeder_base_load_scale=.2, distribution_power_flow='implicit_zbus',
        distribution_linear_solver=arguments.solver,
    )
    power_flow = network.solve_pf()
    jax.block_until_ready(power_flow)
    print('Converged:', bool(power_flow.status.converged))
    print('Iterations:', int(power_flow.status.iterations))
    print('Substation kW/kVAr:', float(power_flow.substation_p_kW), float(power_flow.substation_q_kVAr))
    meter_types = np.resize(['battery', 'heat_pump', 'gen'], arguments.meters)
    axis = plot_network(network, meter_types=meter_types)
    axis.figure.savefig(arguments.output, dpi=220, bbox_inches='tight')
    print('Topology:', arguments.output)


if __name__ == '__main__':
    main()
