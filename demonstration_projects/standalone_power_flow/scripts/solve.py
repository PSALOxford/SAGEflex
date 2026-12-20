"""Compare the supply response to proportional changes in active and reactive demand."""

from pathlib import Path

import jax
import jax.numpy as jnp
import pandas as pd

from conf.cases import demand_scales, distribution, transmission
from sageflex.networks import DistributionNetwork, TransmissionNetwork


if __name__ == "__main__":
    network = DistributionNetwork.create(network_name=distribution)
    grid = TransmissionNetwork.create(case_name=transmission)

    def distribution_power(scale):
        demand = jnp.full(network.feeder.fixed_demand_indices.shape, scale)
        flow = network.solve_pf(fixed_demand_scale=demand)
        return flow.substation_p_kW, flow.status.converged

    def transmission_power(scale):
        demand = jnp.full(grid.fixed_demand_indices.shape, scale)
        flow = grid.solve_pf(*grid.specified_power(fixed_demand_scale=demand))
        return flow.substation_p_kW, flow.status.converged

    rows = []
    for name, solve in ((distribution, distribution_power), (transmission, transmission_power)):
        sensitivity = jax.jit(jax.value_and_grad(solve, has_aux=True))
        for scale in demand_scales:
            (power, converged), derivative = sensitivity(scale)
            rows.append(dict(
                network=name, scale=scale, converged=bool(converged),
                supply_kW=float(power), d_supply_kW_d_scale=float(derivative),
            ))
    table = pd.DataFrame(rows)
    output = Path("results/tables/supply.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False)
    print(table.to_string(index=False))
