"""Import a pandapower network once, then solve and differentiate in JAX."""

import argparse

import jax
import jax.numpy as jnp
import pandapower.networks as cases

from sageflex.networks import TransmissionNetwork


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", default="native_gmres")
    args = parser.parse_args()
    source = cases.case39()
    network = TransmissionNetwork.from_pandapower(
        source, case_name="case39", transmission_linear_solver=args.solver,
    )
    initial_state = network.initial_solver_state()

    def solve(load_scale, solver_state):
        scale = jnp.full(network.fixed_demand_indices.shape, load_scale)
        p_inj_pu, q_inj_pu = network.specified_power(scale)
        return network.solve_pf(p_inj_pu, q_inj_pu, solver_state=solver_state)

    solved = jax.block_until_ready(solve(jnp.float64(1), initial_state))
    print("Case:", network.case_name, "buses:", len(network.bus_ids))
    print("Converged:", bool(solved.status.converged))
    print("Maximum mismatch (pu):", float(solved.status.residual))
    print("Slack generation (kW):", float(solved.substation_p_kW))

    def slack_generation(load_scale):
        return solve(load_scale, solved.solver_state).substation_p_kW

    sensitivity = jax.block_until_ready(jax.grad(slack_generation)(jnp.float64(1)))
    print("Slack sensitivity to a dimensionless load multiplier (kW):", float(sensitivity))


if __name__ == "__main__":
    main()
