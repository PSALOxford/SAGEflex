"""Solve and differentiate IEEE13 and case14 with the CPU KLU backend."""

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.networks import DistributionNetwork, TransmissionNetwork


def main():
    distribution = DistributionNetwork.create(
        network_name="ieee13",
        distribution_power_flow="implicit_zbus",
        distribution_linear_solver="sparsax_klu",
    )
    wye = distribution.feeder.base_sw / 1000
    delta = distribution.feeder.base_sd / 1000

    def solve_distribution(scale):
        return distribution.solve_pf(
            wye_load_kVA=wye * scale, delta_load_kVA=delta * scale,
        )

    solved = solve_distribution(jnp.float64(1))
    print("IEEE13:", solved.status)
    gradient = jax.grad(
        lambda scale: solve_distribution(scale).substation_p_kW
    )(jnp.float64(1))
    print("IEEE13 import sensitivity [kW per load multiplier]:", gradient)
    assert bool(solved.status.converged) and np.isfinite(gradient)

    transmission = TransmissionNetwork.create(
        case_name="case14", transmission_linear_solver="sparsax_klu",
    )
    p, q = transmission.specified_power()
    batch = jax.vmap(
        lambda scale: transmission.solve_pf(p * scale, q * scale)
    )(jnp.asarray([1.0, 1.02, 1.04], dtype=jnp.float64))
    print("case14 batch:", batch.status)
    assert np.all(batch.status.converged)


if __name__ == "__main__":
    main()
