"""Solve distribution, transmission, and coupled cases without an RL environment."""

import jax
import jax.numpy as jnp

from sageflex.networks import (
    DistributionNetwork,
    TransmissionNetwork,
    TransmissionDistributionNetwork,
)


def main():
    # Use the case's complete fixed loads. No agents or profiles are required.
    distribution = DistributionNetwork.create(
        network_name="ieee13",
        distribution_linear_solver="native_gmres",
    )
    feeder_pf = distribution.solve_pf()
    print("IEEE13:", feeder_pf.status)
    print("Feeder import (kW):", float(feeder_pf.substation_p_kW))

    # Replace both load vectors, keeping wye and delta connections distinct.
    wye_kVA = distribution.feeder.base_sw / 1000.0
    delta_kVA = distribution.feeder.base_sd / 1000.0

    def feeder_import(scale):
        return distribution.solve_pf(
            wye_load_kVA=wye_kVA * scale,
            delta_load_kVA=delta_kVA * scale,
        ).substation_p_kW

    scales = jnp.asarray([0.7, 0.8, 1.0], dtype=jnp.float64)
    print("Batched feeder imports (kW):", jax.vmap(feeder_import)(scales))
    sensitivity = jax.grad(feeder_import)(scales[0])
    print("d(import)/d(load scale) (kW):", sensitivity)
    assert bool(jnp.isfinite(sensitivity))

    # No connection_bus: preserve the original slack, PV, and PQ buses.
    transmission = TransmissionNetwork.create(case_name="case14")
    transmission_pf = transmission.solve_pf()
    print("Case14:", transmission_pf.status)
    print("Bus voltage magnitudes (pu):", transmission_pf.measurements.bus_voltage_pu)

    # Edit generation-positive net injections in case bus row order, in pu.
    p, q = transmission.specified_power()
    p = p.at[2].add(-0.01)  # Add 1 MW of consumption on a 100 MVA base.
    changed_pf = transmission.solve_pf(
        p,
        q,
        solver_state=transmission_pf.solver_state,
    )
    print("Changed case14:", changed_pf.status)

    # Two physical feeders, embedded one-way at transmission PV buses 9/10.
    small_feeder = DistributionNetwork.create(feeder_base_load_scale=0.2)
    coupled = TransmissionDistributionNetwork.create(
        distributions=(small_feeder, small_feeder),
        transmission=TransmissionNetwork.create(
            connection_bus=(9, 10),
            distribution_power_scale=(2.0, 3.0),
        ),
    )
    coupled_pf = coupled.solve_pf()
    print("Coupled case:", coupled_pf.status)
    print(
        "Feeder imports before coupling scales (kW):",
        coupled_pf.measurements.feeder_p_kW,
    )

    assert bool(feeder_pf.status.converged)
    assert bool(transmission_pf.status.converged)
    assert bool(changed_pf.status.converged)
    assert bool(coupled_pf.status.converged)


if __name__ == "__main__":
    main()
