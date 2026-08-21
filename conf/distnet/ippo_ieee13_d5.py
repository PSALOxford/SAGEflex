"""IPPO config for 5-agent discrete IEEE13 DistNet batteries."""

from sageflex.algorithms.ippo import IPPO_DEFINITION
from sageflex.envs import DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters


_BATTERIES = [
    dict(capacity=8.0, max_power=3.5, end_soc_target=4.0, net_index=0),
    dict(capacity=9.0, max_power=4.0, end_soc_target=4.5, net_index=5),
    dict(capacity=7.5, max_power=3.2, end_soc_target=3.75, net_index=14),
    dict(capacity=8.5, max_power=3.7, end_soc_target=4.25, net_index=23),
    dict(capacity=10.0, max_power=4.4, end_soc_target=5.0, net_index=31),
]


config = dict(
    # Required subpath below repository data/. Examples: "distnet" or
    # "case-studies/ieee13". Absolute paths and ".." are rejected.
    data_path="distnet",
    algorithm=IPPO_DEFINITION,
    environment=DistNetEnv,
    network_name="ieee13",
    action_type="discrete",
    discrete_action_bins=5,
    seed=42,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    hours=24,
    dt=0.25,  # hours per step = 15 minutes
    profile_assignments={
        # Agent/device/network groups each choose "shared", "unique", or
        # "sample_with_replacement" according to available source IDs.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared"},
            "network": {"distribution_demand": "shared"},
        },
        "assignment_seed": 42,
    },
    learning_rate=3e-4,
    num_parallel_envs=500,
    steps_per_environment_per_update=96,
    training_updates=500,
    ppo_epochs=80,
    num_minibatches=1,
    validation_interval_chunks=5,
    validation_fraction=2 / 8,
    test_fraction=2 / 8,
    constraint_penalties={
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 0.0,
        "temp_end": 0.0,
        "gen_ramp": 0.0,
        "voltage": 50.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    entropy_coefficient=0.002,
    value_loss_coefficient=0.25,
    max_gradient_norm=0.5,
    initial_log_std=0.0,
    activation="tanh",
    hidden_dim=16,
    anneal_learning_rate=False,
    environment_options={
        "environment_parameters": EnvironmentParameters(
            feeder_base_load_scale=0.2,
            # Power-flow representation:
            # - "explicit_zbus": retain dense Z; measured faster on IEEE13.
            # - "implicit_zbus": retain sparse Y and solve at each iteration.
            distribution_power_flow="explicit_zbus",
            # Linear solver:
            # - "native_gmres" and "native_bicgstab" work on CPU and GPU.
            # - "spineax_cudss" requires implicit_zbus, CUDA 13, and the
            #   cuda13-spineax extra; benchmark it at the intended batch size.
            distribution_linear_solver="native_bicgstab",
            # Gradient path: "implicit" differentiates the converged root and
            # is required by implicit_zbus. "unrolled" differentiates the
            # fixed trace of up to 20 explicit_zbus iterations.
            distribution_derivative="implicit",
        ),
    },
    agent_configs=[
        dict(
            agent_name=f"bat_{battery_index}",
            devices=[
                dict(type="battery", device_name="battery_main", **battery),
                dict(
                    type="demand",
                    device_name="demand_main",
                    peak_power_kW=4.0,
                    net_index=battery["net_index"],
                ),
                dict(
                    type="solar",
                    device_name="solar_main",
                    peak_power_kW=3.0,
                    net_index=battery["net_index"],
                ),
            ],
        )
        for battery_index, battery in enumerate(_BATTERIES)
    ],
)

# Quick editing guide -------------------------------------------------------
# data_path is always below repository data/; e.g. "distnet/ieee13-study".
# action_type: "continuous" or "discrete"; this example uses five bins.
# assignment: "shared", "unique", or "sample_with_replacement" independently
# for agents, agent-owned devices, and network-owned distribution demand.
# EnvironmentParameters above exposes every distribution numerical choice.
# See docs/reproducibility/power-flow-solvers.md before selecting cuDSS.
# Replace _BATTERIES to change agent count, placement, and device ratings.
# The "ippo" algorithm automatically selects the soft-constraint protocol.
