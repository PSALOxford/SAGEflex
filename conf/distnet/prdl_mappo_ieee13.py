"""Primal-dual MAPPO config for three heterogeneous IEEE13 agents."""

from sageflex.algorithms.mappo import PRDL_MAPPO
from sageflex.envs import DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters


enable_voltage_penalty = False

config = dict(
    hidden_dims=(16, 16),
    data_path="distnet",
    algorithm=PRDL_MAPPO,
    critic_input_mode="global_state_plus_local",
    feasibility_tolerance=1e-3,
    environment=DistNetEnv,
    network_name="ieee13",
    action_type="continuous",
    discrete_action_bins=5,
    seed=42,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    hours=24,
    dt=0.25,
    profile_assignments={
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {"distribution_demand": "shared"},
        },
        "assignment_seed": 42,
    },
    learning_rate=5e-4,
    num_parallel_envs=500,
    dual_updates=20,
    policy_updates_per_dual_update=30,
    ppo_epochs=80,
    num_minibatches=1,
    validation_interval_chunks=5,
    validation_fraction=2 / 8,
    test_fraction=2 / 8,
    dual_learning_rates={
        "soc_step": 150.0,
        "soc_end": 150.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 150.0,
        "voltage": 150.0 if enable_voltage_penalty else 0.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    entropy_coefficient=0.003,
    value_loss_coefficient=0.25,
    max_gradient_norm=0.5,
    initial_log_std=0.0,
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
            agent_name="agent_home_0",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=9.0,
                    max_power=4.0,
                    end_soc_target=4.5,
                    net_index=0,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=5.6,
                    p_rated_ref=5.6,
                    c_th=2.0,
                    r_th=5.0,
                    cop=2.25,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                ),
                dict(
                    type="gen",
                    device_name="gen_main",
                    p_max=4.5,
                    p_min=0.9,
                    ramp_up=0.5,
                    ramp_down=0.5,
                    net_index=0,
                ),
                dict(
                    type="demand",
                    device_name="demand_main",
                    peak_power_kW=4.0,
                    net_index=0,
                ),
                dict(
                    type="solar",
                    device_name="solar_main",
                    peak_power_kW=3.0,
                    net_index=0,
                ),
            ],
        ),
        dict(
            agent_name="agent_home_1",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=10.5,
                    max_power=5.0,
                    end_soc_target=5.25,
                    net_index=18,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_living",
                    p_rated=5.2,
                    p_rated_ref=5.6,
                    c_th=2.1,
                    r_th=5.0,
                    cop=2.25,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                    net_index=18,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_annex",
                    p_rated=4.8,
                    p_rated_ref=5.6,
                    c_th=1.9,
                    r_th=4.8,
                    cop=2.2,
                    theta_r=19.5,
                    end_temp_target=19.5,
                    deadband=1.0,
                ),
                dict(
                    type="demand",
                    device_name="demand_main",
                    peak_power_kW=4.0,
                    net_index=18,
                ),
                dict(
                    type="solar",
                    device_name="solar_main",
                    peak_power_kW=3.0,
                    net_index=18,
                ),
            ],
        ),
        dict(
            agent_name="agent_home_2",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=11.0,
                    max_power=5.5,
                    end_soc_target=5.5,
                    net_index=23,
                ),
                dict(
                    type="gen",
                    device_name="gen_roof",
                    p_max=4.8,
                    p_min=0.96,
                    ramp_up=0.5,
                    ramp_down=0.5,
                    net_index=23,
                ),
                dict(
                    type="gen",
                    device_name="gen_garden",
                    p_max=5.3,
                    p_min=1.06,
                    ramp_up=0.5,
                    ramp_down=0.5,
                ),
                dict(
                    type="demand",
                    device_name="demand_main",
                    peak_power_kW=4.0,
                    net_index=23,
                ),
                dict(
                    type="solar",
                    device_name="solar_main",
                    peak_power_kW=3.0,
                    net_index=23,
                ),
            ],
        ),
    ],
)
