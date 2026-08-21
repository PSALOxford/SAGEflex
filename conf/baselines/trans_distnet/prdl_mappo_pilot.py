"""Case14 + IEEE13 prdl-mappo practical-pilot science baseline.

This uses the default coupled-network task, not the manually stressed demo
case. The budget calibrates the protocol and does not claim convergence.
"""

from sageflex.algorithms.mappo import PRDL_MAPPO_DEFINITION
from sageflex.envs import TransDistNetEnv
from sageflex.experiments.example_fleets import heterogeneous_grid_agent_configs
from sageflex.envs.trans_distnet_env import EnvironmentParameters


SCIENCE_INTENT = {
    "baseline_id": "trans-distnet-prdl-mappo-pilot-v2",
    "budget_tier": "practical_pilot",
    "claim": "protocol calibration; convergence is not claimed",
    "differentiability": "pending",
}


config = dict(
    data_path="trans_distnet",
    algorithm=PRDL_MAPPO_DEFINITION,
    critic_input_mode="global_state_plus_local",
    feasibility_tolerance=1e-3,
    environment=TransDistNetEnv,
    network_name="ieee13",
    action_type="continuous",
    seed=3,
    training_episode_order_seed=20260801,
    evaluation_seed=314159,
    selection_strategy="validation",
    validation_seeds=(271828, 161803, 577215),
    hours=24,
    dt=0.25,
    profile_assignments={
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {"distribution_demand": "shared", "transmission_demand": "shared"},
        },
        "assignment_seed": 42,
    },
    data_storage="auto",
    learning_rate=1e-3,
    num_parallel_envs=16,
    dual_updates=6,
    policy_updates_per_dual_update=10,
    ppo_epochs=4,
    num_minibatches=4,
    updates_per_chunk=10,
    checkpoint_interval_chunks=1,
    validation_interval_chunks=2,
    validation_fraction=0.25,
    test_fraction=0.25,
    tracking_mode="disabled",
    tracking_entity=None,
    dual_learning_rates={
        "soc_step": 150.0,
        "soc_end": 150.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 150.0,
        "distribution_voltage": 150.0,
        "transmission_voltage": 150.0,
        "transmission_lineflow": 150.0,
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
            # Transmission Newton/adjoint solver: "native_gmres",
            # "native_bicgstab", or "spineax_cudss". cuDSS is recommended
            # on compatible Linux/NVIDIA CUDA 13 systems after a memory check.
            transmission_linear_solver="native_gmres",
        ),
        # Newton stops at transmission_tolerance; this is the maximum number
        # of updates allowed before the solve is reported as non-converged.
        "transmission_max_iterations": 20,
    },
    agent_configs=heterogeneous_grid_agent_configs(),
)
