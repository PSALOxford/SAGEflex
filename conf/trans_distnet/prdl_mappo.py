"""Primal-dual MAPPO config for hierarchical case14 + IEEE13 TransDistNet."""

from sageflex.algorithms.mappo import PRDL_MAPPO_DEFINITION
from sageflex.envs import TransDistNetEnv
from sageflex.experiments.example_fleets import heterogeneous_grid_agent_configs
from sageflex.envs.trans_distnet_env import EnvironmentParameters


# The primal-dual trainer vmaps rollouts over batch_size, so this is the
# number of parallel environment episodes collected per primal update.
parallel_envs = 500
dual_learning_rates = {
    "soc_step": 150.0,
    "soc_end": 150.0,
    "temp_step": 150.0,
    "temp_end": 150.0,
    "gen_ramp": 150.0,
    "distribution_voltage": 500.0,
    "transmission_voltage": 500000.0,
    "transmission_lineflow": 300000.0,
}

config = dict(
    # Required subpath below repository data/. One verified package may be
    # reused by compatible transmission-distribution experiments.
    data_path="trans_distnet",
    algorithm=PRDL_MAPPO_DEFINITION,
    critic_input_mode="global_state_plus_local",
    feasibility_tolerance=1e-3,
    environment=TransDistNetEnv,
    network_name="ieee13",
    action_type="continuous",
    discrete_action_bins=5,
    seed=11,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    hours=24,
    dt=0.25,  # hours per step = 15 minutes
    profile_assignments={
        # Network-owned demand is assigned separately from agent devices.
        # Every group accepts shared, unique, or sample_with_replacement.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {"distribution_demand": "shared", "transmission_demand": "shared"},
        },
        "assignment_seed": 42,
    },
    learning_rate=1e-3,
    num_parallel_envs=parallel_envs,
    dual_updates=10,
    policy_updates_per_dual_update=5,
    ppo_epochs=40,
    num_minibatches=1,
    validation_interval_chunks=1,
    validation_fraction=2 / 8,
    test_fraction=2 / 8,
    run_name="network_constrained",
    dual_learning_rates=dual_learning_rates,
    gamma=0.9999,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    entropy_coefficient=0.0,
    value_loss_coefficient=0.25,
    max_gradient_norm=0.5,
    initial_log_std=0.0,
    environment_options={
        "environment_parameters": EnvironmentParameters(
            feeder_base_load_scale=0.2,
            # Distribution representation: "explicit_zbus" stores dense Z;
            # "implicit_zbus" retains sparse Y and solves at each iteration.
            distribution_power_flow="explicit_zbus",
            # Distribution linear solver: "native_gmres",
            # "native_bicgstab", or "spineax_cudss". cuDSS requires
            # implicit_zbus and the optional CUDA 13 installation.
            distribution_linear_solver="native_bicgstab",
            # Distribution gradient: "implicit" differentiates the converged
            # root and is required by implicit_zbus. "unrolled" differentiates
            # the fixed trace of up to 20 explicit_zbus iterations.
            distribution_derivative="implicit",
            # Transmission Newton/adjoint solver: "native_gmres",
            # "native_bicgstab", or "spineax_cudss". On a compatible
            # Linux/NVIDIA CUDA 13 system, cuDSS is the recommended starting
            # point; check its per-environment factor memory at the real batch.
            # This checked-in config keeps native_gmres for portable installs.
            transmission_linear_solver="native_gmres",
            # Stress a controllable transmission operating margin for the
            # manual on/off comparison. The case14 base point has a tiny
            # fixed over-voltage that is mostly insensitive to feeder actions;
            # this lower-bound margin makes the violation depend on feeder
            # import instead of the static base-case voltage.
            transmission_v_min=1.0178,
            transmission_v_max=1.07,
            transmission_line_mva_limit=158.0,
        ),
        # Newton stops at transmission_tolerance; this is the maximum number
        # of updates allowed before the solve is reported as non-converged.
        "transmission_max_iterations": 20,
        # Scale the IEEE-13 feeder above the case14 bus-10 fixed load so the
        # transmission constraints are visible and policy-controllable.
        "transmission_power_scale": 15.0,
    },
    agent_configs=heterogeneous_grid_agent_configs(),
)

# Quick editing guide -------------------------------------------------------
# data_path is always below repository data/; e.g. "trans_distnet/case14".
# assignment: "shared", "unique", or "sample_with_replacement" independently
# for agents, devices, distribution demand, and transmission demand.
# critic_input_mode: "joint_obs_plus_local" or "global_state_plus_local".
# EnvironmentParameters above lists all distribution and transmission solver
# choices. See docs/reproducibility/power-flow-solvers.md for measured guidance.
# Set transmission voltage/line limits in EnvironmentParameters and coupling
# scale in transmission_power_scale; these are visible experiment choices.
# Change heterogeneous_grid_agent_configs() to define a different fleet.
# "prdl-mappo" automatically selects hard constraints; researchers choose the
# feasibility_tolerance and the named dual learning rates above.
