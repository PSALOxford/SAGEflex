"""GradMAP on case14 + IEEE13 with explicit cuDSS solver selection.

Requires Linux, a compatible NVIDIA GPU and the cuda13-spineax extra.
This is a soft-penalty experiment, not a guarantee of constraint satisfaction.
"""

from sageflex.algorithms.gradmap import GRADMAP
from sageflex.envs import TransDistNetEnv
from sageflex.envs.trans_distnet_env import EnvironmentParameters
from sageflex.agents.example_fleets import heterogeneous_grid_agent_configs


config = dict(
    # A verified package below data/. Prepare it with init-data --config.
    # The full comparison uses 365 daily episodes at 15-minute resolution.
    data_path="trans_distnet",
    algorithm=GRADMAP,
    environment=TransDistNetEnv,
    network_name="ieee13",
    seed=42,
    action_type="continuous",
    hours=24,
    dt=0.25,
    # 500 parallel rollouts, each contributing a complete 96-step day/update.
    num_parallel_envs=500,
    steps_per_environment_per_update=96,
    # True recomputes physical-step intermediates to reduce gradient memory.
    checkpoint_environment_step=False,
    training_updates=200,
    hidden_dims=(16,),
    activation="tanh",
    learning_rate=5e-4,
    initial_log_std=-2.0,
    entropy_coefficient=0.01,
    # Optimize the local gradient surrogate while limiting policy displacement.
    proximal_updates=80,
    initial_proximal_coefficient=50.0,
    minimum_proximal_coefficient=50.0,
    maximum_proximal_coefficient=10000.0,
    proximal_adjustment_factor=1.1,
    trust_region_radius=0.03,
    updates_per_chunk=10,
    # Keep the newest two resume points; inference policies are never pruned.
    # None keeps every resume checkpoint.
    max_resume_checkpoints=2,
    evaluation_batch_size=16,
    # Full held-out validation every 10 updates can dominate total runtime.
    validation_interval_chunks=1,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    validation_fraction=0.25,
    test_fraction=0.25,
    tracking_mode="disabled",
    run_name="coupled_gradmap_cudss",
    profile_assignments={
        # Each group accepts shared, unique or sample_with_replacement.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {"distribution_demand": "shared", "transmission_demand": "shared"},
        },
        "assignment_seed": 42,
    },
    # Fixed penalties in the learner objective; no dual-multiplier updates.
    constraint_penalties={
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 50.0,
        "temp_end": 50.0,
        "gen_ramp": 50.0,
        "distribution_voltage": 50.0,
        "transmission_voltage": 50.0,
        "transmission_lineflow": 50.0,
    },
    environment_options={
        "environment_parameters": EnvironmentParameters(
            feeder_base_load_scale=0.2,
            # Power flow: "explicit_zbus" retains dense Z; "implicit_zbus"
            # retains sparse Y and solves at each fixed-point iteration.
            distribution_power_flow="implicit_zbus",
            # Linear solver: "native_gmres" / "native_bicgstab" work on CPU
            # and GPU. "spineax_cudss" requires implicit_zbus and CUDA 13.
            distribution_linear_solver="spineax_cudss",
            # "implicit" differentiates the converged root and is required
            # here. "unrolled" is only available with explicit_zbus.
            distribution_derivative="implicit",
            # Newton and adjoint solver: "native_gmres", "native_bicgstab",
            # or "spineax_cudss". cuDSS is selected for both networks here;
            # it is not an automatic fallback for rejected native gradients.
            transmission_linear_solver="spineax_cudss",
            transmission_v_min=1.0178,
            transmission_v_max=1.07,
            transmission_line_mva_limit=158.0,
        ),
        "transmission_max_iterations": 20,
        # Amplify feeder import at the case14 coupling bus, as in the coupled
        # MAPPO comparison. This is a modelling choice, not a unit conversion.
        "transmission_power_scale": 15.0,
    },
    agent_configs=heterogeneous_grid_agent_configs(),
)
