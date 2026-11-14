"""Experimental current-constrained case30 + three IEEE13 feeders (CUDA 13).

Nine independent battery controllers share no NN parameters. Battery capacities
and demand trajectories differ. This isolates storage/congestion coordination;
it is not the heating-constrained case14 study. No safety guarantee is implied.
"""

from sageflex.algorithms.gradmap import PRDL_GRADMAP
from sageflex.envs import TransDistNetEnv
from sageflex.envs.trans_distnet_env import DistributionFeeder, EnvironmentParameters


config = dict(
    # Initialize/verify once; the same package can serve different feeder counts.
    data_path="trans_distnet",
    algorithm=PRDL_GRADMAP,
    environment=TransDistNetEnv,
    network_name="ieee13",
    seed=42,
    training_episode_order_seed=42,
    action_type="continuous",
    hours=24,
    dt=0.25,
    num_parallel_envs=500,
    steps_per_environment_per_update=96,
    # True recomputes physical-step intermediates to reduce gradient memory.
    checkpoint_environment_step=False,
    dual_updates=20,
    policy_updates_per_dual_update=10,
    proximal_updates=80,
    learning_rate=5e-4,
    hidden_dims=(16,),
    activation="tanh",
    initial_log_std=-2.0,
    entropy_coefficient=0.01,
    initial_proximal_coefficient=50.0,
    minimum_proximal_coefficient=50.0,
    maximum_proximal_coefficient=10000.0,
    proximal_adjustment_factor=1.1,
    trust_region_radius=0.03,
    # Projected ascent uses normalized episode violations every ten updates.
    # Current: mean over time of max_branch,end relu(I/I_limit - 1).
    dual_learning_rates={
        # Faster ascent discourages requested SOC overshoot, even when
        # device-local clipping keeps the realized battery state in bounds.
        "soc_step": 15000.0,
        "soc_end": 150.0,
        "temp_step": 150.0, "temp_end": 150.0, "gen_ramp": 150.0,
        "distribution_voltage": 5000.0,
        "transmission_voltage": 5000.0,
        "transmission_current": 50000.0,
    },
    updates_per_chunk=10,
    validation_interval_chunks=5,
    evaluation_batch_size=16,
    max_resume_checkpoints=2,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    validation_fraction=0.25,
    test_fraction=0.25,
    feasibility_tolerance=1e-3,
    tracking_mode="disabled",
    run_name="three_feeder_prdl_gradmap",
    profile_assignments={
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "unique", "solar": "shared"},
            "network": {
                "distribution_demand": "sample_with_replacement",
                "transmission_demand": "sample_with_replacement",
            },
        },
        # Sample one ID per target ONCE; never resample at episode boundaries.
        "assignment_seed": 42,
    },
    environment_options={
        "transmission_case": "case30",
        "transmission_max_iterations": 20,
        "distribution_feeders": (
            DistributionFeeder("A", ("A_0", "A_1", "A_2"), transmission_bus=7, power_scale=25.0),
            DistributionFeeder("B", ("B_0", "B_1", "B_2"), transmission_bus=21, power_scale=25.0),
            DistributionFeeder("C", ("C_0", "C_1", "C_2"), transmission_bus=30, power_scale=25.0),
        ),
        "environment_parameters": EnvironmentParameters(
            capacity_scale=80.0,
            feeder_base_load_scale=0.2,
            # "explicit_zbus" keeps Z; "implicit_zbus" keeps Y and is
            # required by "spineax_cudss". No automatic solver fallback.
            distribution_power_flow="implicit_zbus",
            # "native_gmres" / "native_bicgstab": CPU or GPU.
            # "spineax_cudss": NVIDIA, CUDA 13, cuda13-spineax extra.
            distribution_linear_solver="spineax_cudss",
            # "implicit" required here; "unrolled" only with explicit_zbus.
            distribution_derivative="implicit",
            transmission_linear_solver="spineax_cudss",
            v_min=0.95, v_max=1.05,
            transmission_v_min=0.94, transmission_v_max=1.06,
            # "mva": old uniform transmission_line_mva_limit (None disables).
            # "current": BOTH ends of every branch have their own A limits.
            transmission_line_constraint="current",
            # None: derive I_limit = RATE_A * 1000 / (sqrt(3) * base_kV).
            # These are nominal-voltage conversions, NOT measured ampacities.
            # Alternative: tuple of 41 ampere limits, or 41 (from_A, to_A)
            # pairs in case30 branch order; explicit values must be finite
            # and positive for portable experiment artifacts.
            transmission_line_current_limits_A=None,
        ),
    },
    # net_index, if supplied, is local to the agent's assigned feeder.
    agent_configs=[
        {
            "agent_name": f"{feeder}_{index}",
            "devices": [
                {"type": "battery", "device_name": "storage",
                 "capacity": capacity, "max_power": power,
                 "end_soc_target": capacity / 2.0},
                {"type": "demand", "device_name": "demand", "peak_power_kW": 4.0},
                {"type": "solar", "device_name": "solar", "peak_power_kW": 3.0},
            ],
        }
        for feeder in "ABC"
        for index, (capacity, power) in enumerate(((9.0, 4.0), (10.5, 5.0), (11.0, 5.5)))
    ],
)
