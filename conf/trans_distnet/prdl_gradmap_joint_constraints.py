"""Five-feeder joint-constraint calibration candidate D (experimental).

Case30 + five IEEE13 representatives; original transmission current ratings.
On 365 days: train 0..119, validation 120..164, test 165..364.

The 35x feeder embedding gives the measured seed-42 initial deterministic policy
an instantaneous validation peak of about 1.1284 times the original current
rating. It represents synchronous feeder multiplicity, not 35 independent
simulations. Each agent still represents a 40-house-equivalent portfolio.

This 500-update candidate passes the declared component-wise validation
criteria for one training seed. It is not yet a replicated cross-season result
or a safety guarantee. Check each constraint, not just the summed violation;
initially zero requested-SOC violations become small positive residuals.
See docs/reproducibility/joint-constraints.md for measurements and limitations.
"""

from sageflex.algorithms.gradmap import PRDL_GRADMAP
from sageflex.envs import TransDistNetEnv
from sageflex.envs.trans_distnet_env import DistributionFeeder, EnvironmentParameters


config = dict(
    # Run init-data and verify-data first; at least 15 unique demand IDs.
    data_path="trans_distnet",
    algorithm=PRDL_GRADMAP,
    environment=TransDistNetEnv,
    network_name="ieee13",
    seed=42,
    training_episode_order_seed=42,
    action_type="continuous",
    hours=24,
    dt=0.25,
    # 256 parallel full days per fresh gradient, 500 fresh gradients in total.
    num_parallel_envs=256,
    steps_per_environment_per_update=96,
    # True recomputes physical-step intermediates to reduce gradient memory.
    checkpoint_environment_step=False,
    dual_updates=50,
    policy_updates_per_dual_update=10,
    proximal_updates=80,
    learning_rate=3e-4,
    hidden_dims=(32,),
    activation="tanh",
    initial_log_std=-2.0,
    entropy_coefficient=0.001,
    initial_proximal_coefficient=50.0,
    minimum_proximal_coefficient=50.0,
    maximum_proximal_coefficient=10000.0,
    proximal_adjustment_factor=1.1,
    trust_region_radius=0.03,
    dual_learning_rates={
        "soc_step": 5000000.0,
        "soc_end": 5000.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 150.0,
        "distribution_voltage": 5000.0,
        "transmission_voltage": 5000.0,
        # Matched ablation: set only this rate to 0, leaving metrics intact.
        "transmission_current": 5000000.0,
    },
    updates_per_chunk=10,
    validation_interval_chunks=10,
    evaluation_batch_size=16,
    max_resume_checkpoints=2,
    selection_strategy="validation",
    validation_seeds=(101, 202),
    validation_fraction=0.125,  # floor(365 * 0.125) = 45 validation days.
    test_fraction=0.55,  # floor(365 * 0.55) = 200 test days; 120 remain for training.
    feasibility_tolerance=1e-3,
    tracking_mode="disabled",
    run_name="prdl_gradmap_joint_constraints",
    profile_assignments={
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "unique", "solar": "shared"},
            "network": {
                "distribution_demand": "sample_with_replacement",
                "transmission_demand": "sample_with_replacement",
            },
        },
        # Keep source assignments fixed across training-seed repetitions.
        "assignment_seed": 42,
    },
    environment_options={
        "transmission_case": "case30",
        "transmission_max_iterations": 20,
        "distribution_feeders": (
            DistributionFeeder("A", ("A_0", "A_1", "A_2"), transmission_bus=7, power_scale=35.0),
            DistributionFeeder("B", ("B_0", "B_1", "B_2"), transmission_bus=21, power_scale=35.0),
            DistributionFeeder("C", ("C_0", "C_1", "C_2"), transmission_bus=30, power_scale=35.0),
            DistributionFeeder("D", ("D_0", "D_1", "D_2"), transmission_bus=19, power_scale=35.0),
            DistributionFeeder("E", ("E_0", "E_1", "E_2"), transmission_bus=24, power_scale=35.0),
        ),
        "environment_parameters": EnvironmentParameters(
            # All portfolio capacities and powers below are already physical.
            capacity_scale=1.0,
            feeder_base_load_scale=0.2,
            # "explicit_zbus": dense Z; "implicit_zbus": retain sparse Y.
            distribution_power_flow="implicit_zbus",
            # "native_gmres" / "native_bicgstab": CPU or GPU.
            # "spineax_cudss": NVIDIA CUDA 13 + cuda13-spineax extra;
            # requires implicit_zbus. No automatic numerical fallback.
            distribution_linear_solver="spineax_cudss",
            # "implicit" differentiates the converged root.
            # "unrolled" is available only with explicit_zbus.
            distribution_derivative="implicit",
            transmission_linear_solver="spineax_cudss",
            v_min=0.95,
            v_max=1.05,
            transmission_v_min=0.94,
            transmission_v_max=1.06,
            # "current": both branch ends; "mva": uniform MVA limit.
            transmission_line_constraint="current",
            # None converts original case RATE_A using nominal base_kV.
            # Alternatively supply 41 ampere values or 41 (from_A, to_A) pairs.
            transmission_line_current_limits_A=None,
        ),
    },
    agent_configs=[
        {
            "agent_name": f"{feeder}_{index}",
            "devices": [
                {"type": "battery", "device_name": "storage",
                 "capacity": capacity, "max_power": power,
                 "end_soc_target": capacity / 2.0},
                {"type": "demand", "device_name": "demand", "peak_power_kW": 160.0},
                {"type": "solar", "device_name": "solar", "peak_power_kW": 120.0},
            ],
        }
        for feeder in "ABCDE"
        # Explicit kWh and kW: 40x (9,4), (10.5,5), (11,5.5).
        for index, (capacity, power) in enumerate(((360.0, 160.0), (420.0, 200.0), (440.0, 220.0)))
    ],
)
