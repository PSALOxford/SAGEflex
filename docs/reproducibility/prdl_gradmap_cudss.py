"""Experimental coupled-grid PRDL GradMAP recipe; NVIDIA/CUDA 13 only.

Uses the same fleet and physical limits as gradmap_cudss.py. Projected dual
ascent changes constraint weights, not device physics or network limits.
No learned policy is guaranteed feasible; inspect component violations.
"""

from sageflex.algorithms.gradmap import PRDL_GRADMAP
from sageflex.envs import TransDistNetEnv
from sageflex.envs.trans_distnet_env import EnvironmentParameters
from sageflex.agents.example_fleets import heterogeneous_grid_agent_configs

config = dict(
    # Required verified package below data/. The recorded study uses 365 days
    # at 15-minute resolution: 183 train, 91 validation, 91 test.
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
    # 20 dual cycles x 10 fresh-gradient updates = 200 learner updates.
    # Each fresh gradient supports 80 cached-gradient proximal policy steps.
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
    # Multipliers start at zero. Every tenth learner update uses that
    # update's mean episode violation, not an average over all ten updates:
    # lambda[c] += dual_learning_rates[c] * mean_episode_violation[c].
    # The signal is normalized and non-negative, so lambda cannot decrease.
    dual_learning_rates={
        "soc_step": 150.0,
        "soc_end": 150.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 150.0,
        "distribution_voltage": 5000.0,
        "transmission_voltage": 5000.0,
        # Retained from the reference recipe; not tuned on active line limits.
        "transmission_lineflow": 300000.0,
    },
    updates_per_chunk=10,
    # Validate every 50 updates, including the untrained policy at update 0.
    validation_interval_chunks=5,
    evaluation_batch_size=16,
    max_resume_checkpoints=2,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    validation_fraction=0.25,
    test_fraction=0.25,
    # Selection checks the worst-seed mean total normalized violation.
    # If no checkpoint meets this tolerance, it selects violation before cost.
    feasibility_tolerance=1e-3,
    tracking_mode="disabled",
    run_name="coupled_prdl_gradmap_cudss",
    profile_assignments={
        # Each group also accepts "unique" or "sample_with_replacement".
        # Profile IDs stay assigned to the same targets across episodes.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {"distribution_demand": "shared", "transmission_demand": "shared"},
        },
        "assignment_seed": 42,
    },
    environment_options={
        "environment_parameters": EnvironmentParameters(
            feeder_base_load_scale=0.2,
            # Representation: "explicit_zbus" keeps dense Z; "implicit_zbus"
            # keeps sparse Y. cuDSS requires the latter.
            distribution_power_flow="implicit_zbus",
            # Linear solver: "native_gmres"/"native_bicgstab" on CPU or GPU;
            # "spineax_cudss" requires NVIDIA, CUDA 13, cuda13-spineax extra.
            distribution_linear_solver="spineax_cudss",
            # "implicit" is required by implicit_zbus. "unrolled" is only
            # available with explicit_zbus (up to 20 traced iterations).
            distribution_derivative="implicit",
            # Transmission uses NR with implicit differentiation. Same three
            # linear-solver choices; cuDSS is explicit here, never a fallback.
            transmission_linear_solver="spineax_cudss",
            # Preserve the stress case's physical limits. Low-load case14 can
            # retain weakly controllable overvoltage: inspect it, do not assume
            # a larger dual learning rate can eliminate it.
            transmission_v_min=1.0178,
            transmission_v_max=1.07,
            transmission_line_mva_limit=158.0,
        ),
        "transmission_max_iterations": 20,
        "transmission_power_scale": 15.0,
    },
    # Three heterogeneous agents; the existing IEEE13 capacity scale is 80.
    agent_configs=heterogeneous_grid_agent_configs(),
)
