"""GradMAP gallery: three heterogeneous home agents, no power-flow solver."""

from sageflex.algorithms.gradmap import GRADMAP
from sageflex.envs import HEMS
from sageflex.experiments.example_fleets import heterogeneous_grid_agent_configs

config = dict(
    data_path="policy_gallery",
    algorithm=GRADMAP,
    environment=HEMS,
    network_name="hems",
    seed=42,
    action_type="continuous",
    hours=24,
    dt=0.25,
    num_parallel_envs=128,
    steps_per_environment_per_update=96,
    training_updates=500,
    learning_rate=5e-4,
    hidden_dim=16,
    activation="tanh",
    initial_log_std=-2.0,
    entropy_coefficient=0.001,
    proximal_updates=80,
    updates_per_chunk=50,
    checkpoint_interval_chunks=5,
    max_resume_checkpoints=2,
    validation_interval_chunks=5,
    selection_strategy="validation",
    validation_seeds=(101,),
    validation_fraction=0.2,
    test_fraction=0.2,
    evaluation_batch_size=16,
    tracking_mode="disabled",
    run_name="gallery_hems",
    profile_assignments={
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "sample_with_replacement", "solar": "shared", "heat_pump": "shared"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    constraint_penalties={
        "soc_step": 50.0, "soc_end": 50.0, "temp_step": 50.0,
        "temp_end": 50.0, "gen_ramp": 50.0, "substation": 50.0,
    },
    agent_configs=heterogeneous_grid_agent_configs(),
)
