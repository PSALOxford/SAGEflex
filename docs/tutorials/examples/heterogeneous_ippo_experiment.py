"""Five heterogeneous HEMS agents with independent IPPO parameters by default."""

from copy import deepcopy

from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS


battery = dict(
    type="battery", device_name="battery_main",
    capacity=8.0, max_power=2.0, end_soc_target=4.0,
)
heat_pump = dict(
    type="heat_pump", device_name="heat_pump_main",
    p_rated=3.8, p_rated_ref=3.8, c_th=2.0, r_th=5.0,
    cop=2.25, theta_r=20.0, end_temp_target=20.0, deadband=1.0,
)
passive_devices = [
    dict(type="demand", device_name="demand_main", peak_power_kW=2.0),
    dict(type="solar", device_name="solar_main", peak_power_kW=1.5),
]

config = dict(
    # Required subpath below repository data/. The heterogeneous agent example sets a fresh path.
    data_path="tutorial_heterogeneous_agents",
    algorithm=IPPO,
    environment=HEMS,
    network_name="hems",
    action_type="continuous",
    seed=42,
    training_episode_order_seed=42,
    evaluation_seed=12345,
    hours=24,
    dt=0.25,
    # All agents use the same architecture; input/output widths follow the fleet.
    hidden_dims=(64, 64),
    activation="tanh",
    initial_log_std=0.0,
    # Empty: independent parameters for every agent, even within one batch.
    # Partial example: {"battery_0": "battery_pair", "battery_1": "battery_pair"}.
    agent_parameter_groups={},
    num_parallel_envs=500,
    steps_per_environment_per_update=96,
    training_updates=1000,
    ppo_epochs=20,
    num_minibatches=1,
    learning_rate=3e-4,
    gamma=0.9999,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    entropy_coefficient=0.002,
    value_loss_coefficient=0.25,
    max_gradient_norm=0.5,
    anneal_learning_rate=False,
    # Eight chronological days: four training, two validation, two test.
    validation_fraction=0.25,
    test_fraction=0.25,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    updates_per_chunk=10,
    checkpoint_interval_chunks=10,
    validation_interval_chunks=10,
    tracking_mode="disabled",
    data_storage="memory",
    runs_directory="runs",
    # Penalize bound violations and terminal shortfalls, not only operating cost.
    # These are soft reward weights; they do not guarantee feasible actions.
    constraint_penalties=dict(
        soc_step=2000.0, soc_end=500.0, temp_step=2000.0,
        temp_end=500.0, gen_ramp=0.0, substation=500.0,
    ),
    # Profile sharing does not imply sharing neural parameters.
    profile_assignments={
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    agent_configs=[
        dict(agent_name="battery_0", devices=[battery.copy(), *deepcopy(passive_devices)]),
        dict(agent_name="battery_1", devices=[battery.copy(), *deepcopy(passive_devices)]),
        dict(agent_name="battery_2", devices=[battery.copy(), *deepcopy(passive_devices)]),
        dict(agent_name="heat_pump_0", devices=[heat_pump.copy(), *deepcopy(passive_devices)]),
        dict(
            agent_name="hybrid_0",
            devices=[battery.copy(), heat_pump.copy(), *deepcopy(passive_devices)],
        ),
    ],
)
