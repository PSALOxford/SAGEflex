"""Use the project learner with the three homes in the MADDPG guide."""

from sageflex.envs import HEMS

from algorithms.maddpg import MADDPG

config = dict(
    # Prepare this package with init-data and verify-data before training.
    data_path="tutorial_maddpg_24h",
    algorithm=MADDPG,
    environment=HEMS,
    network_name="hems",
    # MADDPG requires continuous actions. The maintained IPPO config currently
    # uses five-bin discrete actions, so their scores are not a controlled
    # algorithm comparison even though the remaining protocol is aligned.
    action_type="continuous",
    # Independent meanings: model/exploration RNG, training-data order, and
    # evaluation action/environment RNG respectively.
    seed=42,
    training_episode_order_seed=42,
    evaluation_seed=12345,
    # Select the checkpoint with the highest mean deterministic validation
    # return over these three fixed environment seeds.
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    # Match the discrete IPPO example with 24 hours at 15-minute resolution.
    hours=24,
    dt=0.25,
    # Vectorized environment width. One learner update runs 64 environments
    # simultaneously for 96 steps; 500 updates collect 3,072,000 rows.
    num_parallel_envs=64,
    total_updates=500,
    steps_per_environment_per_update=96,
    # Replay optimisation budget after each new collection. This is deliberately
    # separate from the number of newly collected environment transitions.
    gradient_steps_per_update=80,
    # Ordered hidden-layer widths; output layers follow the action/value size.
    hidden_dims=(64, 64),
    # Optional separate structures; None uses hidden_dims.
    actor_hidden_dims=None,  # e.g. (128, 64, 32)
    critic_hidden_dims=None,  # e.g. (256, 128)
    # Separate Adam step sizes for deterministic actors and critics.
    actor_learning_rate=3e-4,
    critic_learning_rate=1e-3,
    # The replay ring keeps this many transition rows and overwrites the oldest
    # rows when full. Each gradient step samples replay_batch_size rows.
    replay_capacity=262_144,
    replay_batch_size=4096,
    # Sum at most eight real rewards before bootstrapping the target critic.
    # At dt=0.25 hours, n_step=8 exposes two hours of consequences directly.
    # Set n_step=1 for the ordinary one-step Bellman target.
    n_step=8,
    # The first learner update uses independent Uniform[-1, 1] actions. Later
    # updates add Gaussian noise to actor actions; its standard deviation falls
    # linearly from 0.10 to 0.02 over 200 actor-guided updates.
    uniform_warmup_updates=1,
    exploration_initial_std=0.10,
    exploration_final_std=0.02,
    exploration_decay_updates=200,
    # Polyak target update: 0.005 means targets move 0.5% toward online weights
    # after every replay gradient step.
    target_tau=0.005,
    # Per-15-minute reward discount. 0.9999 is intentionally near-undiscounted.
    gamma=0.9999,
    # Clip each actor/critic gradient tree to this global L2 norm before Adam.
    max_gradient_norm=0.5,
    # Chronological split membership is seed-independent: 50% train, then 25%
    # validation, then 25% test.
    validation_fraction=2 / 8,
    test_fraction=2 / 8,
    # Host-side cadence. Metrics/checkpoints occur every 10 learner updates;
    # validation occurs every fifth such chunk, hence every 50 updates.
    updates_per_chunk=10,
    checkpoint_interval_chunks=1,
    validation_interval_chunks=5,
    # Runtime/output choices; these do not change the MADDPG equations.
    data_storage="memory",
    tracking_mode="disabled",
    runs_directory="runs",
    # Soft reward penalty: reward subtracts coefficient * normalized_violation
    # / 1000. gen_ramp is inapplicable to this fleet and therefore remains zero.
    constraint_penalties={
        "soc_step": 100.0,
        "soc_end": 100.0,
        "temp_step": 100.0,
        "temp_end": 100.0,
        "gen_ramp": 0.0,
        "substation": 100.0,
    },
    # Every home uses the same complete source trajectory for each listed data
    # group. assignment_seed matters only for stochastic assignment modes.
    profile_assignments={
        "assignment": {
            "agents": "shared",
            "devices": {
                "demand": "shared",
                "solar": "shared",
                "heat_pump": "shared",
            },
            "network": {},
        },
        "assignment_seed": 42,
    },
    # Use the same fleet as the discrete IPPO example.
    agent_configs=[
        dict(
            agent_name="home_0",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=8.0,
                    max_power=3.5,
                    end_soc_target=4.0,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=3.8,
                    p_rated_ref=3.8,
                    c_th=2.0,
                    r_th=5.0,
                    cop=2.25,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
        dict(
            agent_name="home_1",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=9.0,
                    max_power=4.0,
                    end_soc_target=4.5,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=4.0,
                    p_rated_ref=4.0,
                    c_th=2.1,
                    r_th=5.2,
                    cop=2.2,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
        dict(
            agent_name="home_2",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=7.5,
                    max_power=3.2,
                    end_soc_target=3.75,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=3.6,
                    p_rated_ref=3.6,
                    c_th=1.9,
                    r_th=4.8,
                    cop=2.3,
                    theta_r=19.5,
                    end_temp_target=19.5,
                    deadband=1.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
    ],
)
