"""One-update IPPO smoke using the four-home Tutorial 11 HEDGE sample."""

from sageflex.algorithms.ippo import IPPO_DEFINITION
from sageflex.envs import HEMS


# These physical peaks are produced by convert_hedge_archive.py from the
# retained hedge_sample.npz. The CSV profiles contain only unitless shapes;
# keeping the peaks here preserves each generated home's original kW scale.
HEDGE_SAMPLE_PEAK_POWER_KW = (
    (2.948604106903076, 0.5369612574577332),
    (0.9036268591880798, 1.3211700916290283),
    (1.8595390319824219, 1.4738478660583496),
    (1.2449522018432617, 1.244781255722046),
)


config = dict(
    # Tutorial 11 creates and verifies this package below repository data/.
    data_path="hedge-study",
    algorithm=IPPO_DEFINITION,
    environment=HEMS,
    network_name="hems",
    action_type="discrete",
    discrete_action_bins=5,
    seed=42,
    selection_strategy="final",
    validation_seeds=(),
    # The retained HEDGE archive contains six hourly, 24-hour trajectories.
    hours=24,
    dt=1.0,
    profile_assignments={
        "assignment": {
            # Price and weather are bundled regional signals. Demand and solar
            # retain one fixed HEDGE source identity for each home.
            "agents": "shared",
            "devices": {
                "demand": "unique",
                "solar": "unique",
                "heat_pump": "shared",
            },
            "network": {},
        },
        "assignment_seed": 42,
    },
    learning_rate=3e-4,
    num_parallel_envs=1,
    steps_per_environment_per_update=24,
    # This is an integration smoke, not a performance benchmark.
    training_updates=1,
    ppo_epochs=1,
    num_minibatches=1,
    test_fraction=2 / 6,
    constraint_penalties={
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 50.0,
        "temp_end": 50.0,
        "gen_ramp": 0.0,
        "substation": 50.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    entropy_coefficient=0.002,
    value_loss_coefficient=0.25,
    max_gradient_norm=0.5,
    initial_log_std=0.0,
    activation="tanh",
    hidden_dim=16,
    anneal_learning_rate=False,
    agent_configs=[
        dict(
            agent_name=f"home_{home_index}",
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
                dict(
                    type="demand",
                    device_name="demand_main",
                    peak_power_kW=demand_peak_power_kw,
                ),
                dict(
                    type="solar",
                    device_name="solar_main",
                    peak_power_kW=solar_peak_power_kw,
                ),
            ],
        )
        for home_index, (
            demand_peak_power_kw,
            solar_peak_power_kw,
        ) in enumerate(HEDGE_SAMPLE_PEAK_POWER_KW)
    ],
)
