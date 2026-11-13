"""Four-step HEMS fixture for the direct autodiff tutorial."""

from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS


config = dict(
    hidden_dims=(16, 16),
    data_path="hems_differentiable",
    algorithm=IPPO,
    environment=HEMS,
    network_name="hems",
    action_type="continuous",
    seed=42,
    selection_strategy="final",
    validation_seeds=(),
    hours=4,
    dt=1.0,
    profile_assignments={
        "assignment": {
            "agents": "unique",
            "devices": {
                "demand": "unique",
                "solar": "unique",
                "heat_pump": "unique",
            },
            "network": {},
        },
        "assignment_seed": 42,
    },
    data_storage="memory",
    num_parallel_envs=1,
    steps_per_environment_per_update=4,
    training_updates=1,
    ppo_epochs=1,
    num_minibatches=1,
    test_fraction=0.0,
    validation_fraction=0.0,
    constraint_penalties={},
    agent_configs=[
        dict(
            agent_name="home",
            devices=[
                dict(
                    type="demand",
                    device_name="demand",
                    peak_power_kW=3.0,
                ),
                dict(
                    type="solar",
                    device_name="solar",
                    peak_power_kW=1.0,
                ),
                dict(
                    type="battery",
                    device_name="battery",
                    capacity=20.0,
                    max_power=5.0,
                    end_soc_target=5.0,
                    use_nonlinear_efficiency=False,
                    device_safe_clipping=True,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump",
                    theta_r=20.0,
                    p_rated=4.0,
                ),
                dict(
                    type="gen",
                    device_name="generator",
                    p_min=0.0,
                    p_max=5.0,
                    ramp_up=0.1,
                    ramp_down=0.1,
                ),
            ],
        )
    ],
)
