"""Config for MAPPO-het on hierarchical case14 + IEEE13 TransDistNet."""

from sageflex.envs.distnet_env import build_plot_demo_agent_configs
from sageflex.envs.trans_distnet_env import EnvParams


# The primal-dual trainer vmaps rollouts over batch_size, so this is the
# number of parallel environment episodes collected per primal update.
parallel_envs = 500
constraint_lrs = {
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
    algorithm="primal_dual_marl",
    policy_variant="mappo_het",
    env_name="trans_distnet",
    network_name="ieee13",
    action_type="continuous",
    action_nbins=5,
    seed=11,
    episode_length=96,
    device_data={
        "battery": {
            "path": "src/sageflex/data/envs/example_device_data/battery.csv",
            "shared": True,
        },
        "heat_pump": {
            "path": "src/sageflex/data/envs/example_device_data/heat_pump.csv",
            "shared": True,
        },
        "gen": {
            "path": "src/sageflex/data/envs/example_device_data/gen.csv",
            "shared": True,
        },
    },
    learning_rate=1e-3,
    episodes_per_batch=parallel_envs,
    num_dual_iterations=10,
    primal_steps_per_dual=5,
    ppo_epochs=40,
    num_minibatches=1,
    print_every=5,
    test_prop=2 / 8,
    algorithm_dir="rl",
    artifact_tag="network_constrained",
    constraint_lrs=constraint_lrs,
    gamma=0.9999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.0,
    vf_coef=0.25,
    max_grad_norm=0.5,
    init_log_std=0.0,
    env_kwargs={
        "env_params": EnvParams(
            # Stress a controllable transmission operating margin for the
            # manual on/off comparison. The case14 base point has a tiny
            # fixed over-voltage that is mostly insensitive to feeder actions;
            # this lower-bound margin makes the violation depend on feeder
            # import instead of the static base-case voltage.
            transmission_v_min=1.0178,
            transmission_v_max=1.07,
            transmission_line_mva_limit=158.0,
        ),
        # Scale the IEEE-13 feeder above the case14 bus-10 fixed load so the
        # transmission constraints are visible and policy-controllable.
        "transmission_power_scale": 15.0,
    },
    agent_configs=build_plot_demo_agent_configs(),
)
