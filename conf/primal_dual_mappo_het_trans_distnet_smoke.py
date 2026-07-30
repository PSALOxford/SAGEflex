"""Minimal TransDistNet MAPPO-het smoke config for train.py/test.py."""

from sageflex.envs.distnet_env import build_plot_demo_agent_configs
from sageflex.envs.trans_distnet_env import EnvParams


# The primal-dual trainer vmaps rollouts over batch_size, so this is the
# number of parallel environment episodes collected per primal update.
parallel_envs = 1
constraint_lrs = {
    "soc_step": 0.0,
    "soc_end": 0.0,
    "temp_step": 0.0,
    "temp_end": 0.0,
    "gen_ramp": 0.0,
    "distribution_voltage": 1000.0,
    "transmission_voltage": 0.0,
    "transmission_lineflow": 2000.0,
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
    num_dual_iterations=1,
    primal_steps_per_dual=1,
    ppo_epochs=1,
    num_minibatches=1,
    print_every=1,
    test_prop=4 / 8,
    algorithm_dir="rl",
    artifact_tag="smoke",
    constraint_lrs=constraint_lrs,
    gamma=0.9999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.002,
    vf_coef=0.25,
    max_grad_norm=0.5,
    init_log_std=0.0,
    env_kwargs={
        "env_params": EnvParams(
            transmission_v_min=0.94,
            transmission_v_max=1.06,
            transmission_line_mva_limit=158.0,
        ),
    },
    agent_configs=build_plot_demo_agent_configs(),
)
