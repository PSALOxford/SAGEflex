"""Config for MAPPO-het on hierarchical case14 + IEEE13 TransDistNet."""

from sageflex.envs.distnet_env import build_plot_demo_agent_configs
from sageflex.envs.trans_distnet_env import EnvParams


# The primal-dual trainer vmaps rollouts over batch_size, so this is the
# number of parallel environment episodes collected per primal update.
parallel_envs = 500
profile_days = 396
test_days = 31
constraint_lrs = {
    "soc_step": 150.0,
    "soc_end": 150.0,
    "temp_step": 150.0,
    "temp_end": 150.0,
    "gen_ramp": 150.0,
    "distribution_voltage": 150.0,
    "transmission_voltage": 150.0,
    "transmission_lineflow": 150.0,
}

config = dict(
    algorithm="primal_dual_marl",
    policy_variant="mappo_het",
    env_name="trans_distnet",
    network_name="ieee13",
    action_type="continuous",
    action_nbins=5,
    seed=11,
    learning_rate=1e-3,
    batch_size=parallel_envs,
    num_dual_iterations=10,
    primal_steps_per_dual=5,
    ppo_epochs=40,
    num_minibatches=1,
    print_every=5,
    data_size=profile_days,
    test_prop=test_days / profile_days,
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
            transmission_v_min=0.94,
            transmission_v_max=1.06,
            transmission_line_mva_limit=158.0,
        ),
    },
    agent_configs=build_plot_demo_agent_configs(),
)
