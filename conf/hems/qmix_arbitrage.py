"""Train discrete QMIX on the same battery-arbitrage problem as IPPO."""

from sageflex.algorithms.qmix import QMIX
from ippo_arbitrage import config as ippo_config


config = dict(ippo_config)
for ppo_option in (
    "ppo_epochs", "num_minibatches", "anneal_learning_rate", "entropy_coefficient",
):
    config.pop(ppo_option)
config.update(
    algorithm=QMIX,
    action_type="discrete",
    discrete_action_bins=9,
    run_name="qmix_arbitrage",
    gamma=0.99,
    replay_capacity=196_608,
    replay_batch_size=4096,
    learning_starts=48_000,
    gradient_steps_per_update=8,
    n_step=8,
    target_update_interval=1,
    epsilon_anneal_updates=300,
    updates_per_chunk=50,
    validation_interval_chunks=1,
    checkpoint_interval_chunks=2,
    max_resume_checkpoints=2,
)
