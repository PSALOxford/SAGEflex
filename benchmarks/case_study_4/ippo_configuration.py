"""Matched public IPPO baseline on the declared CS4 physical scenario."""

from sageflex.algorithms.ippo import PRDL_IPPO

from benchmarks.case_study_4.gradmap_configuration import gradmap_config


def ippo_config(**options):
    """Share the fleet, data, actor size and 20-by-10 dual schedule with GradMAP."""
    configuration = gradmap_config(**options)
    for name in ('proximal_updates', 'initial_proximal_coefficient',
                 'minimum_proximal_coefficient', 'maximum_proximal_coefficient',
                 'proximal_adjustment_factor', 'trust_region_radius',
                 'checkpoint_environment_step', 'record_episode_batches'):
        del configuration[name]
    configuration.update(algorithm=PRDL_IPPO, ppo_epochs=10, num_minibatches=1,
                         gamma=.9999, gae_lambda=.95, clip_epsilon=.2,
                         value_loss_coefficient=.25, anneal_learning_rate=False,
                         run_name=configuration['run_name'].replace('gradmap', 'ippo'))
    return configuration
