"""CS4's nominal daily reset protocol, using the public policy evaluator."""

import jax

from sageflex.data.scenario import EpisodeBatchWithMetadata
from sageflex.evaluation.policy import evaluate_policy


def evaluate_cs4_policy(env, policy, provider, *, evaluation_seed, test_days,
                        constraint_mode, constraint_penalties):
    """Score chronological test days from the declared nominal physical state."""
    def episodes():
        for index in range(test_days):
            episode = provider.get_episode(split='test', index=index)
            yield EpisodeBatchWithMetadata(
                profiles=jax.tree.map(lambda array: array[None], episode.profiles),
                metadata=(episode.metadata,),
            )

    return evaluate_policy(
        env, policy, episodes, evaluation_seeds=(evaluation_seed,),
        initial_state_arrays=env.initial_state_arrays(use_random_perturbation=False),
        deterministic=True, constraint_mode=constraint_mode,
        constraint_penalties=constraint_penalties,
    )
