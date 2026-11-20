"""Declared fixed per-device controls for the CS4 naive baseline."""

from dataclasses import asdict
from contextlib import closing
import hashlib
from itertools import islice
import time

import jax.numpy as jnp
import numpy as np

from sageflex.algorithm_tools.artifacts import write_json_document
from sageflex.algorithm_tools.provenance import to_json_value
from sageflex.evaluation.policy import FixedPolicy, evaluate_policy


FIXED_ACTIONS = {'battery': 0., 'heat_pump': 0., 'gen': 0.}


def evaluate_fixed_actions(config, runtime, output, *, pilot):
    """Score the fixed control baseline on the same chronological held-out days."""
    started = time.perf_counter()
    env = runtime.environment
    # The declared fleet has one scalar control per agent in contiguous thirds.
    counts = [env.num_agents//3 + (index < env.num_agents%3) for index in range(3)]
    actions = np.concatenate([np.full(count, control, dtype=np.float32)
        for count, control in zip(counts, FIXED_ACTIONS.values(), strict=True)])
    assert actions.shape == (env.num_agents,)
    test_days = 1 if pilot else runtime.episode_provider.get_split_episode_count('test')
    write_json_document(output/'controls.json', dict(
        per_device_actions=FIXED_ACTIONS, action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
        scope='Fixed normalized controls, no training, one scalar control per agent.',
        initial_state='Nominal reset on each held-out day.', test_days=test_days,
        is_pilot=pilot))
    def episodes():
        with closing(runtime.episode_provider.batches(split='test', batch_size=1,
                seed=config.evaluation_seed, shuffle=False, repeat=False)) as batches:
            yield from islice(batches, test_days)

    evaluation = evaluate_policy(
        env, FixedPolicy(jnp.asarray(actions), runtime.environment_metadata), episodes,
        evaluation_seeds=(config.evaluation_seed,), deterministic=True,
        initial_state_arrays=env.initial_state_arrays(use_random_perturbation=False),
        constraint_mode=config.constraint_mode, constraint_penalties=config.constraint_penalties)
    write_json_document(output/'final-test.json', dict(evaluation=to_json_value(asdict(evaluation)),
        test_days=test_days, is_pilot=pilot, per_device_actions=FIXED_ACTIONS))
    assert evaluation.aggregate.step_count == test_days*config.episode_length
    assert all(solver.failure_count == 0 for solver in evaluation.aggregate.solvers.values())
    write_json_document(output/'result.json', dict(phase='complete',
        agents=env.num_agents, training_updates=0, test_days=test_days,
        evaluated_steps=evaluation.aggregate.step_count, is_pilot=pilot,
        seconds=time.perf_counter()-started))
