"""Declared fixed per-device controls for the CS4 naive baseline."""

from dataclasses import asdict
import hashlib
import time

import jax.numpy as jnp
from flax import struct
import numpy as np

from sageflex.algorithm_tools.artifacts import write_json_document
from sageflex.algorithm_tools.provenance import to_json_value
from benchmarks.case_study_4.evaluation import evaluate_cs4_policy
from sageflex.algorithms.api import PolicyDiagnostics
from sageflex.agents.batching import agent_action_dict


FIXED_ACTIONS = {'battery': 0., 'heat_pump': 0., 'gen': 0.}


@struct.dataclass
class FixedPolicy:
    """Declared baseline actions, with the ordinary policy lifecycle."""

    actions: object
    metadata: object = struct.field(pytree_node=False)
    diagnostic_names = ()

    def initial_state(self, batch_shape):
        return ()

    def prepare_episode(self, state, context):
        return state

    def reset(self, state, episode_start):
        return state

    def act_arrays(self, state, time_step, key, *, deterministic):
        return self.actions, state, PolicyDiagnostics(jnp.empty((time_step.costs.raw_agent.shape[-1], 0), dtype=jnp.float32))

    def act(self, state, time_step, key, *, deterministic):
        actions, state, diagnostics = self.act_arrays(state, time_step, key, deterministic=deterministic)
        return agent_action_dict(actions, self.metadata), state, diagnostics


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
    evaluation = evaluate_cs4_policy(env, FixedPolicy(jnp.asarray(actions), runtime.environment_metadata), runtime.episode_provider,
        evaluation_seed=config.evaluation_seed, test_days=test_days,
        constraint_mode=config.constraint_mode, constraint_penalties=config.constraint_penalties)
    write_json_document(output/'final-test.json', dict(evaluation=to_json_value(asdict(evaluation)),
        test_days=test_days, is_pilot=pilot, per_device_actions=FIXED_ACTIONS))
    assert evaluation.aggregate.step_count == test_days*config.episode_length
    assert all(solver.failure_count == 0 for solver in evaluation.aggregate.solvers.values())
    write_json_document(output/'result.json', dict(phase='complete',
        agents=env.num_agents, training_updates=0, test_days=test_days,
        evaluated_steps=evaluation.aggregate.step_count, is_pilot=pilot,
        seconds=time.perf_counter()-started))
