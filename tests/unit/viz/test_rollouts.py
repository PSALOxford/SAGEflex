"""Selected episodes retain the evaluator's chronological replay semantics."""

from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import patch

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from sageflex.algorithms.api import PolicyDiagnostics
from sageflex.envs import HEMS
from sageflex.api import build_experiment
from sageflex.algorithm_tools.configuration import load_config
from sageflex.evaluation.rollouts import collect_policy_rollout, iter_policy_rollouts
from sageflex.evaluation.rollouts import scan_policy_episode
from sageflex.algorithms.api import PolicyEpisodeContext


class EarlyEndHEMS(HEMS):
    """Stop before the scan ends so filler must not consume the policy keys."""

    def termination(self, previous_state, next_state, rewards, costs, constraints, power_flow_output):
        return next_state.t >= 2


@struct.dataclass
class EpisodeAwarePolicy:
    action_shapes: tuple[tuple[str, tuple[int, ...]], ...] = struct.field(pytree_node=False)
    diagnostic_names = ()

    def initial_state(self, batch_shape):
        return jnp.zeros((*batch_shape, 3), dtype=jnp.int32)

    def prepare_episode(self, policy_state, context):
        return policy_state.at[0].add(1).at[1].set(
            context.episode_index + context.source_block_id
        )

    def reset(self, policy_state, episode_start):
        return policy_state.at[2].set(jnp.where(episode_start, 0, policy_state[2]))

    def act_arrays(
        self, policy_state, time_step, key, *, deterministic,
    ) -> tuple[jax.Array, jax.Array, PolicyDiagnostics]:
        action = jnp.tanh(jnp.sum(policy_state).astype(jnp.float32) * 0.01)
        if not deterministic:
            action += jax.random.uniform(key, (), minval=-0.1, maxval=0.1)
        return (
            jnp.concatenate(tuple(jnp.full(shape, action, dtype=jnp.float32) for _, shape in self.action_shapes)),
            policy_state.at[2].add(1),
            PolicyDiagnostics(jnp.empty((len(self.action_shapes), 0), dtype=jnp.float32)),
        )


def test_compact_and_full_recorders_preserve_policy_physics_and_random_keys():
    config_path = Path(__file__).resolve().parents[3] / 'conf/hems/ippo_smoke_2node.py'
    config = replace(load_config(config_path), environment=EarlyEndHEMS, action_type='continuous')
    with build_experiment(config, purpose='evaluation') as runtime:
        env = runtime.environment
        episode = runtime.episode_provider.get_episode(split='test', index=0)
        policy = EpisodeAwarePolicy(tuple((name, env.action_spaces[name].shape) for name in env.agents))
        state, time_step = env.reset_env(jax.random.PRNGKey(11), episode.step(0))
        policy_state = policy.prepare_episode(policy.initial_state(()),
            PolicyEpisodeContext(jnp.int32(0), jnp.int32(episode.metadata.source_block_id)))

        def full(previous, candidate, step, actions, telemetry):
            return candidate, step, actions, telemetry

        def compact(previous, candidate, step, actions, telemetry):
            return jnp.sum(step.costs.raw_agent) + step.costs.raw_global_extra

        def run(record):
            return jax.jit(lambda controller: scan_policy_episode(
                env, controller, state, time_step, policy_state,
                jax.random.PRNGKey(12), jax.random.PRNGKey(13), episode.profiles,
                deterministic=False, record_step=record,
            ))(policy)

        full_carry, (valid, records) = run(full)
        compact_carry, (compact_valid, costs) = run(compact)
        np.testing.assert_array_equal(valid, [True, True, False, False])
        np.testing.assert_array_equal(valid, compact_valid)
        for first, second in zip(jax.tree.leaves(full_carry), jax.tree.leaves(compact_carry), strict=True):
            np.testing.assert_array_equal(first, second)
        steps = records[1]
        np.testing.assert_allclose(np.asarray(costs)[valid],
            (np.asarray(steps.costs.raw_agent).sum(axis=-1) + np.asarray(steps.costs.raw_global_extra))[valid],
            atol=1e-6, rtol=1e-6)


def test_policy_rollout_iterator_matches_individual_replay_without_repeated_episodes():
    config_path = Path(__file__).resolve().parents[3] / "conf/hems/ippo_smoke_2node.py"
    config = replace(
        load_config(config_path), environment=EarlyEndHEMS, action_type="continuous",
    )
    requested = (1, 0, 1)
    with build_experiment(config, purpose="evaluation") as runtime:
        env = cast(EarlyEndHEMS, runtime.environment)
        policy = EpisodeAwarePolicy(tuple(
            (agent, env.action_spaces[agent].shape) for agent in env.agents
        ))
        expected = {
            index: collect_policy_rollout(
                env, policy, evaluation_seed=19, episode_index=index, deterministic=False,
            )
            for index in set(requested)
        }
        with patch.object(
            env.episode_provider, "get_episode_profiles",
            wraps=env.episode_provider.get_episode_profiles,
        ) as load_episode:
            traces = iter_policy_rollouts(
                env, policy, evaluation_seed=19, episode_indices=requested, deterministic=False,
            )
            assert load_episode.call_count == 0
            yielded_indices = []
            for trace in traces:
                yielded_indices.append(trace.episode_index)
                assert [call.args[0] for call in load_episode.call_args_list] == yielded_indices
                single = expected[trace.episode_index]
                assert single.num_steps == trace.num_steps == 2
                single_arrays = (single.actions, single.states, single.time_steps, single.telemetry)
                streamed_arrays = (trace.actions, trace.states, trace.time_steps, trace.telemetry)
                for first, second in zip(
                    jax.tree.leaves(single_arrays), jax.tree.leaves(streamed_arrays), strict=True,
                ):
                    np.testing.assert_array_equal(first, second)
            assert yielded_indices == [0, 1]
