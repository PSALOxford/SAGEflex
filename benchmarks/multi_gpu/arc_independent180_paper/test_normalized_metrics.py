"""Compare saved per-family magnitudes with the public episode evaluator."""
from contextlib import closing
from itertools import islice
import jax
import jax.numpy as jnp
import numpy as np
from sageflex.evaluation.policy import FixedPolicy, evaluate_policy
from sageflex.algorithms.api import PolicyEpisodeContext
from benchmarks.case_study_4.repeated_profiles import build_repeated_runtime
from benchmarks.case_study_4.test_repeated_profiles import single_feeder_profiles
from normalized_dispatch import compile_dispatch_rollout


def test_normalized_dispatch_matches_public_episode_metrics(single_feeder_profiles):
    _, config, provider=single_feeder_profiles
    with build_repeated_runtime(config,provider) as runtime:
        env=runtime.environment
        episode=runtime.episode_provider.get_episode(split="train",index=0)
        policy=FixedPolicy(jnp.zeros(env.num_action_components,jnp.float32),runtime.environment_metadata)
        nominal=env.initial_state_arrays(use_random_perturbation=False)
        seed=12387
        key=jax.random.PRNGKey(seed)
        environment_key,reset_key=jax.random.split(jax.random.fold_in(key,0))
        action_key=jax.random.fold_in(key,1)
        state,time_step=env.reset_env(reset_key,episode.step(0),nominal)
        rollout,_,_=compile_dispatch_rollout(env,passive_meter_profiles=True)
        recorded=jax.device_get(jax.block_until_ready(rollout(policy,episode.profiles,state,
            time_step,action_key,environment_key,PolicyEpisodeContext(jnp.int32(0),jnp.int32(episode.metadata.source_block_id)))))
        with closing(runtime.episode_provider.batches(split="train",batch_size=1,
                seed=0,shuffle=False,repeat=False)) as batches:
            public=evaluate_policy(env,policy,islice(batches,1),evaluation_seeds=(seed,),
                initial_state_arrays=nominal,constraint_mode=config.constraint_mode,
                constraint_penalties=config.constraint_penalties)
        assert np.asarray(recorded["active"]).all() and np.asarray(recorded["network_converged"]).all()
        assert recorded["cost"].dtype==np.float32
        for name in env.agent_constraint_names:
            actual=np.sum(recorded["agent_normalized_violation"][name],dtype=np.float64)
            expected=public.aggregate.agent_constraints[name].mean_episode_normalized_magnitude
            np.testing.assert_allclose(actual,expected,rtol=3e-6,atol=1e-7)
            assert int(np.sum(recorded["agent_applicable_events"][name]))==public.aggregate.agent_constraints[name].applicable_events
        for name in env.global_constraint_names:
            actual=np.sum(np.where(recorded["network_applicability"][name],
                recorded["network_normalized_violation"][name],0.0),dtype=np.float64)
            expected=public.aggregate.global_constraints[name].mean_episode_normalized_magnitude
            np.testing.assert_allclose(actual,expected,rtol=3e-6,atol=1e-7)
        np.testing.assert_allclose(np.sum(recorded["normalized_constraint_violation"],dtype=np.float64),
            public.aggregate.normalized_constraint_violation_mean,rtol=3e-6,atol=1e-7)
