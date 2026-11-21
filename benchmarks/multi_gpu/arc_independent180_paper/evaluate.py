"""Collect all31heldout dispatch days and public normalized constraint magnitudes on native GPU."""

import argparse
import faulthandler
import signal
from dataclasses import asdict, replace
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import sageflex

from sageflex.algorithm_tools.artifacts import (
    environment_metadata_document, load_policy_artifact, write_json_document,
)
from sageflex.algorithm_tools.provenance import capture_runtime_provenance, to_json_value
from sageflex.algorithm_tools.rollout import slice_episode_step
from sageflex.algorithms.api import PolicyEpisodeContext
from sageflex.viz_tools.dispatch import block_mean_heatmap
from benchmarks.case_study_4.dispatch_plots import trace_arrays
from benchmarks.case_study_4.fixed_actions import FixedPolicy
from sageflex.api import build_environment, build_episode_provider
from sageflex.algorithms.api import build_environment_metadata
from benchmarks.case_study_4.independent_feeders import IndependentFeederRuntime
from saved_training_profiles import SavedTrainingProfiles
from normalized_dispatch import compile_dispatch_rollout, DEVICE_TYPES


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent/'results/train-h100nvl94x2-b4-e16-du10-pu40-lr600-control180-load040-independent120-20261120/attempt-02'
OUTPUT = ROOT/'normalized-test31' 


def legacy_environment_document(metadata):
    """Use the exact saved policy's pre-compression public metadata encoding."""
    def specs(sequence):
        encoded={}
        documents=[]
        for spec in sequence:
            key=(tuple(spec.shape),np.dtype(spec.dtype).name)
            if key not in encoded:encoded[key]=dict(shape=list(spec.shape),dtype=key[1])
            documents.append(encoded[key])
        return documents
    return dict(environment_name=metadata.environment_name,network_name=metadata.network_name,
        agent_names=list(metadata.agent_names),observation_specs=specs(metadata.observation_specs),
        action_specs=specs(metadata.action_specs),global_observation_spec=specs([metadata.global_observation_spec])[0],
        action_type=metadata.action_type,action_cardinalities=[list(x) for x in metadata.action_cardinalities],
        agent_constraint_names=list(metadata.agent_constraint_names),global_constraint_names=list(metadata.global_constraint_names))


@jax.jit
def advance_episode_keys(action_key, environment_key):
    """Advance the same retained keys as the public evaluator's96active steps."""
    def step(keys, unused):
        return tuple(jax.random.split(key)[0] for key in keys), None
    return jax.lax.scan(step, (action_key, environment_key), None, length=96)[0]


def main():
    global SOURCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-day',type=int,required=True)
    parser.add_argument('--last-day',type=int,required=True)
    parser.add_argument('--worker',required=True)
    parser.add_argument('--run',type=Path,default=SOURCE)
    args = parser.parse_args()
    SOURCE=args.run.resolve()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    state_dir = OUTPUT/'workers'/args.worker
    state_dir.mkdir(parents=True,exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stack_file=(state_dir/'python-stack.log').open('a')
    faulthandler.register(signal.SIGUSR1,file=stack_file,all_threads=False)
    started = time.perf_counter()
    workflow = dict(phase='configuration', pid=os.getpid(), completed_days=0, requested_days=args.last_day-args.first_day+1,
        first_day=args.first_day,last_day=args.last_day,cpu_affinity=sorted(os.sched_getaffinity(0)),
        backend='gpu', linear_solver='native_lu', original_linear_solver='spineax_cudss',
        scope='Native GPU fullnetwork heldout evaluation with public per-family normalized magnitudes; exact savedtraining preprocessing and compact displayrecords.',
        source_run=str(SOURCE), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    def save():
        write_json_document(state_dir/'workflow.json', workflow)
    save()
    assert jax.default_backend() == 'gpu' and jax.config.x64_enabled
    config = sageflex.load_config(SOURCE/'config.py')
    base_config = sageflex.load_config(SOURCE/'base-config.py')
    configs = []
    for original in (base_config, config):
        parameters = original.environment_options['environment_parameters']
        cpu_parameters = replace(parameters, distribution_linear_solver='native_lu')
        before, after = asdict(parameters), asdict(cpu_parameters)
        assert {name for name in before if before[name] != after[name]} == {'distribution_linear_solver'}
        configs.append(replace(original, environment_options={
            **original.environment_options, 'environment_parameters':cpu_parameters}))
    base_config, config = configs
    workflow.update(phase='construction', evaluation_seed=config.evaluation_seed,
        runtime=capture_runtime_provenance(), solver_only_override_verified=True)
    save()
    base_provider = build_episode_provider(base_config,purpose='evaluation',config_path=SOURCE/'base-config.py')
    provider=SavedTrainingProfiles(config,base_provider,SOURCE)
    environment=build_environment(config,data_split='test',episode_provider=provider)
    with IndependentFeederRuntime(environment,provider,build_environment_metadata(environment)) as runtime:
        env, provider = runtime.environment, runtime.episode_provider
        assert env.num_agents == env.num_devices == 1020000
        assert len(env.network.feeder.pf_model.case['node_names']) == 1024206
        assert list(map(int, provider.get_split_episode_ids('test'))) == list(range(365,396))
        with np.load(SOURCE/'normalization.npz', allow_pickle=False) as saved:
            statistics = provider.get_normalization_stats('train')
            assert set(statistics) == set(saved.files)
            for name in saved.files: np.testing.assert_array_equal(statistics[name], saved[name])
        training = json.loads((SOURCE/'million.json').read_text())
        assert provider.dataset_identity.content_sha256 == training['dataset']['content_sha256']
        assert provider.metadata['effective_profile_plan']['sha256'] == training['profile_mapping_sha256']
        metadata = legacy_environment_document(runtime.environment_metadata)
        stored = load_policy_artifact(SOURCE/'final-policy.msgpack', expected_algorithm=config.algorithm.name,
            expected_environment_metadata=metadata, decode_policy_config=config.algorithm.decode_policy_config)
        policy_sha256 = stored.artifact_sha256
        assert policy_sha256 == hashlib.sha256((SOURCE/'final-policy.msgpack').read_bytes()).hexdigest()
        learned = config.algorithm.load_policy(stored.policy, runtime.environment_metadata)
        policies = {'Naive':FixedPolicy(jnp.zeros(env.num_action_components,jnp.float32),runtime.environment_metadata),
                    'GradMAP':learned}
        del stored, metadata
        counts = [len(env.device_indices_by_type[name]) for name in DEVICE_TYPES]
        types = np.asarray([env.device_types_list[index] for index in env.controllable_indices_list])
        display_order = np.concatenate([np.flatnonzero(types == name) for name in DEVICE_TYPES]).astype(np.int32)
        np.save(state_dir/'control-display-order.npy', display_order)
        rollout, representatives, bins = compile_dispatch_rollout(env, passive_meter_profiles=True)
        nominal = env.initial_state_arrays(use_random_perturbation=False)
        key = jax.random.PRNGKey(config.evaluation_seed)
        environment_key, action_key = jax.random.fold_in(key,0), jax.random.fold_in(key,1)
        workflow.update(phase='dispatch', construction_seconds=time.perf_counter()-started,
            normalization_exactly_matches_training=True, agents=env.num_agents, nodes=1024206,
            policy_sha256=policy_sha256)
        save()
        # Skip only independent evaluation keys; no physical state crosses days.
        for _ in range(args.first_day):
            environment_key,_ = jax.random.split(environment_key)
            action_key,environment_key = advance_episode_keys(action_key,environment_key)
        for day in range(args.first_day,args.last_day+1):
            episode = provider.get_episode(split='test', index=day)
            assert episode.metadata.source_block_id == 365+day
            directory = OUTPUT/f'day-{day:02d}-source-{365+day}'
            directory.mkdir()
            environment_key, reset_key = jax.random.split(environment_key)
            methods = {}
            for method, policy in policies.items():
                workflow.update(current_day_index=day, current_method=method)
                save()
                folder = directory/method.lower(); folder.mkdir()
                state, time_step = env.reset_env(reset_key, slice_episode_step(episode.profiles,0), nominal)
                begin = time.perf_counter()
                records = jax.block_until_ready(rollout(policy,episode.profiles,state,time_step,action_key,
                    environment_key,PolicyEpisodeContext(jnp.int32(day),jnp.int32(365+day))))
                host = jax.device_get(records)
                assert np.asarray(host['active']).all() and np.asarray(host['network_converged']).all()
                heatmap=np.asarray(host.pop('control_power_heatmap')).T
                assert np.isfinite(heatmap).all()
                np.savez_compressed(folder/'heatmap.npz',power_fraction=heatmap,bin_counts=bins)
                write_json_document(folder/'timeseries.json',to_json_value(host))
                methods[method] = dict(steps=96,economic_cost=float(np.sum(host['cost'],dtype=np.float64)),
                    network_failures=0, network_violation_steps={name:int(np.count_nonzero(np.asarray(values)>1e-8))
                        for name,values in host['network_raw_violation'].items()},
                    seconds_including_compile=time.perf_counter()-begin,
                    source_sha256={name:hashlib.file_digest((folder/name).open('rb'),'sha256').hexdigest()
                        for name in ('timeseries.json','heatmap.npz')})
                print(json.dumps(dict(day=day,method=method,**methods[method])),flush=True)
                del records,host,state,time_step
                gc.collect()
            report = dict(phase='complete',agents=env.num_agents,global_batch=1,
                dataset=to_json_value(asdict(provider.dataset_identity)),episode=to_json_value(asdict(episode.metadata)),
                day_index=day,acquisition_worker=args.worker,acquisition_source_sha256=workflow['script_sha256'],evaluation_seed=config.evaluation_seed,policy_sha256=workflow['policy_sha256'],
                control_counts=counts,device_types=DEVICE_TYPES,methods=methods,
                voltage_limits_pu=[float(env.network.feeder.v_min),float(env.network.feeder.v_max)],
                runtime=workflow['runtime'],linear_solver='native_lu',
                heatmap_scope='Fullpopulation physical execution; deterministic typewise blockmeans for display only.',
                voltage_display_scope='Exclude shared HVnodes only from displayed extrema, not physical constraints.',
                reset_key=np.asarray(reset_key).tolist(),initial_action_key=np.asarray(action_key).tolist(),
                initial_environment_key=np.asarray(environment_key).tolist(),
                representative_device_indices={name:np.asarray(indices).tolist() for name,indices in representatives.items()})
            write_json_document(directory/'result.json',report)
            action_key,environment_key=advance_episode_keys(action_key,environment_key)
            workflow.update(completed_days=day-args.first_day+1,total_seconds=time.perf_counter()-started)
            save()
        workflow.update(phase='complete',completed_days=args.last_day-args.first_day+1,total_seconds=time.perf_counter()-started)
        save()


if __name__ == '__main__':
    main()
