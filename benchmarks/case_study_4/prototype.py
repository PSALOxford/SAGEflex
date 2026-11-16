"""Run a complete-update capacity pilot or a saved CS4 training experiment."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import resource
import time

import jax
import jax.numpy as jnp
import numpy as np
import sageflex

from sageflex.algorithm_tools.provenance import capture_runtime_provenance, dataset_provenance, to_json_value
from sageflex.evaluation.policy import evaluate_policy


def write_report(path, report):
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def construction_probe(config,config_path,output):
    start = time.perf_counter()
    report = {'phase':'environment_construction','scope':'Host/environment construction only; no learner update or capacity claim.',
              'started_utc':datetime.now(timezone.utc).isoformat()}
    write_report(output/'result.json',report)
    with sageflex.build_experiment(config,purpose='training',config_path=config_path) as runtime:
        environment = runtime.environment
        model = environment.network.feeder.pf_model
        report.update(phase='complete',construction_seconds=time.perf_counter()-start,
            agents=len(environment.agents),physical_devices=environment.num_devices,
            buses=len(model.bus_df),conductor_nodes=len(model.case['node_names']),
            dataset=asdict(runtime.episode_provider.dataset_identity),
            split_episode_ids={name:list(ids) for name,ids in runtime.episode_provider.splits.items()},
            host_lifetime_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            runtime=capture_runtime_provenance())
    write_report(output/'result.json',report)
    print(json.dumps({key:report[key] for key in ('phase','construction_seconds','agents',
        'physical_devices','buses','conductor_nodes','host_lifetime_peak_RSS_bytes')}))


def capacity_pilot(config, config_path, output, updates):
    start = time.perf_counter();report_path = output/'result.json'
    report = {'phase':'construction', 'scope':'Capacity only; repeated nominal profile batch, sequential full learner states.',
              'started_utc':datetime.now(timezone.utc).isoformat(),
              'config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
              'runtime':capture_runtime_provenance()}
    write_report(report_path,report)
    with sageflex.build_experiment(config,purpose='training',config_path=config_path) as runtime:
        learner = runtime.learner
        iterator = runtime.episode_provider.batches(split='train',batch_size=config.num_parallel_envs,
            seed=config.training_episode_order_seed,shuffle=False,repeat=False)
        batch = next(iterator).profiles;iterator.close()
        state = learner.initialize(jax.random.PRNGKey(config.seed))
        jax.block_until_ready((state,batch))
        initial_params = state.params
        report.update(phase='compilation', construction_seconds=time.perf_counter()-start,
            dataset=to_json_value(asdict(dataset_provenance(runtime.episode_provider))),
            agents=len(runtime.environment.agents),
            parameter_count=sum(leaf.size for leaf in jax.tree.leaves(state.params)),
            parameter_sets=sum(jax.tree.leaves(parameters)[0].shape[0] for parameters in state.params.values()),
            memory_after_construction=[device.memory_stats() for device in jax.local_devices()])
        model = runtime.environment.network.feeder.pf_model
        report['network_dimensions'] = {'buses':len(model.bus_df), 'conductor_nodes':len(model.case['node_names'])}
        write_report(report_path,report)
        compile_start = time.perf_counter()
        executable = jax.jit(learner.update).lower(state,batch).compile()
        analysis = executable.memory_analysis()
        report.update(phase='execution',compile_seconds=time.perf_counter()-compile_start,
            compiler_memory={name:getattr(analysis,name) for name in
                ('argument_size_in_bytes','output_size_in_bytes','temp_size_in_bytes','alias_size_in_bytes')})
        write_report(report_path,report)
        execute_start = time.perf_counter();jax.block_until_ready(executable(state,batch))
        report['first_execute_seconds'] = time.perf_counter()-execute_start
        report['update_seconds'] = [];report['metrics'] = []
        for update in range(updates):
            previous_update_count = int(state.update_count)
            previous_rng = np.asarray(jax.random.key_data(state.rng))
            execute_start = time.perf_counter()
            state,metrics = jax.block_until_ready(executable(state,batch))
            report['update_seconds'].append(time.perf_counter()-execute_start)
            numbers = np.asarray(metrics.metric_values)
            report['metrics'].append(dict(zip(learner.metric_names,
                [float(number) if np.isfinite(number) else str(number) for number in numbers],strict=True)))
            report['completed_updates'] = update+1
            assert int(state.update_count) == previous_update_count+1
            assert not np.array_equal(previous_rng,np.asarray(jax.random.key_data(state.rng)))
            report['learner_update_count'] = int(state.update_count)
            write_report(report_path,report)
        report['median_update_seconds'] = float(np.median(report['update_seconds']))
        report['parameters_finite'] = all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(state.params))
        report['complete_training_state_finite'] = all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(state))
        report['maximum_parameter_change'] = max(float(jnp.max(jnp.abs(after-before)))
            for after,before in zip(jax.tree.leaves(state.params),jax.tree.leaves(initial_params),strict=True))
        report['memory_after_updates'] = [device.memory_stats() for device in jax.local_devices()]
        checkpoint = learner.serialize_state(state)
        (output/'pilot-state.msgpack').write_bytes(checkpoint)
        report['checkpoint_sha256'] = hashlib.sha256(checkpoint).hexdigest()
        restored = learner.restore_state(state,(output/'pilot-state.msgpack').read_bytes())
        for before,after in zip(jax.tree.leaves(state),jax.tree.leaves(restored),strict=True):
            np.testing.assert_array_equal(np.asarray(before),np.asarray(after))
        policy = learner.build_policy(restored)
        report['checkpoint_roundtrip_equal'] = True
        report['phase'] = 'evaluation';write_report(report_path,report)
    # Drop training executables before constructing an independent evaluation environment.
    del runtime,learner,executable,state,initial_params,batch,restored,checkpoint
    jax.clear_caches();gc.collect()
    with sageflex.build_experiment(config,purpose='evaluation',config_path=config_path) as evaluation_runtime:
        provider = evaluation_runtime.episode_provider
        episodes = [provider.contiguous(split='test',start=0,count=1)]
        evaluation = evaluate_policy(evaluation_runtime.environment,policy,episodes,
            evaluation_seeds=(config.evaluation_seed,), mode='independent',
            constraint_mode=config.constraint_mode,constraint_penalties=config.constraint_penalties)
        report['evaluation'] = to_json_value(asdict(evaluation))
    report['learning_signal_valid'] = (config.algorithm_name == 'gradmap'
        and report['complete_training_state_finite']
        and report['maximum_parameter_change'] > 0
        and all(metrics['rejected_environment_gradient_fraction'] == 0
                and metrics['invalid_environment_gradient_fraction'] == 0
                for metrics in report['metrics'])
        and all(solver.failure_count == 0 for solver in evaluation.aggregate.solvers.values()))
    report['capacity_promotion_ready'] = False
    report['promotion_scope'] = 'Full training-step counts, real GPU capacity and multiGPU equivalence are still separate required gates.'
    report.update(phase='complete',total_workflow_seconds=time.perf_counter()-start,
        host_lifetime_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        completed_utc=datetime.now(timezone.utc).isoformat())
    write_report(report_path,report)
    print(json.dumps({key:report[key] for key in ('phase','completed_updates','median_update_seconds',
        'parameter_count','parameter_sets','parameters_finite','maximum_parameter_change','checkpoint_roundtrip_equal')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--construction-only',action='store_true')
    parser.add_argument('--agents',type=int,default=1000000)
    parser.add_argument('--feeders',type=int,default=120)
    parser.add_argument('--stress-ratio',type=float,default=1.)
    parser.add_argument('--method',choices=('gradmap','ippo'),default='gradmap')
    parser.add_argument('--batch',type=int,default=96)
    parser.add_argument('--steps',type=int,default=96)
    parser.add_argument('--updates',type=int,default=200)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--learning-rate',type=float,default=5e-4)
    parser.add_argument('--training-device-ids',nargs='+',type=int)
    parser.add_argument('--solver',default='spineax_cudss')
    parser.add_argument('--data-path',required=True)
    parser.add_argument('--demand-encoding-scale',type=float,required=True)
    parser.add_argument('--solar-encoding-scale',type=float,required=True)
    parser.add_argument('--host-memory-budget-gib',type=float)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args();args.output=args.output.absolute();args.output.mkdir(parents=True)
    if args.host_memory_budget_gib is not None:
        limit = int(args.host_memory_budget_gib*1024**3)
        resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
    options = {name:getattr(args,name) for name in ('agents','feeders','stress_ratio','method',
        'batch','steps','updates','seed','learning_rate','solver','data_path',
        'demand_encoding_scale','solar_encoding_scale')}
    options['training_device_ids'] = tuple(args.training_device_ids) if args.training_device_ids else None
    if not args.pilot and not args.construction_only and args.training_device_ids is None:
        options['training_device_ids'] = tuple(range(8))
    options['runs_directory'] = str(args.output/'runs')
    config_path = args.output/'config.py'
    config_path.write_text('from benchmarks.case_study_4.configuration import million_config\n\n'
                          'config = million_config(**'+repr(options)+')\n')
    configuration_start = time.perf_counter()
    write_report(args.output/'result.json',{'phase':'configuration',
        'arguments':vars(args)|{'output':str(args.output)},
        'started_utc':datetime.now(timezone.utc).isoformat()})
    config = sageflex.load_config(config_path)
    (args.output/'configuration.json').write_text(json.dumps({
        'configuration_seconds':time.perf_counter()-configuration_start,
        'host_memory_budget_gib':args.host_memory_budget_gib},indent=2)+'\n')
    if args.construction_only:
        construction_probe(config,config_path,args.output)
    elif args.pilot:
        capacity_pilot(config,config_path,args.output,args.updates)
    else:
        start = time.perf_counter()
        result_path = args.output/'result.json'
        report = {'phase':'training','started_utc':datetime.now(timezone.utc).isoformat()}
        write_report(result_path,report)
        training = sageflex.train(config,config_path=str(config_path))
        report.update(phase='evaluation',completed_updates=training.completed_updates,
                      run_directory=str(training.run_directory),train_workflow_seconds=time.perf_counter()-start)
        write_report(result_path,report)
        sageflex.evaluate(training.run_directory,evaluation_seeds=(config.evaluation_seed,),mode='independent')
        report.update(phase='complete',total_workflow_seconds=time.perf_counter()-start,
                      completed_utc=datetime.now(timezone.utc).isoformat())
        write_report(result_path,report)


if __name__ == '__main__':
    main()
