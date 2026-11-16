"""Validate a repeated stressed feeder and retain it for complete GradMAP learning."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import jax
import numpy as np
import sageflex

from benchmarks.case_study_4.fixed_actions import evaluate_fixed_actions
from benchmarks.case_study_4.learning import train_and_test
from benchmarks.case_study_4.paired_training import measure_paired_training
from benchmarks.case_study_4.repeated_profiles import build_repeated_runtime
from benchmarks.case_study_4.single_device_run import naive_training_day
from benchmarks.case_study_4.dispatch import evaluate_dispatch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--feeders',type=int,default=120)
    parser.add_argument('--batch',type=int,default=1)
    parser.add_argument('--dual-updates',type=int,default=37,
        help='37 cycles at B=1 cover all365training days before final testing.')
    parser.add_argument('--physical-check-only',action='store_true')
    args=parser.parse_args()
    output=args.output.absolute();output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    config_path=output/'config.py'
    config_path.write_text('from benchmarks.case_study_4.single_device import single_device_config\n'
        f'config=single_device_config(feeders={args.feeders},batch={args.batch},dual_updates={args.dual_updates},runs_directory={str(output/"unused-runner")!r})\n')
    base_path=output/'base-config.py'
    base_path.write_text('from benchmarks.case_study_4.single_device import single_device_config\n'
        f'config=single_device_config(feeders=1,batch=1,runs_directory={str(output/"unused-base-runner")!r})\n')
    config=sageflex.load_config(config_path);base_config=sageflex.load_config(base_path)
    plan=dict(phase='construction',started_utc=datetime.now(timezone.utc).isoformat(),
        feeders=args.feeders,agents=8500*args.feeders,physical_devices=8500*args.feeders,
        agents_per_feeder=8500,global_batch=args.batch,capacity_scale=.012*100000/8500,
        fresh_update_budget=args.dual_updates*10, proximal_updates_per_fresh=80,
        training_coverage_scope=f'{args.dual_updates*10*args.batch} complete training episodes from the365-day pool in repeated seed4242 order; actual source IDs verify coverage. The single-feeder validation retains its original200/B5budget.',
        voltage_observation_scale_pu=.05,physical_voltage_limits_pu=[.9,1.1],
        source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('single_device.py','repeated_profiles.py','repeated_device_run.py',
                         'learning.py','paired_training.py','train_naive.py','dispatch.py')},
        stress_training_day=120, scope='Repeat the verified single-feeder device and household mapping; all agents execute together in one connected PF, without agent chunks or environment microbatches.')
    workflow=output/'workflow.json'
    def save(): workflow.write_text(json.dumps(plan,indent=2)+'\n')
    save()
    # The repeated runtime takes ownership of this provider. The base physical
    # environment is retained only for the declared same-hardware comparison.
    base_runtime=sageflex.build_experiment(base_config,purpose='evaluation',config_path=base_path)
    print('Single-feeder reference constructed',flush=True)
    with build_repeated_runtime(config,base_runtime.episode_provider) as runtime:
        env=runtime.environment
        assert env.num_agents==env.num_devices==env.num_controllable_devices==8500*args.feeders
        plan.update(phase='physical_check',construction_seconds=time.perf_counter()-started,
            network_nodes=len(env.network.feeder.pf_model.case['node_names']),
            network_buses=len(env.network.feeder.pf_model.case['bus_names']))
        runtime.episode_provider.write_metadata(output/'profiles')
        save();print('Repeated environment constructed',flush=True)
        episode=runtime.episode_provider.get_episode(split='train',index=120)
        reference=naive_training_day(base_runtime.environment,episode.profiles)
        repeated=naive_training_day(env,episode.profiles)
        np.savez_compressed(output/'single-feeder-stress.npz',**reference)
        np.savez_compressed(output/'repeated-feeder-stress.npz',**repeated)
        voltage_error=max(float(np.max(np.abs(repeated[name]-reference[name])))
                          for name in ('voltage_min','voltage_max'))
        cost_error=float(np.max(np.abs(repeated['cost']/args.feeders-reference['cost'])))
        comparison=dict(phase='complete',agents=env.num_agents,physical_devices=env.num_devices,
            all_single_and_repeated_steps_converged=bool(np.all(reference['converged']) and np.all(repeated['converged'])),
            voltage_range_max_abs_difference_pu=voltage_error,
            cost_max_per_step_difference_per_feeder_gbp=cost_error,
            single_voltage_violating_steps=int(np.count_nonzero(reference['voltage_violation']>1e-8)),
            repeated_voltage_violating_steps=int(np.count_nonzero(repeated['voltage_violation']>1e-8)),
            single_max_voltage_pu=float(np.max(reference['voltage_max'])),
            repeated_max_voltage_pu=float(np.max(repeated['voltage_max'])),
            voltage_comparison_tolerance_pu=2e-6,
            tolerance_source='Existing public IEEE8500 multi-feeder numerical regression.',
            cost_scope='Raw full-fleet float32 reductions can differ; currency difference is retained without rounding repair.')
        (output/'physical-comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
        print(json.dumps(comparison),flush=True)
        assert comparison['all_single_and_repeated_steps_converged']
        assert voltage_error <= 2e-6
        if not args.physical_check_only:
            plan['phase']='gradmap_training';save()
            train_and_test(config,runtime,output/'gradmap',
                construction_seconds=plan['construction_seconds'])
            plan['phase']='naive_final_test';save()
            (output/'naive').mkdir()
            evaluate_fixed_actions(config,runtime,output/'naive',pilot=False)
            plan['phase']='paired_training_naive';save()
            (output/'paired-naive').mkdir()
            measure_paired_training(config,runtime,output/'gradmap',output/'paired-naive')
            plan['phase']='training_day_dispatch';save()
            evaluate_dispatch(runtime,config,output/'gradmap/final-policy.msgpack',
                output/'dispatch',split='train',day_index=120,passive_meter_profiles=True)
    plan.update(phase='complete',total_seconds=time.perf_counter()-started);save()


if __name__=='__main__':
    main()
