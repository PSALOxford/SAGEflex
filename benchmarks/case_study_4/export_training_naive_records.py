"""Export small training-baseline and dispatch records without full power matrices."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from benchmarks.case_study_4.dispatch_plots import trace_arrays


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export_records(job, output):
    output.mkdir(parents=True)
    plan = json.loads((job/'plan.json').read_text())
    training = Path(plan['training_directory'])
    original_root = training.parents[1]
    dispatch = json.loads((job/'run/dispatch/result.json').read_text())
    naive = json.loads((job/'run/result.json').read_text())
    assert naive['phase'] == dispatch['phase'] == 'complete'
    copies = {
        'training-naive/result.json':'run/result.json',
        'training-naive/episodes.jsonl':'run/episodes.jsonl',
        'workflow.json':'run/workflow.json',
        'hardware.json':'hardware.json', 'launch-plan.json':'plan.json',
        'launch.json':'launch.json', 'launch.sh':'launch.sh',
        'derived/training.json':'figures/gradmap-training.json',
        'derived/test-comparison.json':'figures/final-test-comparison.json',
        'dispatch/result.json':'run/dispatch/result.json',
    }
    for method in ('naive','gradmap'):
        for filename in ('timeseries.json','heatmap.npz'):
            copies[f'dispatch/{method}/{filename}']=f'run/dispatch/{method}/{filename}'
    for target, source in copies.items():
        path = output/target
        path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(job/source,path)

    trace = json.loads((output/'derived/training.json').read_text())
    with (output/'training.csv').open('w',newline='') as stream:
        columns=('update','source_block_id','committed_environment_steps',
            'cumulative_learner_update_seconds','training_cost_gbp','naive_cost_gbp',
            'cost_difference_gbp',
            'normalized_constraint_violation','voltage_constraint_violation')
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for index,update in enumerate(trace['update']):
            source_id,=trace['source_block_ids'][index]
            writer.writerow(dict(update=update,source_block_id=source_id,
                committed_environment_steps=trace['committed_environment_steps'][index],
                cumulative_learner_update_seconds=trace['cumulative_update_seconds'][index],
                training_cost_gbp=trace['training_cost'][index],
                naive_cost_gbp=trace['naive_training_cost'][index],
                cost_difference_gbp=trace['cost_difference'][index],
                normalized_constraint_violation=trace['normalized_constraint_violation'][index],
                voltage_constraint_violation=trace['voltage_constraint_violation'][index]))

    comparison=json.loads((output/'derived/test-comparison.json').read_text())
    with (output/'test-days.csv').open('w',newline='') as stream:
        columns=('source_block_id','naive_cost_gbp','gradmap_cost_gbp','cost_reduction_gbp',
                 'naive_normalized_violation','gradmap_normalized_violation',
                 'normalized_violation_reduction')
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for learned,baseline in zip(comparison['episodes']['GradMAP'],comparison['episodes']['Fixed'],strict=True):
            assert learned['source_block_id']==baseline['source_block_id']
            writer.writerow(dict(source_block_id=learned['source_block_id'],
                naive_cost_gbp=baseline['economic_cost'],gradmap_cost_gbp=learned['economic_cost'],
                cost_reduction_gbp=baseline['economic_cost']-learned['economic_cost'],
                naive_normalized_violation=baseline['normalized_constraint_violation'],
                gradmap_normalized_violation=learned['normalized_constraint_violation'],
                normalized_violation_reduction=baseline['normalized_constraint_violation']
                    -learned['normalized_constraint_violation']))

    replay={}
    excluded=[]
    for method,old in (
        ('Naive',original_root/'fixed-baseline/run/fixed/final-test.json'),
        ('GradMAP',training/'final-test.json'),
    ):
        source=json.loads(old.read_text())['evaluation']['per_seed'][0]['episodes'][0]
        series=trace_arrays(json.loads((job/f'run/dispatch/{method.lower()}/timeseries.json').read_text()))
        replay[method]=dict(
            original_first_test_day_sha256=file_sha256(old),
            source_block_id=source['source_block_id'],
            original_economic_cost=source['economic_cost'],
            replay_economic_cost=dispatch['methods'][method]['economic_cost'],
            replay_minus_original_cost_gbp=dispatch['methods'][method]['economic_cost']-source['economic_cost'],
            raw_constraint_events={name:dict(
                original=source['agent_constraints'][name]['violation_events'],
                applicable_events=source['agent_constraints'][name]['applicable_events'],
                replay=int(np.sum(events,dtype=np.int64)),
                replay_minus_original=int(np.sum(events,dtype=np.int64))
                    -source['agent_constraints'][name]['violation_events'])
                for name,events in series['raw_constraint_events'].items()},
            global_constraint_events={name:dict(
                original=source['global_constraints'][name]['violation_events'],
                applicable_events=source['global_constraints'][name]['applicable_events'],
                replay=events,
                replay_minus_original=events-source['global_constraints'][name]['violation_events'])
                for name,events in dispatch['methods'][method]['network_violation_steps'].items()})
        matrix=job/f'run/dispatch/{method.lower()}/control-net-power-fraction.npy'
        mapped=np.load(matrix,mmap_mode='r')
        excluded.append(dict(method=method,path=str(matrix),bytes=matrix.stat().st_size,
            shape=list(mapped.shape),dtype=str(mapped.dtype),
            sha256=dispatch['methods'][method]['source_sha256'][matrix.name]))
        with (output/f'dispatch/{method.lower()}/timeseries.csv').open('w',newline='') as stream:
            columns=['step','hour_end','cost_gbp','substation_power_kW','battery_soc_mean',
                'battery_soc_min','battery_soc_max','temperature_mean','temperature_min',
                'temperature_max','generator_fraction_mean','network_converged','network_residual']
            columns += [f'voltage_{bound}_{phase}_pu' for bound in ('min','max') for phase in ('A','B','C')]
            columns += [f'{name}_net_power_kW' for name in series['fleet_net_power_kW']]
            columns += [f'raw_{name}_events' for name in series['raw_constraint_events']]
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            for index,cost in enumerate(series['cost']):
                row=dict(step=index,hour_end=(index+1)*.25,cost_gbp=cost)
                for name in ('substation_power_kW','battery_soc_mean','battery_soc_min',
                    'battery_soc_max','temperature_mean','temperature_min','temperature_max',
                    'generator_fraction_mean','network_converged','network_residual'):
                    row[name]=series[name][index]
                for bound in ('min','max'):
                    for phase,column in zip(('A','B','C'),series[f'phase_voltage_{bound}'][index]):
                        row[f'voltage_{bound}_{phase}_pu']=column
                row.update({f'{name}_net_power_kW':values[index]
                    for name,values in series['fleet_net_power_kW'].items()})
                row.update({f'raw_{name}_events':values[index]
                    for name,values in series['raw_constraint_events'].items()})
                writer.writerow({name:value.item() if isinstance(value,np.generic) else value
                                 for name,value in row.items()})
    (output/'replay-comparison.json').write_text(json.dumps(dict(
        scope='Additional visualization replay. Its small cost and raw-constraint-event differences do not replace the authoritative original31-day evaluation. No numerical cause has been independently established.',
        methods=replay),indent=2)+'\n')
    sources=dict(original_archive_sha256=plan['source_archive_sha256'],
        original_overlay_sha256=plan['original_overlay_sha256'],
        added_runtime_helpers={name:file_sha256(job/f'source/benchmarks/case_study_4/{name}')
                               for name in ('train_naive.py','dispatch.py')},
        derivation_helpers={str(path):file_sha256(path) for path in (
            Path(__file__),Path(__file__).with_name('plots.py'),
            Path(__file__).with_name('dispatch_plots.py'))},
        excluded_large_arrays=excluded,
        scope='Original measured arrays remain in ignored results; these records contain scalar series and fixed display bins only.')
    (output/'source-manifest.json').write_text(json.dumps(sources,indent=2)+'\n')
    manifest={str(path.relative_to(output)):dict(bytes=path.stat().st_size,sha256=file_sha256(path))
              for path in sorted(output.rglob('*')) if path.is_file()}
    (output/'MANIFEST.json').write_text(json.dumps(dict(files=manifest),indent=2)+'\n')
    return dict(payload_files=len(manifest),payload_bytes=sum(row['bytes'] for row in manifest.values()),
        manifest_sha256=file_sha256(output/'MANIFEST.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(export_records(args.job,args.output)))


if __name__=='__main__':
    main()
