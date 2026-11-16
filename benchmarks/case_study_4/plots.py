"""Plot completed large-scale training and held-out evaluation records."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def training_records(directory, *, steps_per_update=96, naive_training_directory=None):
    """Keep the synchronized-update clock distinct from full workflow time."""
    report=json.loads((directory/'result.json').read_text())
    assert report['phase']=='complete'
    rows=[json.loads(line) for line in (directory/'metrics.jsonl').read_text().splitlines()]
    names=report['metric_names']
    update=np.asarray([row['update'] for row in rows])
    values=np.asarray([row['metric_values'] for row in rows])
    seconds=np.asarray([row['seconds'] for row in rows])
    test=json.loads((directory/'final-test.json').read_text())
    assert test['policy_sha256']==report['final_policy_sha256']
    records = dict(phase=report['phase'],agents=report['agents'],global_batch=report['global_batch'],
        committed_updates=report['completed_updates'],adam_steps=report['adam_steps'],
        update=update.tolist(),
        committed_environment_steps=(update*steps_per_update*report['global_batch']).tolist(),
        update_seconds=seconds.tolist(),cumulative_update_seconds=np.cumsum(seconds).tolist(),
        training_cost=values[:,names.index('cost')].tolist(),
        normalized_constraint_violation=values[:,names.index('normalized_constraint_violation_mean')].tolist(),
        voltage_constraint_violation=values[:,names.index('vio_voltage')].tolist(),
        source_block_ids=[row['source_block_ids'] for row in rows],
        clock_scope='Synchronized learner.update calls only; excludes data iteration, logging, initialization, the separately discarded compile/warm-up window, saving and testing.',
        method_workflow_seconds=report['total_workflow_seconds'],
        construction_seconds=report['construction_seconds'],
        method_workflow_scope='This method initialization, compile/warm-up, training, saving, reload and final test. Environment construction is separate.',
        final_test=test['evaluation']['aggregate'],
        source_sha256={name:hashlib.sha256((directory/name).read_bytes()).hexdigest()
                       for name in ('result.json','metrics.jsonl','final-test.json')})
    if naive_training_directory is not None:
        naive_training_directory = Path(naive_training_directory)
        baseline_report = json.loads((naive_training_directory/'result.json').read_text())
        assert baseline_report['phase'] == 'complete'
        paired_batch = baseline_report.get('format') == 'cs4-paired-training-v1'
        baseline_file = 'updates.jsonl' if paired_batch else 'episodes.jsonl'
        baseline_rows = [json.loads(line) for line in
                         (naive_training_directory/baseline_file).read_text().splitlines()]
        if paired_batch:
            baseline = {(row['update'], tuple(row['source_block_ids'])):row['naive_cost']
                        for row in baseline_rows}
            naive_cost = [baseline[(row['update'], tuple(row['source_block_ids']))] for row in rows]
        else:
            baseline = {(row['update'], row['source_block_id']):row['naive_cost']
                        for row in baseline_rows}
            naive_cost = []
            for row in rows:
                source_id, = row['source_block_ids']
                naive_cost.append(baseline[(row['update'], source_id)])
        records['naive_training_cost'] = naive_cost
        records['cost_difference'] = (
            np.asarray(records['training_cost'])-np.asarray(naive_cost)).tolist()
        records['cost_difference_scope'] = (
            'GradMAP training cost minus same-training-day naive cost, in GBP/day. '
            'Lower values are better; negative values mean lower GradMAP cost. '
            'No normalization, absolute value or clipping is applied. '
            'Naive controls replay the original GradMAP reset and step keys. '
            'The paired-batch format uses its saved float32 JAX mean over the complete batch. '
            'No held-out baseline or test-set mean is used.')
        records['naive_training_source_sha256'] = {
            name:hashlib.sha256((naive_training_directory/name).read_bytes()).hexdigest()
            for name in (('result.json','episodes.jsonl','updates.jsonl') if paired_batch
                         else ('result.json','episodes.jsonl'))}
    return records


def plot_training(records, output, *, constraint_metric='aggregate'):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from benchmarks.case_study_1.jit_plots import STYLE, save_figure

    with plt.rc_context(STYLE):
        figure,axes=plt.subplots(2,1,figsize=(5.5,3.5),sharex=True,layout='constrained')
        clock=np.asarray(records['committed_environment_steps'])
        voltage_only = constraint_metric == 'voltage'
        constraint = 'voltage_constraint_violation' if voltage_only else 'normalized_constraint_violation'
        metrics=(np.asarray(records['cost_difference']),np.asarray(records[constraint]))
        for row,metric in enumerate(metrics):
            trailing=np.convolve(metric,np.ones(10)/10,mode='valid')
            axis=axes[row]
            axis.plot(clock,metric,color='#448779',alpha=.25,linewidth=.45)
            axis.plot(clock[9:],trailing,color='#448779',linewidth=1.)
            if row == 0:
                axis.axhline(0, color='.55', linestyle=':', linewidth=.6)
            elif not voltage_only:
                axis.plot(clock, records['voltage_constraint_violation'],
                          color='#b18462', linestyle='--', linewidth=.8)
            axis.text(0.,1.03,f'({chr(97+row)})',transform=axis.transAxes,fontweight='bold')
            if row==1:
                axis.set_xlabel('Committed env steps')
            axis.set_ylabel(('Cost difference to naive\n(GBP/day)' if voltage_only else
                             'Cost difference to naive (GBP/day)') if row==0 else
                            'Voltage constraint violation\n(normalized)' if voltage_only else
                            'Normalized constraint violation')
            axis.tick_params(axis='y',labelleft=True)
            axis.ticklabel_format(style='plain',useOffset=False,axis='both')
        handles=[Line2D([],[],color='#448779',alpha=alpha,linewidth=width,label=label)
                 for alpha,width,label in ((.25,.45,'Training updates'),(1.,1.,'10-update trailing mean'))]
        if not voltage_only:
            handles.append(Line2D([], [], color='#b18462', linestyle='--', linewidth=.8,
                                  label='Voltage constraint'))
        figure.legend(handles=handles,ncol=len(handles),loc='outside upper center',frameon=False)
        output.mkdir(parents=True,exist_ok=True)
        save_figure(figure,output,'gradmap_training')
        return figure


def comparison_records(gradmap, fixed):
    """Pair held-out days and compare their aggregate means."""
    reports = {
        name: json.loads((directory / 'final-test.json').read_text())
        for name, directory in (('GradMAP', gradmap), ('Fixed', fixed))
    }
    episodes = {
        name: report['evaluation']['per_seed'][0]['episodes']
        for name, report in reports.items()
    }
    day_keys = ('source_block_id', 'timeline_start', 'timeline_end', 'evaluation_seed')
    assert [tuple(day[key] for key in day_keys) for day in episodes['GradMAP']] == [
        tuple(day[key] for key in day_keys) for day in episodes['Fixed']
    ]
    aggregates = {name: report['evaluation']['aggregate'] for name, report in reports.items()}
    lower_days = {}
    for field, aggregate_field in (
        ('economic_cost', 'economic_cost_mean'),
        ('normalized_constraint_violation', 'normalized_constraint_violation_mean'),
    ):
        lower_days[field] = sum(
            learned[field] < baseline[field]
            for learned, baseline in zip(episodes['GradMAP'], episodes['Fixed'])
        )
    return dict(
        aggregates=aggregates, episodes=episodes,
        mean_cost_difference_gbp_per_day=(aggregates['GradMAP']['economic_cost_mean']
                                         -aggregates['Fixed']['economic_cost_mean']),
        mean_normalized_constraint_reduction=(
            aggregates['Fixed']['normalized_constraint_violation_mean']
            -aggregates['GradMAP']['normalized_constraint_violation_mean']),
        gradmap_lower_days=lower_days,
        comparison_scope='One archived training seed (42), final saved policy, 31 chronological paired held-out days. Cost difference is mean GradMAP cost minus mean naive cost in GBP/day; lower values are better and negative values mean lower GradMAP cost. Normalized-constraint reduction retains its separately named naive-minus-GradMAP definition. No cost percentage normalization is used. These data do not establish consistency with the historical single-feeder reference.',
        constraint_scope='Public raw constraint events conditional on applicability. Step SOC, temperature and generator ramp margins use requested commands before safe clipping; terminal constraints use declared end-state targets.',
        source_sha256={name: hashlib.sha256((directory / 'final-test.json').read_bytes()).hexdigest()
                       for name, directory in (('GradMAP', gradmap), ('Fixed', fixed))},
    )


def plot_comparison(records, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from benchmarks.case_study_1.jit_plots import STYLE, save_figure

    colors = {'Fixed': '#8296a5', 'GradMAP': '#448779'}
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(5.5, 2.55), layout='constrained')
        fixed = np.asarray([day['economic_cost'] for day in records['episodes']['Fixed']]) / 1000
        learned = np.asarray([day['economic_cost'] for day in records['episodes']['GradMAP']]) / 1000
        lower = min(fixed.min(), learned.min())
        upper = max(fixed.max(), learned.max())
        padding = .04 * max(upper - lower, abs(lower), abs(upper), 1.)
        lower, upper = lower - padding, upper + padding
        axes[0].plot([lower, upper], [lower, upper], color='.55', linestyle='--', linewidth=.7)
        axes[0].scatter(fixed, learned, s=12, color=colors['GradMAP'], linewidths=0)
        axes[0].set(xlim=(lower, upper), ylim=(lower, upper),
                    xlabel='Naive cost (1000 GBP/day)', ylabel='GradMAP cost (1000 GBP/day)')
        axes[0].text(.04, .94, '31 paired test days', transform=axes[0].transAxes, va='top')
        axes[0].text(.04, .85,
            f'Mean difference: {records["mean_cost_difference_gbp_per_day"]:,.2f} GBP/day',
            transform=axes[0].transAxes, va='top', fontsize=6.5)
        families = ('soc_step', 'soc_end', 'temp_step', 'temp_end', 'gen_ramp', 'voltage')
        positions = np.arange(len(families))
        for offset, name in ((-.18, 'Fixed'), (.18, 'GradMAP')):
            frequency = [100 * records['aggregates'][name][
                'global_constraints' if family=='voltage' else 'agent_constraints'][family]['frequency']
                for family in families]
            axes[1].bar(positions + offset, frequency, width=.36, color=colors[name])
        axes[1].set(xticks=positions, xticklabels=('SOC\nstep', 'SOC\nend', 'Temp.\nstep', 'Temp.\nend', 'Ramp', 'Voltage'),
                    ylim=(0, 105), ylabel='Raw constraint events (%)')
        voltage = [100*records['aggregates'][name]['global_constraints']['voltage']['frequency']
                   for name in ('Fixed', 'GradMAP')]
        axes[1].text(positions[-1], max(voltage)+1.5,
                     f'{voltage[0]:g}% / {voltage[1]:g}%',
                     ha='center', va='bottom', fontsize=6.5)
        for index, axis in enumerate(axes):
            axis.text(0., 1.03, f'({chr(97 + index)})', transform=axis.transAxes, fontweight='bold')
            axis.tick_params(axis='y', labelleft=True)
        figure.legend(handles=[Patch(color=colors[name], label='Naive' if name=='Fixed' else name)
                               for name in ('Fixed', 'GradMAP')],
                      ncol=2, loc='outside upper center', frameon=False)
        output.mkdir(parents=True, exist_ok=True)
        save_figure(figure, output, 'final_test_comparison')
        return figure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',type=Path,required=True)
    parser.add_argument('--fixed',type=Path)
    parser.add_argument('--naive-training',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--constraint-metric',choices=('aggregate','voltage'),default='aggregate')
    args=parser.parse_args()
    records=training_records(args.method,naive_training_directory=args.naive_training)
    records['method_directory']=str(args.method.resolve())
    records['plot_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    records['display_constraint_metric'] = args.constraint_metric
    plot_training(records,args.output,constraint_metric=args.constraint_metric)
    (args.output/'gradmap-training.json').write_text(json.dumps(records,indent=2)+'\n')
    if args.fixed is not None:
        comparison = comparison_records(args.method, args.fixed)
        comparison['plot_source_sha256'] = records['plot_source_sha256']
        plot_comparison(comparison, args.output)
        (args.output/'final-test-comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
    print(json.dumps(dict(updates=records['committed_updates'],env_steps=records['committed_environment_steps'][-1],
        update_seconds=records['cumulative_update_seconds'][-1],workflow_seconds=records['method_workflow_seconds'])))


if __name__=='__main__':
    main()
