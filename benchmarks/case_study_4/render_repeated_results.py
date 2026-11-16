"""Render completed corrected F120 records without replaying the experiment."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.font_manager as font_manager

from benchmarks.case_study_1.jit_plots import save_figure
from benchmarks.case_study_4.dispatch_plots import plot_dispatch
from benchmarks.case_study_4.plots import (
    comparison_records, plot_comparison, plot_training, training_records,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_training(run, output):
    figures = output/'figures'
    figures.mkdir(parents=True, exist_ok=True)
    training = training_records(run/'gradmap', naive_training_directory=run/'paired-naive')
    assert training['agents'] == 1_020_000 and training['global_batch'] == 1
    assert training['committed_updates'] == 370
    training.update(method_directory=str((run/'gradmap').resolve()),
        display_constraint_metric='voltage',
        experiment_scope='Actual corrected120-feeder run:1,020,000one-device agents,B1,370fresh updates,K80,seed42. This is not the earlier underloaded1,000,000-policy run or the single8500/B5 run.',
        voltage_metric_scope='Public normalized global voltage magnitude accumulated over the96active steps, averaged over the actual batch. Not an event rate or the aggregate of device-constraint families.',
        plot_source_sha256=sha256(Path(__file__).with_name('plots.py')),
        wrapper_sha256=sha256(Path(__file__)),
        source_manifest_sha256=sha256(run/'source-manifest.json'))
    figure = plot_training(training, figures, constraint_metric='voltage')
    figure.axes[0].set_ylabel('GradMAP − naive\n(GBP/day)')
    save_figure(figure, figures, 'gradmap_training')
    (figures/'gradmap-training.json').write_text(json.dumps(training, indent=2)+'\n')
    comparison = comparison_records(run/'gradmap', run/'naive')
    comparison['comparison_scope'] = (
        'Actual corrected120-feeder run,1,020,000one-device agents,B1,370fresh updates,K80,seed42. '
        'One final saved policy,31chronological held-out days with nominal independent resets. '
        'Cost difference is mean GradMAP minus mean naive in GBP/day; lower is better. '
        'Device and voltage events remain, so this does not establish feasibility or training-seed generalization.')
    comparison['plot_source_sha256'] = training['plot_source_sha256']
    comparison['wrapper_sha256'] = training['wrapper_sha256']
    figure = plot_comparison(comparison, figures)
    voltage = [100*comparison['aggregates'][method]['global_constraints']['voltage']['frequency']
               for method in ('Fixed', 'GradMAP')]
    for annotation in figure.axes[1].texts:
        if '%' in annotation.get_text():
            annotation.set_text(f'{voltage[0]:.2f}% / {voltage[1]:.2f}%')
            annotation.set_fontsize(6)
    save_figure(figure, figures, 'final_test_comparison')
    (figures/'final-test-comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')
    return dict(phase='training_and_test_figures_complete', updates=370,
        agents=training['agents'], environment_steps=training['committed_environment_steps'][-1],
        learner_update_seconds=training['cumulative_update_seconds'][-1],
        mean_test_cost_difference_gbp_per_day=comparison['mean_cost_difference_gbp_per_day'])


def render_dispatch(run, output):
    directory = run/'dispatch'
    report = json.loads((directory/'result.json').read_text())
    assert report['phase'] == 'complete' and report['agents'] == 1_020_000
    assert report['episode']['source_block_id'] == 120
    proof = plot_dispatch(directory, output/'figures/dispatch')
    public = dict(
        source_dispatch_sha256=proof['source_dispatch_sha256'],
        plot_source_sha256=proof['plot_source_sha256'],
        wrapper_sha256=sha256(Path(__file__)),
        agents=report['agents'], episode=report['episode'], day_selection=report['day_selection'],
        scope='Actual corrected120-feeder full-population training-day120 illustration; not held-out performance.',
        state_timing=proof['state_timing'], fleet_power_scope=proof['fleet_power_scope'],
        power_sign=proof['power_sign'], heatmap_scope=proof['heatmap_scope'],
        public_artifacts={name:sha256(output/'figures/dispatch'/name) for name in (
            'dispatch_solution.pdf', 'dispatch_solution.png', 'dispatch_states.pdf',
            'dispatch_states.png', 'dispatch-timeseries.csv')})
    (output/'figures/dispatch-public-verification.json').write_text(json.dumps(public, indent=2)+'\n')
    return dict(phase='dispatch_figures_complete', agents=report['agents'],
        source_day=120, methods=report['methods'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('training', 'dispatch'), required=True)
    parser.add_argument('--font-directory', type=Path,
        default=Path('~/.local/share/fonts/sageflex-times-new-roman'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.font_directory.glob('*.TTF'):
        font_manager.fontManager.addfont(str(path))
    report = (render_training(args.run, args.output) if args.stage == 'training'
              else render_dispatch(args.run, args.output))
    (args.output/(args.stage+'-render.json')).write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
