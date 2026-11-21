"""Plot saved CS3 validation curves and held-out tradeoffs without training."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmarks.paper_style import STYLE, save_figure


METHODS = ('ippo', 'gradma', 'gradmap_k1', 'gradmap')
ENVIRONMENTS = ('hems', 'distnet', 'coupled')
LABELS = ('IPPO', 'GradMA', 'GradMAP K=1', 'GradMAP K=80')
COLOURS = ('#8295a5', '#9b5265', '#b18462', '#438575')
MARKERS = ('o', 'p', 's', 'D')
TITLES = ('HEMS', 'IEEE123', 'IEEE123 + case14')


def validation_curves(records, output, *, clock):
    """Sum distinct saved windows for the explicitly labeled recorded-work clock."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 3, figsize=(5.5, 3.8), sharex='col', layout='constrained')
        for column, environment in enumerate(ENVIRONMENTS):
            for method, label, colour, marker in zip(METHODS, LABELS, COLOURS, MARKERS, strict=True):
                seed_curves = []
                for seed in (42, 43, 44):
                    selected = sorted([row for row in records if row['environment'] == environment
                        and row['method'] == method and row['training_seed'] == seed],
                        key=lambda row: row['record_index'])
                    elapsed = 0.
                    points = []
                    for row in selected:
                        record = row['record']
                        if record['split'] == 'test':
                            continue
                        elapsed += record['wall_time_seconds']
                        if record['split'] == 'validation':
                            points.append((elapsed if clock else record['step']*4*96,
                                record['metrics']['economic_cost_mean'],
                                record['metrics']['normalized_constraint_violation_mean']))
                    assert len(points) == 4
                    seed_curves.append(points)
                trajectories = np.asarray(seed_curves)
                mean = trajectories.mean(axis=0)
                spread = trajectories.std(axis=0, ddof=1)
                for row in range(2):
                    axis = axes[row, column]
                    axis.plot(mean[:, 0], mean[:, row+1], color=colour, marker=marker,
                              linestyle='--' if method == 'gradmap_k1' else '-',
                              markerfacecolor='none' if method == 'gradmap_k1' else colour,
                              linewidth=1.1, markersize=5.5 if method == 'gradmap_k1' else 3.,
                              label=label)
                    axis.fill_between(mean[:, 0], mean[:, row+1]-spread[:, row+1],
                        mean[:, row+1]+spread[:, row+1], color=colour, alpha=.13, linewidth=0.)
            axes[0, column].set_title(TITLES[column])
            axes[1, column].set_xlabel('Recorded work time (s)' if clock else 'Env steps')
            for row in range(2):
                axes[row, column].text(0., 1.02, f'({chr(97+row*3+column)})',
                    transform=axes[row, column].transAxes, fontweight='bold')
                axes[row, column].tick_params(direction='out', length=3)
                if not clock:
                    axes[row, column].ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
        axes[0, 0].set_ylabel('Validation cost (GBP/day)')
        axes[1, 0].set_ylabel('Normalized violation sum')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc='outside upper center', ncol=4, frameon=False)
        save_figure(figure, output, 'validation_clock' if clock else 'validation_samples')
    return figure


def test_tradeoffs(summary, output):
    """Show all methods and sample variation across the three declared seeds."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(3, 3, figsize=(5.5, 4.5), sharex=True, layout='constrained')
        for column, environment in enumerate(ENVIRONMENTS):
            for index, (method, colour) in enumerate(zip(METHODS, COLOURS, strict=True)):
                saved = next(row for row in summary if row['environment'] == environment
                             and row['method'] == method)
                for row, metric in enumerate(('test_cost', 'test_constraint', 'process_wall_seconds')):
                    statistic = saved[metric]
                    axes[row, column].bar(index, statistic['mean'], color=colour, width=.65)
                    axes[row, column].errorbar(index, statistic['mean'], yerr=statistic['sample_std'],
                        color='#333333', linewidth=.6, capsize=2., fmt='none')
            axes[0, column].set_title(TITLES[column])
            axes[2, column].set_xticks(range(4), ('IPPO', 'GradMA', 'K=1', 'K=80'), rotation=25)
            for row in range(3):
                axes[row, column].text(0., 1.02, f'({chr(97+row*3+column)})',
                    transform=axes[row, column].transAxes, fontweight='bold')
        for row, label in enumerate(('Test cost (GBP/day)', 'Normalized violation sum', 'Complete workflow (s)')):
            axes[row, 0].set_ylabel(label)
        save_figure(figure, output, 'test_tradeoffs')
    return figure


def main():
    study = Path(__file__).parent
    records = json.loads((study/'records/curves.json').read_text())
    summary = json.loads((study/'records/formal_summary.json').read_text())
    output = study/'results/figures'
    output.mkdir(parents=True, exist_ok=True)
    validation_curves(records, output, clock=False)
    validation_curves(records, output, clock=True)
    test_tradeoffs(summary, output)


if __name__ == '__main__':
    main()
