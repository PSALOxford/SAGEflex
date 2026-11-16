"""Plot persistent OpenDSS/pandapower workers and source-matched saved GPU PF."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np

from benchmarks.case_study_1.jit_plots import STYLE, save_figure


SERIES = ('cudss_gpu', 'klu_cpu', 'reference_1', 'reference_100')
LABELS = ('cuDSS GPU', 'KLU CPU', 'Reference: 1 worker', 'Reference: 100 workers')
COLOURS = ('#438575', '#8295a5', '#9b5265', '#b18462')
MARKERS = ('D', 'o', 's', '^')


def saved_comparison(records):
    rows, provenance, endpoints = [], {}, {}
    for case in ('ieee13', 'case118'):
        historical_path = records/'historical-gpu'/case/'results.json'
        cpu_path = records/(case+'-cpu-workers')/'results.json'
        historical = json.loads(historical_path.read_text())
        current = json.loads(cpu_path.read_text())
        # These are explicit scientific pairing checks, not solver fallbacks.
        assert historical['protocol']['multipliers_sha256'] == current['protocol']['multipliers_sha256']
        assert historical['runtime']['network_files_sha256'] == current['runtime']['network_files_sha256']
        shared = set(historical['runtime']['source_sha256']) & set(current['runtime']['source_sha256'])
        assert all(historical['runtime']['source_sha256'][name]
            == current['runtime']['source_sha256'][name] for name in shared)
        provenance[case] = dict(
            historical_gpu_report_sha256=hashlib.sha256(historical_path.read_bytes()).hexdigest(),
            cpu_report_sha256=hashlib.sha256(cpu_path.read_bytes()).hexdigest(),
            common_source_file_count=len(shared),
            multipliers_sha256=current['protocol']['multipliers_sha256'],
            network_files_sha256=current['runtime']['network_files_sha256'],
            historical_gpu_repeats=historical['protocol']['repeats'],
            new_cpu_repeats=current['protocol']['repeats'],
            validation='Historical GPU checked against unchanged external reference; new CPU workers checked against frozen-core CPU KLU. No new GPU execution.',
        )
        for series, source in (
            ('cudss_gpu', historical['sageflex']),
            ('klu_cpu', current['sageflex']),
            ('reference_1', [row for row in current['cpu'] if row['processes'] == 1]),
            ('reference_100', [row for row in current['cpu'] if row['processes'] == 100]),
        ):
            for batch in source:
                rows.append(dict(case=case, series=series, batch_size=batch['batch_size'],
                    seconds=batch['seconds'], median_seconds=batch['median_seconds'],
                    solves_per_second=batch['solves_per_second'], matched=batch['matched'],
                    sample_count=len(batch['seconds'])))
        largest = max(current['protocol']['batch_sizes'])
        endpoint = {row['series']: row for row in rows
                    if row['case'] == case and row['batch_size'] == largest}
        endpoints[case] = dict(batch_size=largest,
            cpu_worker_scaling=endpoint['reference_1']['median_seconds']/endpoint['reference_100']['median_seconds'],
            gpu_vs_cpu_1=endpoint['reference_1']['median_seconds']/endpoint['cudss_gpu']['median_seconds'],
            gpu_vs_cpu_100=endpoint['reference_100']['median_seconds']/endpoint['cudss_gpu']['median_seconds'])
    return rows, provenance, endpoints


def plot_parallel(rows, output):
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(5.5, 3.7), sharex='col', layout='constrained')
        for column, (case, title) in enumerate((('ieee13', 'IEEE13: OpenDSS'),
                                                ('case118', 'IEEE118: pandapower NR'))):
            for series, label, colour, marker in zip(SERIES, LABELS, COLOURS, MARKERS, strict=True):
                selected = sorted([row for row in rows if row['case'] == case
                    and row['series'] == series and row['matched']], key=lambda row: row['batch_size'])
                batches = np.asarray([row['batch_size'] for row in selected])
                medians = np.asarray([row['median_seconds'] for row in selected])
                lower = np.asarray([np.quantile(row['seconds'], .25) for row in selected])
                upper = np.asarray([np.quantile(row['seconds'], .75) for row in selected])
                for row in range(2):
                    axis = axes[row, column]
                    ordinate = medians*1000 if row == 0 else batches/medians
                    low = lower*1000 if row == 0 else batches/upper
                    high = upper*1000 if row == 0 else batches/lower
                    axis.plot(batches, ordinate, marker=marker, color=colour,
                        markersize=3., linewidth=1.1, label=label,
                        markerfacecolor='none' if series == 'reference_100' else colour)
                    axis.fill_between(batches, low, high, color=colour, alpha=.12, linewidth=0.)
            ticks = (1, 10, 100, 1000)
            endpoint = {row['series']: row for row in rows
                        if row['case'] == case and row['batch_size'] == 1000}
            worker_gain = endpoint['reference_100']['solves_per_second']/endpoint['reference_1']['solves_per_second']
            gpu_gain = endpoint['cudss_gpu']['solves_per_second']/endpoint['reference_100']['solves_per_second']
            axes[1, column].text(.03, .95,
                f'100 vs 1 workers: {worker_gain:.1f}×\nGPU vs 100 workers: {gpu_gain:.1f}×',
                transform=axes[1, column].transAxes, va='top', fontsize=6.5)
            axes[0, column].set_title(title)
            for row in range(2):
                axis = axes[row, column]
                axis.set_xscale('log');axis.set_yscale('log')
                axis.set_xticks(ticks, [str(tick) for tick in ticks])
                axis.xaxis.set_minor_formatter(NullFormatter())
                axis.set_xlabel('Number of parallel solves' if row == 1 else '')
                axis.set_ylabel('Batch PF time (ms)' if row == 0 else 'Power-flow solves / s')
                axis.text(0., 1.02, f'({chr(97+row*2+column)})',
                          transform=axis.transAxes, fontweight='bold')
        handles = [Line2D([], [], color=colour, marker=marker, markersize=3.,
            markerfacecolor='none' if series == 'reference_100' else colour,
            label=label) for series, label, colour, marker
            in zip(SERIES, LABELS, COLOURS, MARKERS, strict=True)]
        figure.legend(handles=handles, ncol=4, loc='outside upper center',
            frameon=False, columnspacing=.9, handlelength=1.4, handletextpad=.35)
        output.mkdir(parents=True, exist_ok=True)
        save_figure(figure, output, 'persistent_cpu')
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study = Path(__file__).parent
    parser.add_argument('--records', type=Path, default=study/'records/2026-11-16-persistent-cpu')
    parser.add_argument('--output', type=Path, default=study/'results/figures')
    args = parser.parse_args()
    rows, provenance, endpoints = saved_comparison(args.records)
    report = dict(scope='Heterogeneous forward power flows; per-batch latency and B/latency throughput. No gradient or training timing.',
        provenance=provenance, endpoints=endpoints, rows=rows)
    (args.records/'comparison.json').write_text(json.dumps(report, indent=2)+'\n')
    with (args.records/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    plot_parallel(rows, args.output)
    print(json.dumps(endpoints))


if __name__ == '__main__':
    main()
