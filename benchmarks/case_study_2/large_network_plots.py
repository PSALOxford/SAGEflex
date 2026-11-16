"""Show named large-network CPU and GPU measurements from saved records."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


NETWORKS = (
    ('ieee8500', 'IEEE8500 ×1', 'IEEE8500 $\\times1$', 'OpenDSS'),
    ('ieee8500_multi_10', 'IEEE8500 ×10', 'IEEE8500 $\\times10$', 'OpenDSS'),
    ('ieee8500_multi_100', 'IEEE8500 ×100', 'IEEE8500 $\\times100$', 'OpenDSS'),
    ('case1354pegase', 'PEGASE1354', 'PEGASE1354', 'pandapower'),
    ('GBnetwork', 'GBnetwork', 'GBnetwork', 'pandapower'),
    ('case2869pegase', 'PEGASE2869', 'PEGASE2869', 'pandapower'),
    ('case9241pegase', 'PEGASE9241', 'PEGASE9241', 'pandapower'),
)


def file_sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def large_network_records(records, catalogue):
    """Keep saved qualified ratios separate from available timing measurements."""
    manifest = json.loads((records / 'MANIFEST.json').read_text())
    for name, digest in manifest['files'].items():
        assert file_sha256(records / name) == digest
    measurements = json.loads((records / 'measurements.json').read_text())
    sizes = {point['network']: point['nodes'] for point in json.loads(catalogue.read_text())['points']}
    rows = []
    for network, label, latex_label, reference in NETWORKS:
        cpu = {
            point['measurement']['processes']: point
            for point in measurements['cpu']
            if point['network'] == network and point['measurement']['batch_size'] == 100
        }
        gpu = next(point for point in measurements['gpu']
                   if point['measurement']['case'] == network
                   and point['measurement']['batch_size'] == 100)
        assert set(cpu) == {1, 100}
        for point in [*cpu.values(), gpu]:
            assert len(point['measurement']['seconds']) == 5
            assert point['measurement']['matched'] is True
            assert file_sha256(Path(point['source_report'])) == point['source_report_sha256']
        ratios = {point['workers']: point['speedup']
                  for point in measurements['qualified_ratios']
                  if point['network'] == network and point['batch_size'] == 100}
        scaling = next(point for point in measurements['worker_scaling']
                       if point['network'] == network and point['batch_size'] == 100)
        assert scaling['qualified'] is True
        rows.append(dict(
            network=network, label=label, latex_label=latex_label, reference=reference,
            nodes_or_buses=sizes[network], batch_size=100, repeats=5,
            gpu_seconds=gpu['measurement']['median_seconds'],
            cpu_one_seconds=cpu[1]['measurement']['median_seconds'],
            cpu_hundred_seconds=cpu[100]['measurement']['median_seconds'],
            gpu_speedup_over_one=ratios.get(1), gpu_speedup_over_hundred=ratios.get(100),
            cpu_worker_speedup=scaling['worker_scaling'],
            gpu=gpu, cpu_one=cpu[1], cpu_hundred=cpu[100],
        ))
    return dict(
        scope='Seven named large networks, B=100, median of five warmed complete-batch calls. Same saved heterogeneous scenarios as the accepted primary catalogue. No solver is executed by this exporter.',
        timing_scope='GPU: device-resident complete-output synchronization, excluding compilation, warm-up and transfer. CPU: persistent complete-network workers, one native thread per worker, including pool map, voltage return and concatenate; preparation and warm-up excluded. Compact OpenDSS uses prepared-parent fork; pandapower uses spawn and prepared newtonpf.',
        ratio_scope='GPU ratios are copied only from qualified primary entries. IEEE8500 ×100 has measured CPU/GPU times but no qualified GPU ratio because its original CPU host identity was not recorded. Its within-CPU worker ratio is retained.',
        source_sha256={str(records / 'MANIFEST.json'): file_sha256(records / 'MANIFEST.json'),
                       str(records / 'measurements.json'): file_sha256(records / 'measurements.json'),
                       str(catalogue): file_sha256(catalogue)},
        rows=rows,
    )


def plot_large_networks(document, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np
    from benchmarks.case_study_1.jit_plots import STYLE, save_figure

    colors = {'gpu': '#448779', 'one': '#9b5265', 'hundred': '#b18462'}
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(5.5, 3.05), sharey=True, layout='constrained')
        for index, reference in enumerate(('OpenDSS', 'pandapower')):
            axis = axes[index]
            rows = [row for row in document['rows'] if row['reference'] == reference]
            positions = np.arange(len(rows))
            for offset, name, metric in ((-.24, 'gpu', 'gpu_seconds'),
                                          (0., 'one', 'cpu_one_seconds'),
                                          (.24, 'hundred', 'cpu_hundred_seconds')):
                axis.bar(positions + offset, [row[metric] for row in rows],
                         width=.22, color=colors[name])
            for position, row in zip(positions, rows):
                ratio = row['gpu_speedup_over_hundred']
                if ratio is not None:
                    axis.text(position - .24, row['gpu_seconds'] * 1.45,
                              f'{ratio:.2f}×', ha='center', va='bottom', fontsize=6.5)
            axis.set_yscale('log')
            axis.set_ylim(.006, 400.)
            axis.set_yticks([.01, .1, 1, 10, 100], ['0.01', '0.1', '1', '10', '100'])
            axis.tick_params(axis='y', labelleft=True)
            axis.set_xticks(positions, [row['label'].replace(' ', '\n') if index == 0
                                       else row['label'] for row in rows], rotation=0 if index == 0 else 25)
            axis.set_title(f'{reference} comparison')
            axis.text(0., 1.03, f'({chr(97 + index)})', transform=axis.transAxes, fontweight='bold')
            axis.set_ylabel('Batch PF time (s)')
        handles = [Patch(color=colors[name], label=label) for name, label in (
            ('gpu', 'cuDSS GPU'), ('one', 'CPU: 1 worker'), ('hundred', 'CPU: 100 workers'))]
        figure.legend(handles=handles, ncol=3, loc='outside upper center', frameon=False)
        output.mkdir(parents=True, exist_ok=True)
        save_figure(figure, output, 'large_network_comparison')


def latex_fragment(document):
    lines = [
        '\\paragraph{Named large-network comparisons.}',
        'Figure~\\ref{fig:cs2-large-networks} and Table~\\ref{tab:cs2-large-networks}',
        'make the large-network external-solver results explicit at $B=100$.',
        'For IEEE8500 $\\times10$, the measured GPU batch takes 0.13010\\,s,',
        'versus 16.23769\\,s with one persistent OpenDSS worker and',
        '0.73281\\,s with 100 workers (124.80$\\times$ and 5.63$\\times$).',
        'For PEGASE9241, the corresponding times are 0.10787, 29.48602 and',
        '0.70223\\,s, giving qualified GPU speedups of 273.35$\\times$ and',
        '6.51$\\times$. IEEE8500 $\\times100$ is also measured: 1.28218\\,s',
        'on the GPU and 165.12733/8.16748\\,s with one/100 OpenDSS workers.',
        'Its CPU worker scaling is 20.22$\\times$; its original CPU host identity',
        'was not recorded, so no GPU/CPU speedup is assigned to that row.',
        '',
        '\\begin{figure}[tb]', '\\centering',
        '\\includegraphics[width=\\linewidth]{figures/cs2/large_network_comparison.pdf}',
        '\\caption{Named large-network comparisons with OpenDSS and pandapower,',
        '$B=100$, five warmed calls per point. CPU workers persist across calls',
        'and each uses one native thread. Labels above GPU bars are qualified',
        'speedups relative to 100 CPU workers. The IEEE8500 $\\times100$ timings',
        'are shown without a GPU speedup because its original CPU host identity',
        'was unrecorded. GPU times exclude compilation, warm-up and transfers;',
        'CPU times include pool dispatch, voltage return and concatenation.',
        'OpenDSS uses the admittance-equivalent model; pandapower uses prepared',
        '\\texttt{newtonpf}, rather than its public \\texttt{runpp} entry.}',
        '\\label{fig:cs2-large-networks}', '\\end{figure}', '',
        '\\begin{table}[tb]', '\\centering',
        '\\caption{Large-network median complete-batch PF times in seconds',
        '($B=100$, five calls). Size is the number of nodes for distribution',
        '(including allocated auxiliary nodes) and buses for transmission.',
        'CPU1/CPU100 denote one/100 persistent workers. The last columns',
        'use only qualified saved CPU/GPU pairings.}',
        '\\label{tab:cs2-large-networks}', '\\small',
        '\\setlength{\\tabcolsep}{3pt}',
        '\\begin{tabular}{lrrrrrr}', '\\toprule',
        'Network & \\shortstack{Nodes /\\\\ buses} & GPU (s) & CPU1 (s) & CPU100 (s) & $\\times$CPU1 & $\\times$CPU100 \\\\',
        '\\midrule',
    ]
    previous_reference = None
    for row in document['rows']:
        if row['reference'] != previous_reference:
            if previous_reference is not None:
                lines.append('\\midrule')
            lines.append('\\multicolumn{7}{l}{' + row['reference'] + '} \\\\')
            previous_reference = row['reference']
        ratios = [('--' if row[key] is None else f'{row[key]:.2f}')
                  for key in ('gpu_speedup_over_one', 'gpu_speedup_over_hundred')]
        lines.append(f"{row['latex_label']} & {row['nodes_or_buses']:,} & "
                     f"{row['gpu_seconds']:.5f} & {row['cpu_one_seconds']:.5f} & "
                     f"{row['cpu_hundred_seconds']:.5f} & {ratios[0]} & {ratios[1]} \\\\")
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--catalogue', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    document = large_network_records(args.records, args.catalogue)
    document['plot_source_sha256'] = file_sha256(Path(__file__))
    plot_large_networks(document, args.output)
    (args.output / 'large-network-records.json').write_text(json.dumps(document, indent=2) + '\n')
    (args.output / 'paper-fragment.tex').write_text(latex_fragment(document))
    columns = ('network', 'reference', 'nodes_or_buses', 'batch_size', 'repeats',
               'gpu_seconds', 'cpu_one_seconds', 'cpu_hundred_seconds',
               'gpu_speedup_over_one', 'gpu_speedup_over_hundred', 'cpu_worker_speedup')
    with (args.output / 'large-network-records.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(document['rows'])
    print(json.dumps({row['network']: row['gpu_speedup_over_hundred'] for row in document['rows']}))


if __name__ == '__main__':
    main()
