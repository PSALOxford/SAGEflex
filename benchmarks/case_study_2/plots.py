"""Create CS2 figures from saved measurements without executing a solver."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullFormatter
import numpy as np

from benchmarks.case_study_1.jit_plots import STYLE, save_figure


LABELS = {'dense_cpu':'Z CPU', 'dense_gpu':'Z GPU', 'sparse_cpu':'CPU direct',
          'sparse_gpu':'cuDSS', 'klu_cpu':'CPU direct', 'cudss_gpu':'cuDSS',
          'gmres_gpu':'Native GMRES', 'bicgstab_gpu':'Native BiCG'}
COLOURS = {'Z CPU':'#8295a5', 'Z GPU':'#b18462', 'CPU direct':'#9b5265',
           'cuDSS':'#438575', 'Native GMRES':'#32688e', 'Native BiCG':'#7c6b98'}
MARKERS = dict(zip(COLOURS, ('o','s','p','D','^','v'), strict=True))
KINDS = ('distribution','transmission')


def legend(figure):
    handles = [Line2D([], [], color=colour, marker=MARKERS[label], linestyle='none',
                      markersize=3.5, label=label) for label, colour in COLOURS.items()]
    figure.legend(handles=handles, loc='outside upper center', ncol=6,
                  frameon=False, columnspacing=.9, handlelength=1.1, handletextpad=.3)


def positive(number):
    return number is not None and np.isfinite(float(number)) and float(number) > 0


def catalog_points(axis, rows, kind, metric, validity=None, platform=None):
    """Keep finite measured discrepancies even when a validation flag is false."""
    dimension = 'conductor_rows' if kind == 'distribution' else 'buses'
    for row in rows:
        if row['kind'] != kind or row['batch_size'] != 1:
            continue
        if platform is not None and row['platform'] != platform:
            continue
        if metric == 'max_abs_AD_minus_independent_FD' and row['independent_FD_converged'] is not True:
            continue
        if metric == 'max_abs_AD_minus_internal_FD' and row['internal_FD_converged'] is not True:
            continue
        ordinate = None if row[metric] is None else float(row[metric])
        if not positive(row[dimension]) or ordinate is None or not np.isfinite(ordinate):
            continue
        label = LABELS[row['configuration']]
        face = COLOURS[label] if validity is None or row[validity] else 'none'
        axis.scatter(row[dimension], ordinate, s=14, marker=MARKERS[label],
                     facecolor=face, edgecolor=COLOURS[label], linewidth=.7, alpha=.8)


def catalog_axes(axes):
    for row, pair in enumerate(axes):
        for column, axis in enumerate(pair):
            axis.set_xscale('log')
            axis.tick_params(direction='out', length=3)
            axis.text(0., 1.03, f'({chr(97 + row*2 + column)})',
                      transform=axis.transAxes, fontweight='bold')
            if row == 0:
                axis.set_title('Distribution' if column == 0 else 'Transmission')
            if row == len(axes)-1:
                axis.set_xlabel('Number of nodes' if column == 0 else 'Number of buses')


def plot_catalog_runtime(rows, output):
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(5.5, 3.7), sharex='col', layout='constrained')
        for row, (metric, flag) in enumerate((('forward_ms','forward_valid'), ('gradient_ms','gradient_valid'))):
            for column, kind in enumerate(KINDS):
                catalog_points(axes[row,column], rows, kind, metric, flag)
                axes[row,column].set_yscale('log')
                axes[row,column].set_ylabel('PF time (ms)' if row == 0 else 'PF + gradient time (ms)')
        catalog_axes(axes); legend(figure)
        save_figure(figure, output, 'catalog_runtime')
    return figure


def plot_catalog_accuracy(rows, output):
    metrics = (('voltage_error_pu', 'Voltage difference (pu)'),
               ('max_abs_AD_minus_independent_FD', '|AD − external FD|'),
               ('max_abs_AD_minus_internal_FD', '|AD − internal FD|'))
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(3, 2, figsize=(5.5, 5.0), sharex='col', layout='constrained')
        for row, (metric, label) in enumerate(metrics):
            for column, kind in enumerate(KINDS):
                catalog_points(axes[row,column], rows, kind, metric,
                               'forward_valid' if row == 0 else 'gradient_valid')
                if row == 0:
                    axes[row,column].yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
                    axes[row,column].ticklabel_format(axis='y', style='sci',
                        scilimits=(-2,2), useMathText=True)
                    axes[row,column].yaxis.set_offset_position('right')
                    axes[row,column].yaxis.get_offset_text().set_horizontalalignment('right')
                else:
                    axes[row,column].set_yscale('symlog', linthresh=1e-12)
                axes[row,column].set_ylabel(label)
        catalog_axes(axes); legend(figure)
        save_figure(figure, output, 'catalog_accuracy')
    return figure


def plot_catalog_memory(rows, output):
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(5.5, 3.7), sharex='col', layout='constrained')
        for row, (platform, metric) in enumerate((('cuda','NVML_sampled_process_peak_bytes'),
                                                ('cpu','host_lifetime_peak_RSS_bytes'))):
            converted = [{**point, metric: point[metric]/1024**3 if point[metric] is not None else None}
                         for point in rows]
            for column, kind in enumerate(KINDS):
                catalog_points(axes[row,column], converted, kind, metric, platform=platform)
                axes[row,column].set_yscale('log')
                axes[row,column].set_ylabel('Sampled GPU maximum (GiB)' if row == 0 else 'Host lifetime RSS peak (GiB)')
        catalog_axes(axes); legend(figure)
        save_figure(figure, output, 'catalog_memory')
    return figure


def plot_batch_scaling(rows, output, gradient=False):
    networks = ('ieee123','case118','ieee8500','GBnetwork','ieee8500_multi_100','case9241pegase')
    titles = ('IEEE123','IEEE118','IEEE8500','GBnetwork','8500 × 100','PEGASE9241')
    metric = 'gradient_ms' if gradient else 'forward_ms'
    flag = 'gradient_valid' if gradient else 'forward_valid'
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(3, 2, figsize=(5.5, 5.0), layout='constrained')
        for panel, (network, title, axis) in enumerate(zip(networks, titles, axes.flat, strict=True)):
            chosen = [row for row in rows if row['network'] == network and positive(row[metric])]
            for configuration in sorted({row['configuration'] for row in chosen}):
                points = sorted([row for row in chosen if row['configuration'] == configuration],
                                key=lambda row:row['batch_size'])
                label = LABELS[configuration];colour = COLOURS[label]
                axis.plot([row['batch_size'] for row in points], [row[metric] for row in points],
                          color=colour, linewidth=1.)
                for point in points:
                    axis.scatter(point['batch_size'], point[metric], s=14,
                                 marker=MARKERS[label], edgecolor=colour, linewidth=.7,
                                 facecolor=colour if point[flag] else 'white', zorder=3)
            axis.set_xscale('log');axis.set_yscale('log')
            axis.set_xticks([1,10,30,100,300], ['1','10','30','100','300'])
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.set_title(title)
            axis.text(0., 1.03, f'({chr(97+panel)})', transform=axis.transAxes, fontweight='bold')
            axis.set_ylabel('PF + gradient time (ms)' if gradient else 'PF time (ms)')
            if panel >= 4:
                axis.set_xlabel('Number of parallel solves')
            else:
                axis.tick_params(labelbottom=False)
        legend(figure)
        save_figure(figure, output, 'batch_gradient' if gradient else 'batch_forward')
    return figure


def plot_all(rows, output):
    output = Path(output);output.mkdir(parents=True, exist_ok=True)
    figures = [plot_catalog_accuracy(rows, output), plot_catalog_runtime(rows, output),
               plot_catalog_memory(rows, output), plot_batch_scaling(rows, output),
               plot_batch_scaling(rows, output, gradient=True)]
    return figures
