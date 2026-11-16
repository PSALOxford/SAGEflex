"""Render actual all-agent dispatch and physical state/network trajectories."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def trace_arrays(document):
    """Decode the public provenance array format with its recorded dtype and shape."""
    arrays = {}
    for name, payload in document.items():
        if 'array' in payload:
            description = payload['array']
            arrays[name] = np.asarray(description['values'], dtype=description['dtype']).reshape(
                description['shape'])
        else:
            arrays[name] = trace_arrays(payload)
    return arrays


def dispatch_records(directory):
    """Read the two completed full-population replays without running physics."""
    report = json.loads((directory/'result.json').read_text())
    assert report['phase'] == 'complete'
    methods = {}
    for name in ('Naive', 'GradMAP'):
        folder = directory/name.lower()
        traces = trace_arrays(json.loads((folder/'timeseries.json').read_text()))
        with np.load(folder/'heatmap.npz') as archive:
            heatmap = archive['power_fraction'].copy()
            counts = archive['bin_counts'].copy()
        assert heatmap.shape[1] == report['methods'][name]['steps'] == 96
        assert counts.sum() == report['agents']
        methods[name] = dict(traces=traces, heatmap=heatmap, bin_counts=counts)
    return report, methods


def plot_dispatch(directory, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FormatStrFormatter
    from benchmarks.case_study_1.jit_plots import STYLE, save_figure

    report, methods = dispatch_records(directory)
    output.mkdir(parents=True, exist_ok=True)
    hours = np.arange(96)/4.
    state_hours = (np.arange(96)+1)/4.
    methods_order = ('Naive', 'GradMAP')
    phase_colours = ('#448779', '#aa5267', '#527eae')
    voltage_range = (
        min(report['voltage_limits_pu'][0], *(
            float(np.min(methods[name]['traces']['phase_voltage_min'])) for name in methods_order))-.01,
        max(report['voltage_limits_pu'][1], *(
            float(np.max(methods[name]['traces']['phase_voltage_max'])) for name in methods_order))+.01,
    )
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(5.5, 4.15), sharex=True,
            sharey='row', gridspec_kw={'height_ratios': (2.2, 1.)}, layout='constrained')
        for column, name in enumerate(methods_order):
            traces = methods[name]['traces']
            # Render all recorded agents through deterministic typewise block means.
            counts = report['control_counts']
            cuts = np.cumsum([0]+[min(count, 512) for count in counts])
            blocks = [methods[name]['heatmap'][first:last]
                      for first, last in zip(cuts[:-1], cuts[1:])]
            image = axes[0, column].imshow(np.concatenate(blocks[::-1]),
                origin='upper', aspect='auto', extent=(0, 24, 0, 3),
                cmap='RdBu_r', vmin=-1., vmax=1., interpolation='nearest', rasterized=True)
            axes[0, column].set_title('Naive policy' if name == 'Naive' else 'Final GradMAP policy')
            axes[0, column].set_yticks([.5, 1.5, 2.5], ['Battery', 'Heat pump', 'Generator'])
            for boundary in (1, 2):
                axes[0, column].axhline(boundary, color='.25', linewidth=.4)
            axis = axes[1, column]
            lower = np.asarray(traces['phase_voltage_min'])
            upper = np.asarray(traces['phase_voltage_max'])
            for phase, colour in enumerate(phase_colours):
                axis.fill_between(hours, lower[:, phase], upper[:, phase], color=colour, alpha=.12)
                axis.plot(hours, lower[:, phase], color=colour, linewidth=.65)
                axis.plot(hours, upper[:, phase], color=colour, linewidth=.65)
            for bound in report['voltage_limits_pu']:
                axis.axhline(bound, color='.4', linewidth=.65, linestyle='--')
            events = report['methods'][name]['network_violation_steps']['voltage']
            axis.text(.02, .06, f'Voltage violations: {events}/96', transform=axis.transAxes,
                      fontsize=6.5, va='bottom')
            axis.set(xlim=(0, 24), ylim=voltage_range,
                     xticks=[0, 6, 12, 18, 24], xlabel='Time (h)')
            axis.tick_params(axis='y', labelleft=True)
        axes[1, 0].set_ylabel('Voltage range (pu)')
        figure.colorbar(image, ax=axes[0, :], orientation='horizontal', location='top',
                        shrink=.72, aspect=45, label='Applied net power / rated power')
        phase_handles = [Line2D([], [], color=colour, label=f'Phase {phase}')
                         for phase, colour in zip(('A', 'B', 'C'), phase_colours)]
        phase_handles.append(Line2D([], [], color='.4', linestyle='--', label='Voltage limits'))
        figure.legend(handles=phase_handles, ncol=4, loc='outside lower center', frameon=False)
        for index, axis in enumerate(axes.flat):
            axis.text(0., 1.02, f'({chr(97+index)})', transform=axis.transAxes, fontweight='bold')
        save_figure(figure, output, 'dispatch_solution')

        figure, axes = plt.subplots(4, 2, figsize=(5.5, 6.2), sharex=True,
                                   sharey='row', layout='constrained')
        power_colours = {'demand': '#444444', 'solar': '#b58d48', 'battery': '#448779',
                        'heat_pump': '#aa5267', 'gen': '#527eae'}
        for column, name in enumerate(methods_order):
            traces = methods[name]['traces']
            for device_type, colour in power_colours.items():
                axes[0, column].plot(hours, np.asarray(traces['fleet_net_power_kW'][device_type])/1000,
                                     color=colour, linewidth=.8)
            axes[0, column].plot(hours, np.asarray(traces['substation_power_kW'])/1000,
                                 color='.15', linewidth=.8, linestyle='--')
            axes[0, column].set_title(name)
            for row, stem, label in ((1, 'battery_soc', 'Battery SoC'),
                                     (2, 'temperature', 'Indoor temperature (°C)'),
                                     (3, 'generator_fraction', 'Generator power / rating')):
                axis = axes[row, column]
                axis.fill_between(state_hours, traces[stem+'_min'], traces[stem+'_max'],
                                  color='#448779', alpha=.12)
                axis.plot(state_hours, traces[stem+'_mean'], color='#448779', linewidth=1.)
                for sample in np.asarray(traces[stem+'_representatives']).T:
                    axis.plot(state_hours, sample, color='#aa5267', linewidth=.4, alpha=.7)
                if column == 0:
                    axis.set_ylabel(label)
                if stem in ('battery_soc', 'generator_fraction'):
                    axis.set_ylim(-.03, 1.03)
                else:
                    axis.axhline(19., color='.4', linestyle='--', linewidth=.5)
                    axis.axhline(21., color='.4', linestyle='--', linewidth=.5)
                axis.tick_params(axis='y', labelleft=True)
            axes[3, column].set(xlabel='Time (h)', xticks=[0, 6, 12, 18, 24], xlim=(0, 24))
        axes[0, 0].set_ylabel('Fleet net power (MW)')
        handles = [Line2D([], [], color=colour, label=label)
                   for (name, colour), label in zip(power_colours.items(),
                       ('Demand', 'Solar', 'Battery', 'Heat pump', 'Generator'))]
        handles.append(Line2D([], [], color='.15', linestyle='--', label='Substation'))
        figure.legend(handles=handles, ncol=6, loc='outside upper center', frameon=False)
        figure.legend(handles=[Line2D([], [], color='#448779', label='Fleet mean'),
                               Line2D([], [], color='#aa5267', label='Fixed representatives'),
                               Patch(color='#448779', alpha=.12, label='Fleet range')],
                      ncol=3, loc='outside lower center', frameon=False)
        for index, axis in enumerate(axes.flat):
            axis.text(0., 1.02, f'({chr(97+index)})', transform=axis.transAxes, fontweight='bold')
        save_figure(figure, output, 'dispatch_states')

        figure, axes = plt.subplots(2, 2, figsize=(5.5, 3.1), sharex=True,
                                   sharey='row', layout='constrained')
        maximum_violation = max(float(np.max(methods[name]['traces']['network_raw_violation']['voltage']))
                                for name in methods_order)
        axes[0, 0].set_ylim(-.001, max(.001, maximum_violation*1.1))
        for column, name in enumerate(methods_order):
            traces = methods[name]['traces']
            violation = np.asarray(traces['network_raw_violation']['voltage'])
            axes[0, column].step(hours, violation, where='post', color='#448779', linewidth=1.)
            axes[0, column].set_title(name)
            axes[1, column].plot(hours, traces['network_residual'], color='#527eae', linewidth=.8)
            axes[1, column].axhline(1e-8, color='.4', linewidth=.5, linestyle='--')
            axes[1, column].yaxis.set_major_formatter(FormatStrFormatter('%.1e'))
            axes[1, column].set(xlabel='Time (h)', xticks=[0, 6, 12, 18, 24], xlim=(0, 24))
            for axis in axes[:, column]:
                axis.tick_params(axis='y', labelleft=True)
        axes[0, 0].set_ylabel('Voltage violation (pu)')
        axes[1, 0].set_ylabel('PF residual')
        for index, axis in enumerate(axes.flat):
            axis.text(0., 1.02, f'({chr(97+index)})', transform=axis.transAxes, fontweight='bold')
        save_figure(figure, output, 'network_constraints')

    columns = ['method', 'step', 'interval_start_hour', 'state_time_hour']
    scalar_columns = [name for name, value in methods['Naive']['traces'].items()
                      if not isinstance(value, dict) and np.asarray(value).ndim == 1]
    columns += scalar_columns
    nested_columns = [(group, name) for group in ('fleet_net_power_kW', 'network_raw_violation',
                      'network_normalized_violation', 'raw_constraint_events')
                      for name in methods['Naive']['traces'][group]]
    columns += [group+'/'+name for group, name in nested_columns]
    vector_columns = [(name, component) for name in (
        'phase_voltage_min', 'phase_voltage_max', 'battery_soc_representatives',
        'temperature_representatives', 'generator_fraction_representatives')
        for component in range(3)]
    columns += [name+'/'+str(component) for name, component in vector_columns]
    requested_columns = [(name, component) for name in report['device_types'] for component in range(3)]
    columns += ['requested_action/'+name+'/'+str(component) for name, component in requested_columns]
    with (output/'dispatch-timeseries.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for method in methods_order:
            traces = methods[method]['traces']
            for step in range(96):
                row = dict(method=method, step=step+1, interval_start_hour=hours[step],
                           state_time_hour=state_hours[step])
                row.update({name: traces[name][step] for name in scalar_columns})
                row.update({group+'/'+name: traces[group][name][step] for group, name in nested_columns})
                row.update({name+'/'+str(component): traces[name][step][component]
                            for name, component in vector_columns})
                row.update({'requested_action/'+name+'/'+str(component):
                            traces['requested_action_representatives'][name][step][component]
                            for name, component in requested_columns})
                writer.writerow(row)
    proof = dict(source_dispatch_sha256=hashlib.sha256((directory/'result.json').read_bytes()).hexdigest(),
        plot_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        agents=report['agents'], recorded_steps_per_method=96,
        episode=report['episode'], day_selection=report.get('day_selection'),
        heatmap_scope=report['heatmap_scope'], power_sign=report['power_sign'],
        state_scope=report['state_scope'],
        state_timing='Post-transition states at .25,...,24h; applied powers and PF correspond to intervals starting0,...,23.75h.',
        fleet_power_scope=(
            'Control-device contributions plus network-owned demand and solar at the meters; substation additionally includes independent feeder base demand and network losses.'
            if report.get('passive_meter_profiles', False) else
            'Agent-attached device contributions; substation additionally includes independent feeder base demand and network losses.'),
        battery_soc_mean_scope='Sum of stored energy divided by sum of capacity.',
        artifacts={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in output.iterdir() if p.suffix in ('.pdf', '.png', '.csv')})
    (output/'dispatch-figure-verification.json').write_text(json.dumps(proof, indent=2)+'\n')
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dispatch', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(plot_dispatch(args.dispatch, args.output)))


if __name__ == '__main__':
    main()
