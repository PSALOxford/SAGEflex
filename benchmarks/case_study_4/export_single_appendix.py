"""Write the corrected single-feeder appendix from immutable measured records."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


FAMILIES = ('soc_step', 'soc_end', 'temp_step', 'temp_end', 'gen_ramp', 'voltage')
FAMILY_LABELS = ('SOC step', 'SOC end', 'Temp. step', 'Temp. end', 'Ramp', 'Voltage')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def number(value):
    """Display seven significant digits; the linked records retain full precision."""
    rendered = format(float(value), '.7g')
    if 'e' in rendered:
        mantissa, exponent = rendered.split('e')
        return '$' + mantissa + r'\times10^{' + str(int(exponent)) + '}$'
    return '$' + rendered + '$' if rendered.startswith('-') else rendered


def text(value):
    return str(value).translate(str.maketrans({
        '&': r'\&', '%': r'\%', '_': r'\_', '#': r'\#', '$': r'\$',
    }))


def trace_arrays(document):
    """Read the recorded dtype and shape, including float32 device reductions."""
    if 'array' in document:
        array = document['array']
        return np.asarray(array['values'], dtype=array['dtype']).reshape(array['shape'])
    return {name: trace_arrays(payload) for name, payload in document.items()}


def long_table(caption, label, headers, rows, specification):
    """Emit one row for each recorded update, day, family, or physical interval."""
    header = ' & '.join(headers) + r' \\'
    lines = [
        r'\begingroup', r'\setlength{\tabcolsep}{2pt}',
        r'\renewcommand{\arraystretch}{1.03}', r'\fontsize{7}{8.2}\selectfont',
        r'\begin{longtable}{' + specification + '}',
        r'\caption{' + caption + r'}\label{' + label + r'}\\',
        r'\toprule', header, r'\midrule', r'\endfirsthead',
        r'\multicolumn{' + str(len(headers)) + r'}{l}{\textit{Table \ref{' + label + r'} continued}}\\',
        r'\toprule', header, r'\midrule', r'\endhead',
        r'\midrule\multicolumn{' + str(len(headers)) + r'}{r}{\textit{Continued on next page}}\\',
        r'\endfoot', r'\bottomrule', r'\endlastfoot',
    ]
    for index, row in enumerate(rows, 1):
        assert len(row) == len(headers)
        lines += [f'% measured-row {label} {index}', ' & '.join(row) + r' \\']
    return '\n'.join([*lines, r'\end{longtable}', r'\endgroup', ''])


def export_appendix(records, output):
    output.mkdir(parents=True)
    manifest_path = records/'MANIFEST.json'
    original_manifest_sha = sha256(manifest_path)
    manifest = read_json(manifest_path)['files']
    for relative, description in manifest.items():
        assert sha256(records/relative) == description['sha256']
    training = read_json(records/'gradmap/result.json')
    protocol = read_json(records/'gradmap/protocol.json')
    metrics = read_rows(records/'gradmap/metrics.jsonl')
    paired = read_rows(records/'paired-naive/updates.jsonl')
    naive_days = read_rows(records/'paired-naive/episodes.jsonl')
    hardware = read_json(records/'hardware.json')
    provenance = read_json(records/'provenance.json')
    audit = read_json(records/'paired-audit.json')
    dispatch_report = read_json(records/'dispatch-training-day120/result.json')
    evaluations = {method: read_json(records/f'{directory}/final-test.json')['evaluation']
                   for method, directory in (('Naive', 'naive'), ('GradMAP', 'gradmap'))}
    episodes = {method: evaluation['per_seed'][0]['episodes']
                for method, evaluation in evaluations.items()}
    traces = {method: trace_arrays(read_json(
        records/f'dispatch-training-day120/{method.lower()}/timeseries.json'))
        for method in ('Naive', 'GradMAP')}
    assert len(metrics) == len(paired) == 200 and len(naive_days) == 1000
    assert training['global_batch'] == 5 and training['agents'] == 8500
    assert protocol['split_episode_ids']['train'] == list(range(365))
    assert protocol['split_episode_ids']['test'] == list(range(365, 396))
    cost_index = training['metric_names'].index('cost')
    voltage_index = training['metric_names'].index('vio_voltage')
    tables = []
    fragments = []

    def add_table(name, caption, headers, rows, specification, sources):
        label = 'app:cs4-single-' + name
        fragments.append(long_table(caption, label, headers, rows, specification))
        tables.append(dict(name=name, label=label, rows=len(rows), columns=len(headers),
            source_files=sources))

    training_rows = []
    for index, (metric, baseline) in enumerate(zip(metrics, paired, strict=True)):
        assert metric['update'] == baseline['update'] == index+1
        assert metric['source_block_ids'] == baseline['source_block_ids']
        assert baseline['gradmap_cost'] == metric['metric_values'][cost_index]
        assert baseline['cost_difference'] == baseline['gradmap_cost']-baseline['naive_cost']
        training_rows.append([
            str(index+1), ', '.join(map(str, metric['source_block_ids'])), str((index+1)*5*96),
            number(baseline['gradmap_cost']), number(baseline['naive_cost']),
            number(baseline['cost_difference']), number(metric['metric_values'][voltage_index]),
        ])
    add_table('training', 'All 200 committed updates of the single-feeder run. '
        'The five source-day IDs retain their batch order. Costs are GBP/day, each computed as the '
        'saved float32 mean over five complete 96-step training trajectories; '
        r'$C_{\rm G}-C_0$ is GradMAP minus the same-batch naive cost, so lower is better. '
        r'$\nu_v$ is the public normalized voltage-violation magnitude, accumulated over each trajectory '
        'and averaged over the batch; it is not an event rate or the device-family aggregate. '
        'Training metrics describe the trajectories used by each update, not a separate evaluation of its updated weights.',
        ['Update', 'Ordered source days', 'Env steps', r'$C_{\rm G}$', r'$C_0$',
         r'$C_{\rm G}-C_0$', r'$\nu_v$'], training_rows, r'rp{.24\linewidth}rrrrr',
        ['gradmap/metrics.jsonl', 'paired-naive/updates.jsonl'])
    training_tex = fragments.pop()

    with (output/'naive-episodes.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            'update', 'environment_index', 'source_block_id', 'naive_cost_gbp_per_day'])
        writer.writeheader()
        writer.writerows(dict(update=day['update'], environment_index=day['environment_index'],
            source_block_id=day['source_block_id'], naive_cost_gbp_per_day=day['naive_cost'])
            for day in naive_days)

    paired_tests = []
    test_rows = []
    for baseline, learned in zip(episodes['Naive'], episodes['GradMAP'], strict=True):
        assert baseline['source_block_id'] == learned['source_block_id']
        day = baseline['source_block_id']
        assert 365 <= day < 396
        zero, policy = baseline['global_constraints']['voltage'], learned['global_constraints']['voltage']
        difference = learned['economic_cost']-baseline['economic_cost']
        paired_tests.append(dict(source_day=day, naive_cost=baseline['economic_cost'],
            gradmap_cost=learned['economic_cost'], cost_difference=difference,
            naive_voltage_events=zero['violation_events'], gradmap_voltage_events=policy['violation_events'],
            naive_normalized_voltage=zero['normalized_cumulative_magnitude'],
            gradmap_normalized_voltage=policy['normalized_cumulative_magnitude']))
        test_rows.append([str(day), number(baseline['economic_cost']), number(learned['economic_cost']),
            number(difference), str(zero['violation_events'])+'/96', str(policy['violation_events'])+'/96',
            number(zero['normalized_cumulative_magnitude']), number(policy['normalized_cumulative_magnitude'])])
    assert [row['source_day'] for row in paired_tests] == list(range(365, 396))
    add_table('test-costs', 'All 31 chronological held-out days, each reset independently to the nominal state '
        'and evaluated with the final reloaded policy. N denotes naive controls and G denotes GradMAP. '
        'Costs and signed differences are GBP/day. A voltage event means that at least one constrained node '
        'violates a voltage bound in an applicable transition; the denominator is 96 transitions, not a count of nodes. '
        r'The last two columns are normalized magnitudes $\nu_v$, not event frequencies.',
        ['Source day', r'$C_0$', r'$C_{\rm G}$', r'$C_{\rm G}-C_0$',
         r'\shortstack{N voltage\\events}', r'\shortstack{G voltage\\events}',
         r'$\nu_{v,0}$', r'$\nu_{v,{\rm G}}$'], test_rows, 'rrrrrrrr',
        ['gradmap/final-test.json', 'naive/final-test.json'])
    test_tex = fragments.pop()

    family_rows = []
    for index in range(31):
        for family, label in zip(FAMILIES, FAMILY_LABELS, strict=True):
            scope = 'global_constraints' if family == 'voltage' else 'agent_constraints'
            for method, short in (('Naive', 'N'), ('GradMAP', 'G')):
                episode = episodes[method][index]
                kpi = episode[scope][family]
                family_rows.append([str(episode['source_block_id']), short, label,
                    str(kpi['applicable_events']), str(kpi['violation_events']),
                    number(100*kpi['frequency']), number(kpi['cumulative_magnitude']),
                    number(kpi['normalized_cumulative_magnitude'])])
    assert len(family_rows) == 372
    add_table('test-families', 'Every held-out day, method and constraint family (372 rows). '
        'Rates are 100 times events divided by applicable events. Raw sums retain family units: '
        r'SOC uses kWh, temperature uses $^\circ$C, generator ramp uses kW, and voltage uses pu; '
        r'$\nu$ is the stored normalized cumulative magnitude. '
        'SOC-step, temperature-step and generator-ramp events use the public requested-command margins '
        'before safe clipping. Terminal events use end-state targets. These are distinct diagnostics and '
        'do not establish overall feasibility. N is naive and G is GradMAP.',
        ['Day', 'Method', 'Family', 'Applies', 'Events', r'Rate (\%)', 'Raw sum', r'$\nu$'],
        family_rows, 'rllrrrrr', ['gradmap/final-test.json', 'naive/final-test.json'])
    families_tex = fragments.pop()

    seasonal_rows, seasonal_summary = [], []
    workflow = read_json(records/'workflow.json')
    for diagnostic in workflow['debug_days']:
        day = diagnostic['source_day']
        with np.load(records/f'naive-training-day-{day}.npz') as archive:
            assert len(archive['cost']) == 96 and archive['converged'].all()
            cost = float(np.sum(archive['cost'], dtype=np.float64))
            low, high = float(np.min(archive['voltage_min'])), float(np.max(archive['voltage_max']))
            events = int(np.count_nonzero(archive['voltage_violation'] > 1e-8))
            raw = float(np.sum(archive['voltage_violation'], dtype=np.float64))
            normalized = float(np.sum(archive['voltage_normalized'], dtype=np.float64))
        assert cost == diagnostic['cost'] and events == diagnostic['voltage_violating_steps']
        seasonal_summary.append(dict(source_day=day, naive_cost=cost, voltage_min=low,
            voltage_max=high, voltage_events=events, raw_voltage_sum=raw,
            normalized_voltage_magnitude=normalized))
        seasonal_rows.append([str(day), number(cost), number(low), number(high),
            str(events)+'/96', number(raw), number(normalized)])
    add_table('seasonal', 'Seven predeclared training-day stress checks under naive controls, each with '
        'a nominal reset and all 96 transitions completed. Costs are GBP/day; extrema are over all three '
        'recorded phase ranges and all transitions. Event counts refer to transitions with any constrained-node '
        'violation. Raw voltage sums are in pu; normalized magnitudes are dimensionless. '
        'These training diagnostics are not held-out performance measurements.',
        ['Day', r'$C_0$', r'$V_{\min}$', r'$V_{\max}$', 'Voltage events',
         'Raw sum (pu)', r'$\nu_v$'], seasonal_rows, 'rrrrrrr',
        ['workflow.json']+[f'naive-training-day-{day}.npz' for day in (0,60,120,180,240,300,364)])
    seasonal_tex = fragments.pop()

    network_rows, fleet_rows, state_tables = [], [], {}
    for step in range(96):
        columns = [str(step+1), number(step/4)]
        zero, policy = traces['Naive'], traces['GradMAP']
        zero_cost, policy_cost = float(zero['cost'][step]), float(policy['cost'][step])
        columns += [number(zero_cost), number(policy_cost), number(policy_cost-zero_cost)]
        for series in (zero, policy):
            low, high = np.min(series['phase_voltage_min'][step]), np.max(series['phase_voltage_max'][step])
            columns.append('['+number(low)+', '+number(high)+']')
        columns += [number(series['network_normalized_violation']['voltage'][step])
                    for series in (zero, policy)]
        network_rows.append(columns)
        np.testing.assert_array_equal(zero['fleet_net_power_kW']['demand'][step],
                                      policy['fleet_net_power_kW']['demand'][step])
        np.testing.assert_array_equal(zero['fleet_net_power_kW']['solar'][step],
                                      policy['fleet_net_power_kW']['solar'][step])
        fleet = [str(step+1), number(step/4),
            number(zero['fleet_net_power_kW']['demand'][step]),
            number(zero['fleet_net_power_kW']['solar'][step])]
        for device in ('battery', 'heat_pump', 'gen'):
            fleet += [number(traces[method]['fleet_net_power_kW'][device][step])
                      for method in ('Naive', 'GradMAP')]
        fleet += [number(traces[method]['substation_power_kW'][step])
                  for method in ('Naive', 'GradMAP')]
        fleet_rows.append(fleet)
    dispatch_sources = ['dispatch-training-day120/result.json']+[
        f'dispatch-training-day120/{method}/timeseries.json' for method in ('naive', 'gradmap')]
    add_table('dispatch-network', 'All 96 paired intervals of the fixed training-day-120 illustration. '
        'N is naive and G is the final policy, with identical nominal resets and evaluation random streams. '
        'Costs and their signed differences are GBP per 15-minute transition, not daily averages. '
        'Voltage intervals combine the minima and maxima of the three phase ranges in pu. '
        r'The two $\nu_v$ columns are the actual public normalized voltage magnitudes for that transition, '
        'not event rates. The heatmaps and network data are illustrative training-day dispatch, not held-out performance.',
        ['Step', r'$h_{\rm start}$', r'$c_0$', r'$c_{\rm G}$', r'$c_{\rm G}-c_0$',
         'N voltage range', 'G voltage range', r'$\nu_{v,0}$', r'$\nu_{v,{\rm G}}$'],
        network_rows, 'rrrrrccrr', dispatch_sources)
    dispatch_tex = fragments.pop()
    add_table('dispatch-power', 'All 96 fleet-power pairs on the same training-day-120 illustration (kW). '
        'D and S are shared demand and solar profiles; the other columns show naive N and GradMAP G. '
        'Import is positive, so solar and generator contributions are negative. B is battery and HP is heat pump. '
        'Substation power additionally includes independent feeder base demand and network losses; '
        'it need not equal the sum of these agent-meter contributions. '
        'No agent or environment execution chunks are used.',
        ['Step', r'$h$', 'D', 'S', r'B$_{\rm N}$', r'B$_{\rm G}$',
         r'HP$_{\rm N}$', r'HP$_{\rm G}$', r'Gen$_{\rm N}$', r'Gen$_{\rm G}$',
         r'Sub$_{\rm N}$', r'Sub$_{\rm G}$'], fleet_rows, 'rrrrrrrrrrrr', dispatch_sources)
    power_tex = fragments.pop()
    states_tex = []
    for method, short in (('Naive', 'naive'), ('GradMAP', 'gradmap')):
        series = traces[method]
        rows = []
        for step in range(96):
            row = [str(step+1), number((step+1)/4)]
            for stem in ('battery_soc', 'temperature', 'generator_fraction'):
                row += [number(series[stem+'_'+statistic][step])
                        for statistic in ('min', 'mean', 'max')]
            rows.append(row)
        state_tables[method] = rows
        add_table('dispatch-states-'+short, method+' physical states after every transition on the '
            'training-day-120 illustration. SoC is a fraction; its reported mean is total stored energy '
            r'divided by total battery capacity. Temperature is in $^\circ$C. Generator fraction is '
            'positive applied production divided by rated power, unlike the negative import-positive '
            'generator contribution in the heatmap. Minima and maxima cover every device of each type; '
            'the other means follow the recorded public aggregation. All values are retained as measured.',
            ['Step', r'$h_{\rm end}$', r'SoC$_{\min}$', r'SoC$_{\rm mean}$', r'SoC$_{\max}$',
             r'$T_{\min}$', r'$T_{\rm mean}$', r'$T_{\max}$',
             r'Gen$_{\min}$', r'Gen$_{\rm mean}$', r'Gen$_{\max}$'],
            rows, 'rrrrrrrrrrr', dispatch_sources)
        states_tex.append(fragments.pop())

    aggregates = {method: evaluation['aggregate'] for method, evaluation in evaluations.items()}
    difference = aggregates['GradMAP']['economic_cost_mean']-aggregates['Naive']['economic_cost_mean']
    overview = r"""
\subsection{Corrected single IEEE8500 experiment}
\label{app:cs4-single-complete}
This appendix reports one IEEE8500 feeder with 8,500 agents and exactly one controllable physical device per agent
(2,834 batteries, 2,833 heat pumps and 2,833 generators). Passive demand and solar are meter profiles.
The capacity scale is $0.012(100000/8500)=0.1411764705882353$; physical voltage limits remain 0.9 and 1.1 pu.
The public device equations, training-only preprocessing and chronological 365/31-day train/test split are retained.
Source-day IDs below are zero-based dataset indices.
There is one training seed (42), episode-order seed 4242 and evaluation seed 12387. The run commits 200 fresh GradMAP
updates, 80 proximal Adam steps per update, 16,000 Adam steps in total, and $B=5$ complete 96-step environments
per update (96,000 environment transitions). No validation-set selection is used.
These single-feeder results are distinct from the separate 120-feeder experiment with a 370-update, $B=1$ budget;
the latter is not reported or inferred here.

\paragraph{Cost and constraint conventions.}
All cost differences are GradMAP minus naive in GBP, so lower is better and negative means lower GradMAP cost.
No percentage normalization, absolute value or clipping is applied. A training cost is the saved float32 mean
of five float32 trajectory sums on the exact same ordered training days and reset/step random streams as the learner.
The public training voltage metric is the batch mean of accumulated normalized global voltage magnitudes;
it is not an event rate and is not the sum of the five device-constraint families.
Held-out days use nominal independent resets and the final reloaded policy.
Nonzero device and voltage events remain, so these results do not guarantee feasibility or generalization across seeds.

\paragraph{Hardware and data availability.}
Training, held-out evaluation and the paired training baseline use an NVIDIA RTX PRO 5000 Blackwell (48 GB).
The day-120 dispatch replay uses an NVIDIA RTX A6000 (48 GB). The CPU model, AMD EPYC 7453 28-Core Processor,
comes from a later controller-host inventory; it was not captured separately by the original single-feeder runtime.
Full-precision scalar records, complete dispatch arrays and the 1,000 per-environment naive costs are available
in the accompanying records. The paper compares batch means because per-environment GradMAP costs were not saved.
Tables display seven significant digits; the immutable machine records retain full precision.
"""
    mean_text = (
        '\nThe 31 held-out days have mean costs '+number(aggregates['Naive']['economic_cost_mean'])+
        ' GBP/day for naive controls and '+number(aggregates['GradMAP']['economic_cost_mean'])+
        ' GBP/day for GradMAP, giving a signed mean difference of '+number(difference)+
        ' GBP/day. Voltage events are '+
        str(aggregates['Naive']['global_constraints']['voltage']['violation_events'])+
        '/2976 for naive controls and '+
        str(aggregates['GradMAP']['global_constraints']['voltage']['violation_events'])+
        '/2976 for GradMAP. The denominator counts all applicable network transitions; the numerator counts transitions with at least one constrained-node violation, not violating nodes.\n')
    figures = r"""
\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/cs4-single/gradmap_training.pdf}
\caption{Single IEEE8500, 8,500 one-device agents, $B=5$, seed 42.
Top: the signed GradMAP-minus-naive daily cost averaged over five complete 96-step trajectories.
Bottom: only the public normalized voltage-violation magnitude reported by those updates.
Faint curves show every update; thick curves are 10-update trailing means.
There is no repeated time axis or device-family aggregate.
GPU: NVIDIA RTX PRO 5000 Blackwell (48 GB); CPU: AMD EPYC 7453 28-Core Processor from later controller inventory.}
\label{fig:cs4-single-training}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=\linewidth]{figures/cs4-single/dispatch_solution.pdf}
\caption{Single IEEE8500, final policy from the 200-update, $B=5$, seed-42 run.
This is a fixed training-day-120 pressure illustration, not held-out performance or checkpoint selection.
The replay uses one complete 96-step environment, with all 8,500 agents executing together.
Heatmaps show actual signed control-device power divided by rating, using fixed typewise display means;
phase bands show actual network voltage extrema with the unchanged 0.9/1.1 pu limits.
Naive and GradMAP have 36/96 and 28/96 voltage-event transitions, respectively, so remaining violations are explicit.
GPU: NVIDIA RTX A6000 (48 GB); CPU model: AMD EPYC 7453 28-Core Processor from later controller inventory.}
\label{fig:cs4-single-dispatch}
\end{figure}
"""
    fragment = '\n'.join([overview, mean_text, figures,
        r'\subsubsection{Every committed training update}', training_tex,
        r'\subsubsection{All held-out days and constraint families}', test_tex, families_tex,
        r'\subsubsection{Predeclared seasonal training diagnostics}', seasonal_tex,
        r'\subsubsection{The complete illustrative dispatch trajectory}', dispatch_tex, power_tex,
        *states_tex])
    fragment_path = output/'single8500_appendix.tex'
    fragment_path.write_text(fragment)
    assert fragment.count('% measured-row ') == sum(table['rows'] for table in tables)
    source_inputs = sorted({source for table in tables for source in table['source_files']} | {
        'MANIFEST.json', 'hardware.json', 'provenance.json', 'paired-audit.json',
        'gradmap/result.json', 'gradmap/protocol.json', 'paired-naive/episodes.jsonl'})
    summary = dict(
        scope='Completed corrected single IEEE8500,8500one-device agents,B5,seed42; separate from formal120-feeder370/B1.',
        record_manifest_sha256=original_manifest_sha,
        training=dict(updates=200, batch=5, steps_per_episode=96, environment_steps=96000,
            adam_steps=16000, paired_naive_episodes=1000,
            voltage_metric='Public accumulated normalized global voltage magnitude averaged over the batch, not event frequency.',
            cost_difference='GradMAP minus same-batch naive GBP/day; lower is better.'),
        test=dict(days=31, source_days=[365,396], intervals='half-open',
            mean_cost_difference_gbp_per_day=difference, aggregates=aggregates,
            paired_costs=paired_tests),
        seasonal_training_diagnostics=seasonal_summary,
        dispatch=dict(source_day=120, split='train', steps_per_method=96,
            methods=dispatch_report['methods'], scope=dispatch_report['day_selection']+
            ' Illustration only; not held-out performance or checkpoint selection.'),
        hardware=dict(cpu_model=hardware['controller_observation']['cpu_model'],
            cpu_scope=hardware['controller_observation']['scope'],
            training_gpu=hardware['recorded_training_runtime']['jax']['devices'],
            dispatch_gpu=hardware['recorded_dispatch_runtime']['jax']['devices']),
        table_manifest=tables, total_table_rows=sum(table['rows'] for table in tables),
        naive_episode_artifact_rows=len(naive_days),
        source_inputs={source:sha256(records/source) for source in source_inputs},
        figures=['figures/cs4-single/gradmap_training.pdf', 'figures/cs4-single/dispatch_solution.pdf'],
        limitations=dict(single_training_seed=True, residual_constraints_remain=True,
            full_source_prelaunch_attestation=False, source_reference_scope=provenance['source_scope'],
            batch_mean_cpu_reaverage_max_difference_gbp=audit['batch_mean_max_difference_from_cpu_float32_jax']),
        exporter_sha256=sha256(Path(__file__)))
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    assert sha256(manifest_path) == original_manifest_sha
    for relative, description in manifest.items():
        assert sha256(records/relative) == description['sha256']
    outputs = {path.name:dict(bytes=path.stat().st_size, sha256=sha256(path))
               for path in sorted(output.iterdir()) if path.is_file()}
    result = dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
        input_record_manifest_sha256=original_manifest_sha, original_records_unchanged=True,
        outputs=outputs, table_rows=summary['total_table_rows'],
        naive_episode_artifact_rows=1000, scientific_scope=summary['scope'])
    (output/'MANIFEST.json').write_text(json.dumps(result, indent=2)+'\n')
    return dict(output=str(output), table_rows=summary['total_table_rows'],
        tables=len(tables), manifest_sha256=sha256(output/'MANIFEST.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_appendix(args.records, args.output)))


if __name__ == '__main__':
    main()
