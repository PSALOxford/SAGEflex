"""Write complete corrected million-device tables from the frozen F120 records."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from benchmarks.case_study_4.export_single_appendix import long_table, number, trace_arrays


def read(path):
    return json.loads(path.read_text())


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def export_appendix(records, output):
    output.mkdir(parents=True)
    original_manifest = sha256(records/'MANIFEST.json')
    manifest = read(records/'MANIFEST.json')['files']
    for name, description in manifest.items():
        assert sha256(records/name) == description['sha256']
    training = read(records/'gradmap/result.json')
    workflow = read(records/'workflow.json')
    metrics = read_rows(records/'gradmap/metrics.jsonl')
    naive = read_rows(records/'paired-naive/updates.jsonl')
    baseline_report = read(records/'paired-naive/result.json')
    assert len(metrics) == len(naive) == 370 and training['agents'] == 1_020_000
    dispatch = read(records/'dispatch/result.json')
    assert workflow['phase'] == dispatch['phase'] == 'complete'
    evaluations = {method:read(records/folder/'final-test.json')['evaluation']
                   for method, folder in (('Naive', 'naive'), ('GradMAP', 'gradmap'))}
    episodes = {method:value['per_seed'][0]['episodes'] for method,value in evaluations.items()}
    aggregates = {method:value['aggregate'] for method,value in evaluations.items()}
    traces = {method:trace_arrays(read(records/'dispatch'/method.lower()/'timeseries.json'))
              for method in ('Naive', 'GradMAP')}
    hardware = read(records/'hardware.json')
    comparison = read(records/'physical-comparison.json')
    table_manifest, chunks = [], []

    def add(name, caption, headers, rows, specification, sources):
        label = 'app:cs4-million-' + name
        chunks.append(long_table(caption, label, headers, rows, specification))
        table_manifest.append(dict(name=name, label=label, rows=len(rows), columns=len(headers),
            source_files=sources))

    cost_index = training['metric_names'].index('cost')
    voltage_index = training['metric_names'].index('vio_voltage')
    rows = []
    for index, (metric, baseline) in enumerate(zip(metrics, naive, strict=True)):
        assert metric['update'] == baseline['update'] == index+1
        assert metric['source_block_ids'] == baseline['source_block_ids']
        assert baseline['cost_difference'] == metric['metric_values'][cost_index]-baseline['naive_cost']
        rows.append([str(index+1), str(metric['source_block_ids'][0]), str((index+1)*96),
            number(metric['metric_values'][cost_index]), number(baseline['naive_cost']),
            number(baseline['cost_difference']), number(metric['metric_values'][voltage_index])])
    add('training', 'All 370 fresh training rollouts of the actual corrected 120-feeder run, '
        '1,020,000 independently parameterized one-device agents and $B=1$. '
        'Source days are zero-based. Costs are full-population GBP/day; the signed difference is GradMAP minus '
        'the original-key, same-day naive reference. Every cost and voltage metric is measured on the fresh '
        'rollout before its 80 parameter updates. The public normalized voltage magnitude is defined in the text '
        'and includes both lower- and upper-bound excesses.',
        ['Update', 'Source day', 'Env steps', r'$C_{\rm G}$', r'$C_0$',
         r'$C_{\rm G}-C_0$', r'$\nu_v$'], rows, 'rrrrrrr',
        ['gradmap/metrics.jsonl', 'paired-naive/updates.jsonl'])
    training_tex = chunks.pop()

    paired_test, test_rows = [], []
    for index, (zero, learned) in enumerate(zip(episodes['Naive'], episodes['GradMAP'], strict=True)):
        day = zero['source_block_id']
        assert day == learned['source_block_id'] == 365+index
        n, g = zero['global_constraints']['voltage'], learned['global_constraints']['voltage']
        difference = learned['economic_cost']-zero['economic_cost']
        paired_test.append(dict(source_day=day, naive_cost=zero['economic_cost'],
            gradmap_cost=learned['economic_cost'], cost_difference=difference,
            naive_voltage_events=n['violation_events'], gradmap_voltage_events=g['violation_events']))
        test_rows.append([str(day), number(zero['economic_cost']), number(learned['economic_cost']),
            number(difference), str(n['violation_events'])+'/96', str(g['violation_events'])+'/96',
            number(n['normalized_cumulative_magnitude']), number(g['normalized_cumulative_magnitude'])])
    add('test-costs', 'Every chronological held-out day under naive N and the final reloaded GradMAP G policy. '
        'All costs and signed differences are GBP/day for the full population. Voltage-event denominators are all '
        '96 applicable network transitions; a numerator event means any constrained node violates a bound. '
        r'The $\nu_v$ columns are episode-normalized magnitudes, not event frequencies. '
        'Testing uses nominal independent resets and does not select a checkpoint.',
        ['Day', r'$C_0$', r'$C_{\rm G}$', r'$C_{\rm G}-C_0$',
         r'\shortstack{N voltage\\events}', r'\shortstack{G voltage\\events}',
         r'$\nu_{v,0}$', r'$\nu_{v,{\rm G}}$'], test_rows, 'rrrrrrrr',
        ['naive/final-test.json', 'gradmap/final-test.json'])
    test_tex = chunks.pop()

    families = [('soc_step', 'SOC step'), ('soc_end', 'SOC end'),
                ('temp_step', 'Temp. step'), ('temp_end', 'Temp. end'),
                ('gen_ramp', 'Ramp'), ('voltage', 'Voltage')]
    rows = []
    for index in range(31):
        for family, label in families:
            scope = 'global_constraints' if family == 'voltage' else 'agent_constraints'
            for method, short in (('Naive', 'N'), ('GradMAP', 'G')):
                day = episodes[method][index]
                kpi = day[scope][family]
                rows.append([str(day['source_block_id']), short, label,
                    str(kpi['applicable_events']), str(kpi['violation_events']),
                    number(100*kpi['frequency']), number(kpi['cumulative_magnitude']),
                    number(kpi['normalized_cumulative_magnitude'])])
    add('test-families', 'All 372 held-out day, method and constraint-family combinations. '
        'N is naive and G is GradMAP. Percentages are events divided by applicable events. '
        r'Raw event sums retain the stored family units (SOC: kWh; temperature: $^\circ$C; ramp: kW; voltage: pu); '
        r'$\nu$ is the stored normalized cumulative magnitude. Step SOC, temperature and ramp use requested-command '
        'margins before safe clipping; terminal families use end-state targets. Remaining events preclude '
        'an overall feasibility claim.',
        ['Day', 'Method', 'Family', 'Applies', 'Events', r'Rate (\%)', 'Raw sum', r'$\nu$'],
        rows, 'rllrrrrr', ['naive/final-test.json', 'gradmap/final-test.json'])
    families_tex = chunks.pop()

    with np.load(records/'single-feeder-stress.npz') as source, np.load(records/'repeated-feeder-stress.npz') as full:
        reference = {name:source[name] for name in source.files}
        repeated = {name:full[name] for name in full.files}
    assert len(reference['cost']) == len(repeated['cost']) == 96
    per_feeder_cost = repeated['cost']/120
    cost_delta = per_feeder_cost-reference['cost']
    envelope_error = np.maximum(np.max(np.abs(repeated['voltage_min']-reference['voltage_min']), axis=1),
                                np.max(np.abs(repeated['voltage_max']-reference['voltage_max']), axis=1))
    rows = []
    for step in range(96):
        rows.append([str(step+1), number(step/4),
            '['+number(np.min(reference['voltage_min'][step]))+', '+number(np.max(reference['voltage_max'][step]))+']',
            '['+number(np.min(repeated['voltage_min'][step]))+', '+number(np.max(repeated['voltage_max'][step]))+']',
            number(envelope_error[step]), number(reference['cost'][step]),
            number(per_feeder_cost[step]), number(cost_delta[step])])
    assert float(envelope_error.max()) == comparison['voltage_range_max_abs_difference_pu']
    assert float(np.abs(cost_delta).max()) == comparison['cost_max_per_step_difference_per_feeder_gbp']
    add('physical-replication', 'All 96 pretraining naive intervals on source day 120, on the same GPU. '
        'S is the 8,500-agent reference and F is the complete 120-feeder environment. Voltage ranges are pu; '
        'the error is the largest absolute discrepancy among all three recorded phase minima and maxima '
        'at that interval, not a pointwise comparison of every node. Costs are GBP/interval and F is divided '
        'by 120 in the original float32 check; the signed per-feeder difference is retained without repair.',
        ['Step', r'$h$', 'S voltage range', 'F voltage range', 'Error (pu)',
         r'$c_{\rm S}$', r'$c_{\rm F}/120$', r'$\Delta c$'], rows, 'rrccrrrr',
        ['single-feeder-stress.npz', 'repeated-feeder-stress.npz', 'physical-comparison.json'])
    physical_tex = chunks.pop()

    network_rows, power_rows = [], []
    for step in range(96):
        n, g = traces['Naive'], traces['GradMAP']
        row = [str(step+1), number(step/4), number(n['cost'][step]), number(g['cost'][step]),
               number(float(g['cost'][step])-float(n['cost'][step]))]
        for trace in (n, g):
            row.append('['+number(np.min(trace['phase_voltage_min'][step]))+', '+
                       number(np.max(trace['phase_voltage_max'][step]))+']')
        row += [number(trace['network_normalized_violation']['voltage'][step]) for trace in (n, g)]
        network_rows.append(row)
        for name in ('demand', 'solar'):
            np.testing.assert_array_equal(n['fleet_net_power_kW'][name][step], g['fleet_net_power_kW'][name][step])
        power = [str(step+1), number(step/4), number(n['fleet_net_power_kW']['demand'][step]),
                 number(n['fleet_net_power_kW']['solar'][step])]
        for device in ('battery', 'heat_pump', 'gen'):
            power += [number(trace['fleet_net_power_kW'][device][step]) for trace in (n, g)]
        power += [number(trace['substation_power_kW'][step]) for trace in (n, g)]
        power_rows.append(power)
    dispatch_sources = ['dispatch/result.json', 'dispatch/naive/timeseries.json', 'dispatch/gradmap/timeseries.json']
    add('dispatch-network', 'All 96 intervals of the actual full-population training-day-120 illustration. '
        'N is naive and G is the final policy. Costs are GBP per 15-minute interval; signed differences are '
        'GradMAP minus naive. Voltage intervals contain extrema across the three phase ranges. '
        r'The $\nu_v$ columns retain each transition contribution to the public episode-normalized magnitude. '
        'This illustration is not held-out performance and does not select weights.',
        ['Step', r'$h_{\rm start}$', r'$c_0$', r'$c_{\rm G}$', r'$c_{\rm G}-c_0$',
         'N voltage range', 'G voltage range', r'$\nu_{v,0}$', r'$\nu_{v,{\rm G}}$'],
        network_rows, 'rrrrrccrr', dispatch_sources)
    dispatch_tex = chunks.pop()
    add('dispatch-power', 'All 96 full-population power pairs on the same illustrative day (kW). '
        'D and S are the common demand and solar profiles; B, HP and Gen are battery, heat pump and generator '
        'contributions under naive N and GradMAP G. Import is positive, so solar and generator production '
        'are negative. Substation power additionally includes independent feeder base demand and network losses. '
        'Every interval solves all 1,020,000 agents and all feeder copies together.',
        ['Step', r'$h$', 'D', 'S', r'B$_{\rm N}$', r'B$_{\rm G}$', r'HP$_{\rm N}$', r'HP$_{\rm G}$',
         r'Gen$_{\rm N}$', r'Gen$_{\rm G}$', r'Sub$_{\rm N}$', r'Sub$_{\rm G}$'],
        power_rows, 'rrrrrrrrrrrr', dispatch_sources)
    power_tex = chunks.pop()
    state_tex = []
    for method, short in (('Naive', 'naive'), ('GradMAP', 'gradmap')):
        trace = traces[method]
        rows = []
        for step in range(96):
            row = [str(step+1), number((step+1)/4)]
            for stem in ('battery_soc', 'temperature', 'generator_fraction'):
                row += [number(trace[stem+'_'+stat][step]) for stat in ('min', 'mean', 'max')]
            rows.append(row)
        add('dispatch-states-'+short, method+' physical summaries after all 96 transitions of the same illustration. '
            'SoC is a fraction and its mean is total stored energy divided by total battery capacity. '
            r'Temperature is $^\circ$C. Generator fraction is positive applied production/rating; '
            'the signed import-positive generator power in the heatmap is negative. '
            'Minima and maxima cover every device of that type. Recorded arithmetic is retained.',
            ['Step', r'$h_{\rm end}$', r'SoC$_{\min}$', r'SoC$_{\rm mean}$', r'SoC$_{\max}$',
             r'$T_{\min}$', r'$T_{\rm mean}$', r'$T_{\max}$',
             r'Gen$_{\min}$', r'Gen$_{\rm mean}$', r'Gen$_{\max}$'],
            rows, 'rrrrrrrrrrr', dispatch_sources)
        state_tex.append(chunks.pop())

    update_clock = sum(row['seconds'] for row in metrics)
    timing_rows = [
        ['Construction of reference and repeated environment', number(training['construction_seconds'])],
        ['Compilation plus one discarded complete warm-up', number(training['compile_and_warm_seconds'])],
        ['All 370 synchronized committed learner updates', number(update_clock)],
        ['Median synchronized learner update', number(training['median_update_seconds'])],
        ['Complete GradMAP method, including final test', number(training['total_workflow_seconds'])],
        ['Auxiliary paired-naive measurement', number(baseline_report['elapsed_seconds'])],
        ['Entire declared workflow', number(workflow['total_seconds'])],
    ]
    add('timing', 'Measured windows in seconds on the actual F120 GPU0 run. The warm-up window includes '
        'compilation and an entire discarded learner update, not pure compiler time. '
        'The learner-update clock excludes construction, data iteration, logging, saved-policy testing '
        'and auxiliary baselines. The complete GradMAP method includes initialization, compilation, '
        'training, saving/reload and its final test. These different windows are not added together. '
        'The single-feeder 200-update/$B=5$ experiment has a different sampling budget and is not a pure scaling control.',
        ['Window', 'Seconds'], timing_rows, r'p{.76\linewidth}r',
        ['gradmap/result.json', 'gradmap/metrics.jsonl', 'paired-naive/result.json', 'workflow.json'])
    timing_tex = chunks.pop()

    n, g = aggregates['Naive'], aggregates['GradMAP']
    difference = g['economic_cost_mean']-n['economic_cost_mean']
    intro = r"""
\FloatBarrier
\section{Complete corrected 120-feeder learning results}
\label{app:cs4-million-complete}
This completed experiment contains 1,020,000 agents and exactly 1,020,000 controllable physical devices,
on 120 connected IEEE8500 copies with 1,024,206 allocated nodes and 584,882 buses.
Each feeder repeats the verified 8,500-agent device layout, household assignments and training-only statistics.
Passive demand and PV are meter profiles. Source and high-voltage buses are shared, with upstream source impedance
scaled by $1/120$. All agents and the complete network execute together; typewise display averaging does not
partition execution. Identical repeated profiles are a declared workload, not evidence for independently
heterogeneous feeder scenarios.

The predeclared budget is 370 fresh GradMAP rollouts, $B=1$, 96 steps per day and 80 proximal Adam steps per rollout:
35,520 committed environment transitions and 29,600 Adam steps in 37 dual cycles.
The seed is 42, episode-order seed 4242 and evaluation seed 12387. All 365 training days are visited,
followed by five repeated training days. Training-only normalization uses those 365 source days.
The final saved policy is reloaded and tested once on all 31 chronological held-out days with independent
nominal resets; no validation or held-out checkpoint selection is used. Source-day IDs are zero-based.
This budget differs from the 200-update, $B=5$ single-feeder run; the two are not a matched learning-quality
or timing comparison under pure scaling.

\paragraph{Learner and network settings.}
Each independent Gaussian actor has one 16-unit tanh hidden layer and initial log standard deviation $-2$.
Adam uses learning rate $5\times10^{-4}$, global gradient-norm clipping at 0.5 and entropy coefficient 0.01.
The proximal coefficient starts at its minimum of 50, is capped at $10^4$, and changes by a factor of 1.1
using RMS thresholds 0.03 and 0.015. All six dual multipliers start at zero and use learning rate 150;
they update every ten fresh rollouts using only the last rollout, not an average over those ten.
Environment-step checkpointing is enabled. The recorded power-flow mode is
\texttt{implicit\_zbus}, derivative \texttt{implicit}, and linear solver \texttt{spineax\_cudss}.
Power flow uses float64/complex128 internally; policies, actions and observations use float32.

\paragraph{Cost and voltage definitions.}
Cost differences are GradMAP minus naive in GBP/day, with lower and negative values indicating lower GradMAP cost.
No cost percentage normalization, absolute value or clipping is applied.
Each training point is the fresh rollout before its 80 parameter updates, paired with naive controls under
the same original training day, random physical reset and step random stream.
For each transition, let $V_t^{-}$ and $V_t^{+}$ be the minimum and maximum voltage over constrained nodes.
The public voltage excess and reported episode-normalized magnitude are
\[
 e_t=\max(0,0.9-V_t^{-})+\max(0,V_t^{+}-1.1),\qquad
 \nu_v=\frac{1}{96(0.1\,{\rm pu})}\sum_{t=0}^{95}e_t .
\]
Thus the metric sums the worst lower-bound and upper-bound voltage excesses; it is not an event frequency.
A voltage event means any constrained node violates a bound in that transition.
The held-out denominator is all $31\times96=2976$ applicable network transitions, not nodes or violating transitions.
Training curves and final saved-policy testing are distinct measurements.

\paragraph{Hardware and complete evidence.}
Training, both held-out methods, the paired baseline and the full-population illustration run on GPU0,
an NVIDIA RTX PRO 5000 Blackwell (48 GB). The AMD EPYC 7453 28-Core Processor CPU model comes from controller-host
inventory rather than an independent capture in every runtime. The machine records retain the prelaunch
Python/numerical-resource snapshot, exact recorded schedule, full-precision scalar results and compact base mappings.
Large policy/optimizer files and both complete $96\times1020000$ physical-order control matrices remain
outside the small tracked bundle with their recorded content digests.
The large mapping and normalization are retained at source; the compact bundle preserves the base arrays and
verifies the exact 120-fold repetition of the saved training statistics.
Tables show seven significant digits; original machine values remain unchanged.
"""
    results = ('\nThe mean held-out daily costs are '+number(n['economic_cost_mean'])+
        ' GBP for naive controls and '+number(g['economic_cost_mean'])+' GBP for GradMAP, with signed difference '+
        number(difference)+' GBP/day. Cost is lower on all 31 days. Voltage events are '+
        str(g['global_constraints']['voltage']['violation_events'])+'/2976 for GradMAP and '+
        str(n['global_constraints']['voltage']['violation_events'])+
        '/2976 for naive controls. Device and voltage events remain; this single-seed study does not establish '
        'overall feasibility or training-seed generalization.\n')
    figures = r"""
The training and illustrative dispatch are Figures~\ref{fig:cs4-million-training}
and~\ref{fig:cs4-million-dispatch} in the main text.
The following comparisons and physical states provide the detailed tradeoffs.

\begin{figure}[p]
\centering
\includegraphics[width=\linewidth]{figures/cs4-million/final_test_comparison.pdf}
\caption{Actual corrected 120-feeder final-policy test: 1,020,000 independently parameterized one-device agents,
$B=1$, 370 fresh updates, $K=80$ and one training seed (42).
Left: 31 paired chronological held-out daily costs; the diagonal denotes equal cost.
Right: all six public constraint-family event frequencies conditional on applicability.
Step-device margins are measured before safe clipping, and nonzero events preclude a feasibility claim.
GPU0: NVIDIA RTX PRO 5000 Blackwell (48 GB); CPU: AMD EPYC 7453 from controller inventory.}
\label{fig:cs4-million-heldout-comparison}
\end{figure}

\begin{figure}[p]
\centering
\includegraphics[width=\linewidth]{figures/cs4-million/dispatch_states.pdf}
\caption{Actual 1,020,000-agent physical summaries on predeclared training day 120, using the final 370-update policy.
This is an illustrative training-day replay, not held-out performance or a checkpoint-selection criterion.
All agents execute together. Powers apply over intervals beginning at $0,\ldots,23.75$ hours;
states are measured after transitions at $0.25,\ldots,24$ hours.
SoC mean is stored energy divided by capacity. Substation power also includes independent feeder demand and losses.
GPU0: NVIDIA RTX PRO 5000 Blackwell (48 GB); CPU: AMD EPYC 7453 from controller inventory.}
\label{fig:cs4-million-physical-states}
\end{figure}
\FloatBarrier
"""
    fragment = '\n'.join([intro, results, figures,
        r'\subsection{Measured execution windows}', timing_tex,
        r'\subsection{Every fresh training rollout}', training_tex,
        r'\subsection{Every held-out day and constraint family}', test_tex, families_tex,
        r'\subsection{The same-hardware physical-replication check}', physical_tex,
        r'\subsection{Every interval of the training-day illustration}', dispatch_tex, power_tex, *state_tex])
    (output/'repeated120_appendix.tex').write_text(fragment)
    main_figures = r"""
\begin{figure}[tb]
\centering
\includegraphics[width=\linewidth]{figures/cs4-million/gradmap_training.pdf}
\caption{Actual corrected 120-feeder learning: 1,020,000 independently parameterized one-device agents,
$B=1$, 370 fresh 96-step rollouts, $K=80$ and seed 42.
Top: full-population GradMAP-minus-naive cost in GBP/day under the same original training days and random streams.
Bottom: accumulated worst lower- and upper-bound voltage excesses divided by $96(0.1\,{\rm pu})$.
Both metrics describe each fresh rollout before its 80 parameter updates.
Faint lines retain all 370 measured values; thick lines show a 10-update trailing mean, not seed uncertainty.
GPU0: NVIDIA RTX PRO 5000 Blackwell (48 GB); CPU: AMD EPYC 7453 28-Core Processor from controller inventory.}
\label{fig:cs4-million-training}
\end{figure}

\begin{figure}[tb]
\centering
\includegraphics[width=\linewidth]{figures/cs4-million/dispatch_solution.pdf}
\caption{Actual full-population solution on predeclared training day 120,
using the final 370-update, $B=1$, seed-42 policy: 1,020,000 agents on 120 connected IEEE8500 copies.
Upper: signed applied control-device power/rating; generators are negative. Fixed typewise display means
compress the complete physical-order matrix without dividing agent execution.
Lower: complete-network phase-voltage envelopes and unchanged 0.9/1.1 pu limits.
Naive and GradMAP retain 36/96 and 30/96 voltage-event transitions; the day is a training illustration,
not held-out performance or evidence of complete feasibility.
GPU0: NVIDIA RTX PRO 5000 Blackwell (48 GB); CPU: AMD EPYC 7453 28-Core Processor from controller inventory.}
\label{fig:cs4-million-dispatch}
\end{figure}
"""
    assert dispatch['methods']['Naive']['network_violation_steps']['voltage'] == 36
    assert dispatch['methods']['GradMAP']['network_violation_steps']['voltage'] == 30
    (output/'main-figures.tex').write_text(main_figures)
    with zipfile.ZipFile(output/'derivation-source.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(Path(__file__), Path(__file__).name)
        formatter = Path(__file__).with_name('export_single_appendix.py')
        archive.write(formatter, formatter.name)
    total_rows = sum(table['rows'] for table in table_manifest)
    assert fragment.count('% measured-row ') == total_rows == 1260
    assert 'PF residual' not in fragment and 'max_network_residual' not in fragment
    summary = dict(scope='Actual completed correctedF120,N1020000,B1,370fresh/K80,seed42.',
        label='app:cs4-million-complete', input_record_manifest_sha256=original_manifest,
        training=dict(updates=370, agents=1_020_000, physical_devices=1_020_000, nodes=1_024_206,
            environments=1, episode_steps=96, environment_steps=35520, adam_steps=29600,
            unique_training_days=365, repeated_training_days=5, before_parameter_updates=True),
        cost_definition='GradMAP minus naive GBP/day; lower is better.',
        voltage_definition='Each transition uses max(0,.9-minV)+max(0,maxV-1.1) over constrained nodes; the episode sum is divided by96*.1pu. Both lower- and upper-bound excesses are included.',
        heldout=dict(days=31, paired_costs=paired_test, aggregates=aggregates,
            mean_cost_difference_gbp_per_day=difference,
            event_denominator=2976, event_definition='Any constrained-node violation in one applicable transition.'),
        physical_replication=comparison,
        dispatch=dict(source_day=120, split='train', steps=96,
            naive_voltage_events=36, gradmap_voltage_events=30,
            naive_cost=dispatch['methods']['Naive']['economic_cost'],
            gradmap_cost=dispatch['methods']['GradMAP']['economic_cost'],
            scope='Illustration only; not held-out performance.'),
        timings=dict(construction_seconds=training['construction_seconds'],
            compile_and_discarded_warmup_seconds=training['compile_and_warm_seconds'],
            committed_update_seconds=update_clock, median_update_seconds=training['median_update_seconds'],
            complete_gradmap_method_seconds=training['total_workflow_seconds'],
            auxiliary_training_naive_seconds=baseline_report['elapsed_seconds'],
            full_workflow_seconds=workflow['total_seconds']),
        table_manifest=table_manifest, total_table_rows=total_rows,
        figures=dict(main=['figures/cs4-million/gradmap_training.pdf','figures/cs4-million/dispatch_solution.pdf'],
            appendix=['figures/cs4-million/final_test_comparison.pdf','figures/cs4-million/dispatch_states.pdf']),
        hardware=hardware,
        source_files={name:sha256(records/name) for name in sorted({
            name for table in table_manifest for name in table['source_files']})},
        exporter_sha256=sha256(Path(__file__)))
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    assert sha256(records/'MANIFEST.json') == original_manifest
    for name, description in manifest.items():
        assert sha256(records/name) == description['sha256']
    files = {path.name:dict(bytes=path.stat().st_size, sha256=sha256(path))
             for path in sorted(output.iterdir()) if path.is_file()}
    (output/'MANIFEST.json').write_text(json.dumps(dict(files=files, total_table_rows=total_rows,
        original_records_unchanged=True, input_record_manifest_sha256=original_manifest),indent=2)+'\n')
    return dict(output=str(output), table_rows=total_rows, tables=len(table_manifest),
        manifest_sha256=sha256(output/'MANIFEST.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_appendix(args.records, args.output)))


if __name__ == '__main__':
    main()
