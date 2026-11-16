"""Export complete saved case-study result tables without numerical replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES: dict[str, dict] = {}


def read_json(relative: str):
    path = ROOT / relative
    content = path.read_bytes()
    SOURCES[relative] = {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}
    return json.loads(content)


def reference(relative: str, pointer: str):
    kind = ('csv_data_row' if pointer.startswith('CSV data row ') else
            'jsonl_row' if pointer.startswith('JSONL row ') else 'json_pointer')
    return {'path': relative, 'sha256': SOURCES[relative]['sha256'],
            'selector_kind': kind, 'pointer': '' if pointer == '/' else pointer}


def text_cell(value):
    if value is None:
        return '--'
    return str(value).translate(str.maketrans({'&': r'\&', '%': r'\%', '$': r'\$',
        '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}'}))


def number(value, precision=4):
    if value is None or value == '':
        return '--'
    if isinstance(value, str):
        return text_cell(value)
    if math.isnan(value):
        return r'$\mathrm{NaN}$'
    if math.isinf(value):
        return r'$-\infty$' if value < 0 else r'$\infty$'
    return f'{value:.{precision}g}'


def yes_no(value):
    return '--' if value is None else 'Y' if value else 'N'


def write_csv(output, name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / f'{name}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list))
                         else value for key, value in row.items()} for row in rows)


def long_table(caption, label, headers, cells, first_width='.21'):
    """Render one row per measured configuration; repeated calls stay summarized."""
    if label.startswith('app:cs1-'):
        caption += ' Hardware: CPU AMD EPYC 7453 28-Core Processor; GPU NVIDIA RTX A6000 (48 GB).'
    elif label == 'app:cs2-h100':
        caption += ' Hardware: CPU Intel Xeon Platinum 8480+; GPU NVIDIA H100 80GB HBM3.'
    elif label.startswith('app:cs2-'):
        caption += (' Hardware: captured local CPU runs use AMD EPYC 7453 28-Core Processor; '
                    'GPU NVIDIA RTX PRO 5000 Blackwell (48 GB). The largest compact CPU run lacks its own host-model capture.')
    elif label == 'app:cs3-surrogate':
        caption += (' Hardware: CPU AMD EPYC 7453 28-Core Processor from the controller-host inventory; '
                    'CPU-only backend, no GPU. The CPU model was not recaptured in each diagnostic.')
    elif label == 'app:cs4-cloud-executions':
        caption += (' Hardware: eight NVIDIA H100 80GB HBM3 GPUs; CPU Intel Xeon Platinum 8480+ '
                    'captured by the later PF jobs on the same instance, not by the original learner runtime.')
    else:
        caption += (' Hardware: CPU AMD EPYC 7453 28-Core Processor from the controller-host inventory; '
                    'GPU NVIDIA RTX A6000 (48 GB) from run metadata. The CPU model was not recaptured in each run.')
    specification = 'p{' + first_width + r'\linewidth}' + 'r' * (len(headers) - 1)
    header = ' & '.join(headers) + r' \\'
    return '\n'.join([
        r'\begingroup', r'\setlength{\tabcolsep}{2.2pt}', r'\renewcommand{\arraystretch}{1.05}',
        r'\fontsize{7}{8.3}\selectfont', r'\begin{longtable}{' + specification + '}',
        r'\caption{' + caption + r'}\label{' + label + r'}\\', r'\toprule', header,
        r'\midrule', r'\endfirsthead',
        r'\multicolumn{' + str(len(headers)) + r'}{l}{\textit{Table \ref{' + label + r'} continued}}\\',
        r'\toprule', header, r'\midrule', r'\endhead',
        r'\midrule\multicolumn{' + str(len(headers)) + r'}{r}{\textit{Continued on next page}}\\',
        r'\endfoot', r'\bottomrule', r'\endlastfoot',
        *(' & '.join(row) + r' \\' for row in cells), r'\end{longtable}', r'\endgroup', '',
    ])


def primary_tables(nominal):
    name = 'benchmarks/case_study_2/records/2026-11-16-primary-matched/measurements.json'
    measurements = read_json(name)
    dimensions = {}
    for row in nominal:
        count = row.get('conductor_rows') if row['kind'] == 'distribution' else row.get('buses')
        if count is not None:
            dimensions[row['network']] = count
    cpu = {(row['network'], row['measurement']['batch_size'], row['measurement']['processes']):
           (index, row) for index, row in enumerate(measurements['cpu'])}
    gpu = {(row['measurement']['case'], row['measurement']['batch_size']):
           (index, row) for index, row in enumerate(measurements['gpu'])}
    qualified = {(row['network'], row['batch_size'], row['workers']): row['speedup']
                 for row in measurements['qualified_ratios']}
    worker = {(row['network'], row['batch_size']): row['worker_scaling'] if row['qualified'] else None
              for row in measurements['worker_scaling']}
    timings, diagnostics = [], []
    for (network, batch), (gpu_index, gpu_row) in sorted(gpu.items(),
            key=lambda pair: (pair[1][1]['measurement']['kind'], dimensions[pair[0][0]], pair[0])):
        measured = gpu_row['measurement']
        one_index, one = cpu[(network, batch, 1)]
        hundred_index, hundred = cpu[(network, batch, 100)]
        timings.append(dict(network=network, kind=measured['kind'], nodes=dimensions[network], batch=batch,
            cpu_1_seconds=one['measurement']['median_seconds'],
            cpu_100_seconds=hundred['measurement']['median_seconds'],
            gpu_seconds=measured['median_seconds'],
            cpu_worker_speedup=worker[(network, batch)],
            gpu_over_cpu1_speedup=qualified.get((network, batch, 1)),
            gpu_over_cpu100_speedup=qualified.get((network, batch, 100)),
            cpu1_source=reference(name, f'/cpu/{one_index}'),
            cpu100_source=reference(name, f'/cpu/{hundred_index}'),
            gpu_source=reference(name, f'/gpu/{gpu_index}'),
            missing_ratio_reason=('CPU host identity was not recorded in the canonical compact run.'
                if network == 'ieee8500_multi_100' else
                'Unvalidated or nonconverged batch.' if not measured['matched'] else None)))
        for index, row, workers in [(one_index, one, 1), (hundred_index, hundred, 100)]:
            point = row['measurement']
            diagnostics.append(dict(network=network, kind=measured['kind'], batch=batch,
                implementation=('OpenDSS' if measured['kind'] == 'distribution' else 'pandapower'),
                workers=workers, converged_count=point.get('converged_count'),
                finite=point.get('reference_voltage_finite'), matched=point.get('matched'),
                voltage_error_pu=point.get('max_voltage_error_pu'),
                all_node_voltage_error_pu=point.get('max_voltage_error_all_nodes_pu'),
                seconds=point['seconds'], repetitions=point.get('repetitions'),
                source_report_sha256=row['source_report_sha256'],
                source=reference(name, f'/cpu/{index}')))
        repetitions = measured['repetitions']
        diagnostics.append(dict(network=network, kind=measured['kind'], batch=batch,
            implementation='cuDSS GPU', workers=None,
            converged_count=min(row['converged_count'] for row in repetitions),
            finite=all(row['full_output_finite'] for row in repetitions),
            matched=measured['matched'], voltage_error_pu=max(
                (row['max_voltage_error_pu'] for row in repetitions
                 if row['max_voltage_error_pu'] is not None), default=None),
            all_node_voltage_error_pu=max((row['max_voltage_error_all_nodes_pu'] for row in repetitions
                 if row['max_voltage_error_all_nodes_pu'] is not None), default=None),
            seconds=measured['seconds'], repetitions=repetitions,
            source_report_sha256=gpu_row['source_report_sha256'],
            source=reference(name, f'/gpu/{gpu_index}')))
    assert len(timings) == 146 and len(diagnostics) == 438 and len(cpu) == 292
    assert len({row['network'] for row in timings}) == 73 and len(qualified) == 280
    tables = []
    for kind, family in [('distribution', 'OpenDSS distribution'), ('transmission', 'pandapower transmission')]:
        rows = [row for row in timings if row['kind'] == kind]
        tables.append(long_table(
            f'Complete {family} heterogeneous primary comparison. Latencies are medians of five full-batch calls in milliseconds. '
            r'$W$ is the number of persistent single-threaded CPU workers; GPU uses cuDSS. '
            r'$S_W=t_{W1}/t_{W100}$ and $S_{G,W}=t_W/t_G$. Only qualified ratios are printed; '
            'a dash is not a zero. The 100-copy compact run lacks recorded CPU host identity, so its measured times remain visible without CPU/GPU ratios.',
            f'app:cs2-{kind}-times',
            ['Network', '$N$', '$B$', '$t_{W1}$', '$t_{W100}$', '$t_G$', '$S_W$', '$S_{G,1}$', '$S_{G,100}$'],
            [[text_cell(row['network']), str(row['nodes']), str(row['batch']),
              number(1000*row['cpu_1_seconds']), number(1000*row['cpu_100_seconds']),
              number(1000*row['gpu_seconds']), number(row['cpu_worker_speedup']),
              number(row['gpu_over_cpu1_speedup']), number(row['gpu_over_cpu100_speedup'])] for row in rows]))
        rows = [row for row in diagnostics if row['kind'] == kind]
        tables.append(long_table(
            f'Complete {family} numerical diagnostics for the same heterogeneous batches. '
            r'$C$ is the saved converged-scenario count out of $B$; GPU uses the minimum over its five saved repetitions. '
            r'$F$ is recorded full-output finiteness and $M$ is independent voltage/convergence agreement. '
            r'$\delta_V$ and $\delta_{V,\mathrm{all}}$ are absolute voltage differences in pu on the declared comparison nodes and all nodes. '
            'Old CPU records without a separate finiteness/all-node field retain a dash rather than a fabricated value. '
            'Raw differences of unvalidated points are diagnostics, not accuracy certificates.',
            f'app:cs2-{kind}-diagnostics',
            ['Network', '$B$', 'Solver/$W$', '$C$', '$F$', '$M$', r'$\delta_V$', r'$\delta_{V,\mathrm{all}}$'],
            [[text_cell(row['network']), str(row['batch']),
              ('GPU' if row['workers'] is None else f'CPU/{row["workers"]}'),
              number(row['converged_count']), yes_no(row['finite']), yes_no(row['matched']),
              number(row['voltage_error_pu']), number(row['all_node_voltage_error_pu'])] for row in rows]))
    return timings, diagnostics, '\n'.join(tables)


def nominal_tables():
    name = 'benchmarks/case_study_2/records/2026-11-15-gpu0/summary.json'
    rows = read_json(name)
    configurations = {'dense_cpu':'Z/CPU', 'dense_gpu':'Z/GPU', 'sparse_cpu':'Y/KLU',
        'sparse_gpu':'Y/cuDSS', 'klu_cpu':'KLU', 'cudss_gpu':'cuDSS',
        'gmres_gpu':'GMRES', 'bicgstab_gpu':'BiCG'}
    exported = [dict(row, source=reference(name, f'/{index}')) for index, row in enumerate(rows)]
    assert len(rows) == 468
    tables = []
    for kind in ['distribution', 'transmission']:
        selected = sorted((row for row in rows if row['kind'] == kind),
                          key=lambda row:(row.get('conductor_rows') or row.get('buses') or 0,
                                          row['network'], row['batch_size'], row['configuration']))
        status_names = {'completed':'ok', 'outside_dense_memory_budget':'dense budget',
                        'time_budget':'budget', 'failed':'failed'}
        tables.append(long_table(
            f'Complete nominal-point {kind} timing matrix. Forward and PF-plus-gradient columns use milliseconds, '
            'with medians of 30 synchronized calls after three warm-ups when complete. '
            r'$Z$ denotes explicit dense-Z; $Y$ denotes implicit sparse-Y. '
            'V/G indicate the saved forward/gradient numerical checks. Budget and failed records remain present; '
            'a valid forward measurement does not imply a completed gradient.',
            f'app:cs2-nominal-{kind}',
            ['Network', 'Config.', '$B$', 'PF ms', 'PF+AD ms', r'$|\delta_V|$', 'V/G', 'Run'],
            [[text_cell(row['network']), configurations[row['configuration']], str(row['batch_size']),
              number(row.get('forward_ms')), number(row.get('gradient_ms')), number(row.get('voltage_error_pu')),
              yes_no(row.get('forward_valid'))+'/'+yes_no(row.get('gradient_valid')),
              status_names[row['status']]] for row in selected]))
        tables.append(long_table(
            f'Complete nominal-point {kind} derivative-difference matrix. '
            r'$\Delta_I$ and $\Delta_E$ are mean AD minus internal/external FD, respectively; '
            r'$A_I,A_E$ are maximum absolute differences and $R_I,R_E$ maximum relative differences. '
            'I/E denote internal/external perturbed-solve convergence. Nonconverged perturbed solves retain raw differences only; they do not validate a derivative. '
            'The compact family has no independent external-gradient reference.',
            f'app:cs2-differences-{kind}',
            ['Network','Cfg.','$B$',r'$\Delta_I$','$A_I$','$R_I$',r'$\Delta_E$','$A_E$','$R_E$','I/E'],
            [[text_cell(row['network']), configurations[row['configuration']], str(row['batch_size']),
              number(row.get('mean_AD_minus_internal_FD')), number(row.get('max_abs_AD_minus_internal_FD')),
              number(row.get('max_relative_internal_difference')), number(row.get('mean_AD_minus_independent_FD')),
              number(row.get('max_abs_AD_minus_independent_FD')), number(row.get('max_relative_independent_difference')),
              yes_no(row.get('internal_FD_converged'))+'/'+yes_no(row.get('independent_FD_converged'))]
             for row in selected]))
    return exported, '\n'.join(tables)


def cs1_tables():
    name='benchmarks/case_study_1/records/2026-11-15-agent-env-boundaries-gpu1.json'
    source=read_json(name)
    compile_name='benchmarks/case_study_1/records/2026-11-16-compilation-summary.json'
    compile_source=read_json(compile_name)
    compile_rows={(row['environment'],row['num_envs'],row['boundary']):row for row in compile_source['summaries']}
    labels={'host_bridge':'Host bridge','split_device':'Split GPU','step':'Step JIT',
            'rollout':'Rollout JIT','update':'Update JIT','trainer':'Trainer JIT'}
    jit=[]
    for index,row in enumerate(source['jit_summary']):
        compilation=compile_rows[(row['environment'],row['num_envs'],row['boundary'])]
        jit.append(dict(row, compile_source=compilation, source=reference(name,f'/jit_summary/{index}')))
    assert len(jit)==60
    cells=[]
    for row in sorted(jit,key=lambda row:(row['environment'],row['num_envs'],list(labels).index(row['boundary']))):
        compilation=row['compile_source']
        cells.append([row['environment'],str(row['num_envs']),labels[row['boundary']],
            f"{1000*row['mean_update_seconds']:.3f} $\\pm$ {1000*row['std_update_seconds']:.3f}",
            number(row['mean_env_transitions_per_second']),
            f"{compilation['compile_seconds_mean']:.3f} $\\pm$ {compilation['compile_seconds_sample_std']:.3f}"])
    tables=[long_table('Complete six-boundary JIT matrix. Update latency is milliseconds; compile time is seconds. '
        'Update and compile columns show means plus/minus sample standard deviations across seeds 42, 43 and 44; the throughput column shows the seed mean, with its standard deviation retained in the machine-readable table. Timed repetitions are not extra seeds. '
        'HEMS has 10 agents; DistNetEnv uses IEEE123 with 100 agents. Compilation measures the explicit outer lower-and-compile calls; '
        'setup, profile transfer and discarded warm-up are separate.',
        'app:cs1-jit',['Environment','$B$','Boundary','Update ms','Env steps/s','Compile s'],cells, '.19')]
    scaling=[]
    for field in ['worker_records','gpu_records']:
        for index,row in enumerate(source[field]):
            scaling.append(dict(network=row['transmission_case'],framework=row['framework'],agents=row['num_agents'],
                envs=row['num_envs'],requested_updates=row['updates'],completed_updates=row['completed_updates'],
                observed_environment_steps=row.get('observed_env_transitions'),
                archive_training_seconds=row.get('archive_training_seconds'),
                archive_env_steps_per_second=row.get('archive_env_transitions_per_second'),
                archive_total_seconds=row.get('archive_total_seconds'),status=row['status'],
                source=reference(name,f'/{field}/{index}')))
    assert len(scaling)==58
    tables.append(long_table('Complete current EPyMARL and SAGEflex transmission scaling records, using the archived training-window clock. '
        'CPU environment counts equal retained worker counts; the GPU count is parallel environments. '
        'Recorded partial collection is retained with actual completed learner updates; collection throughput alone does not establish learner-update throughput. '
        'All records use seed 42 and 96-step episodes. Budget means the declared process budget ended before the requested update count.',
        'app:cs1-scaling',['Network','System','$N$','$B/W$','Updates','Env steps','Train s','Env steps/s','Status'],
        [[text_cell(row['network']),'CPU' if row['framework']=='epymarl' else 'GPU',str(row['agents']),str(row['envs']),
          f"{row['completed_updates']}/{row['requested_updates']}",number(row['observed_environment_steps']),
          number(row['archive_training_seconds']),number(row['archive_env_steps_per_second']),
          'budget' if row['status']=='timeout' else row['status']] for row in scaling],'.17'))
    return jit,scaling,'\n'.join(tables)


def cs3_tables():
    relative='benchmarks/case_study_3/records/formal_raw.csv'
    path=ROOT/relative;content=path.read_bytes();SOURCES[relative]={'sha256':hashlib.sha256(content).hexdigest(),'bytes':len(content)}
    with path.open() as stream:
        formal=list(csv.DictReader(stream))
    for index,row in enumerate(formal):row['source']=reference(relative,f'CSV data row {index+1}')
    assert len(formal)==36
    methods={'ippo':'IPPO','gradma':'GradMA','gradmap_k1':'GradMAP K1','gradmap':'GradMAP K80'}
    tables=[long_table('All 36 formal learning runs. Selected checkpoints use the declared validation criterion; '
        'the test cost and normalized violation are daily means over 31 held-out days. Wall time is the full subprocess window in seconds. '
        'All runs complete 300 updates, 96 agents, four parallel environments and 115,200 committed environment transitions. '
        'IPPO selects step zero in all nine runs; these are not converged-IPPO claims.',
        'app:cs3-formal',['Environment','Method','Seed','LR','Selected','Cost','Violation','Wall s'],
        [[row['environment'],methods[row['method']],row['seed'],number(float(row['learning_rate'])),row['selected_step'],
          number(float(row['test_cost'])),number(float(row['test_constraint'])),number(float(row['process_wall_seconds']))]
         for row in formal],'.15')]
    constraints=sorted({field for row in formal for field in row if field.endswith('.frequency')})
    family_rows=[]
    for row in formal:
        for field in constraints:
            if row[field]=='':continue
            prefix=field.removesuffix('.frequency')
            family_rows.append(dict(environment=row['environment'],method=row['method'],seed=row['seed'],
                family=prefix,frequency=float(row[field]),
                normalized_magnitude=float(row[prefix+'.normalized_magnitude']),source=row['source']))
    tables.append(long_table('All constraint-family test results for the 36 formal runs. Frequencies are conditional on public applicability, '
        'and normalized magnitudes use the public per-family denominator. Step SOC, temperature and ramp can be requested-command margins; '
        'they are not automatically applied-state excursions.',
        'app:cs3-families',['Environment','Method','Seed','Constraint family',r'Events \%','Norm. magnitude'],
        [[row['environment'],methods[row['method']],row['seed'],text_cell(row['family'].split('.')[-1]),
          number(100*row['frequency']),number(row['normalized_magnitude'])] for row in family_rows],'.15'))
    tune=[]
    tune_root=ROOT/'benchmarks/case_study_3/results/2026-11-15-validation-tuning'
    for path in sorted(tune_root.glob('*/result.json')):
        rel=str(path.relative_to(ROOT));result=read_json(rel);arguments=result['arguments']
        selection_path=Path(result['run_directory'])/'selection.json'
        selection_rel=str(selection_path.relative_to(ROOT));selection=read_json(selection_rel)
        tune.append(dict(environment=arguments['environment'],method=arguments['method'],seed=arguments['seed'],
            learning_rate=arguments['learning_rate'],updates=result['completed_updates'],selected_step=selection['step'],
            validation_cost=selection['economic_cost_mean'],validation_violation=selection['normalized_constraint_violation'],
            validation_score=selection['score'],workflow_seconds=result['total_workflow_seconds'],test_evaluated=result['test_evaluated'],
            source=reference(rel,'/'),selection_source=reference(selection_rel,'/')))
    assert len(tune)==24 and all(not row['test_evaluated'] for row in tune)
    tables.append(long_table('All 24 validation-only tuning trials, seed 7 and 100 updates. '
        'The selected validation return, cost and normalized violation are retained. No tuning trial evaluates the test set.',
        'app:cs3-tuning',['Environment','Method','LR','Selected','Val. return','Val. cost','Val. violation','Workflow s'],
        [[row['environment'],methods[row['method']],number(row['learning_rate']),str(row['selected_step']),
          number(row['validation_score']),number(row['validation_cost']),number(row['validation_violation']),
          number(row['workflow_seconds'])] for row in tune],'.15'))
    name='benchmarks/case_study_3/records/surrogate/differences.json';differences=read_json(name)
    differences=[dict(row,source=reference(name,f'/{index}')) for index,row in enumerate(differences)]
    assert len(differences)==81
    tables.append(long_table('All fixed-cache surrogate directional checks. These 81 comparisons use three environments, three fixed directions '
        'and nine step sizes. They validate the frozen surrogate path, not closed-loop trajectory sensitivities. Raw signed, absolute and relative differences are shown.',
        'app:cs3-surrogate',['Environment','Direction','$h$','AD','FD','AD--FD','Absolute','Relative'],
        [[row['environment'],str(row['direction']),number(row['epsilon']),number(row['AD']),number(row['FD']),
          number(row['signed_difference']),number(row['absolute_difference']),number(row['relative_difference'])]
         for row in differences],'.15'))
    return formal,family_rows,tune,differences,'\n'.join(tables)


def cs4_tables():
    base='benchmarks/case_study_4/records/2026-11-16-local-n1m-f120-b1'
    days={}
    for method in ['gradmap','fixed']:
        name=f'{base}/{method}/final-test.json';document=read_json(name)
        days[method]=document['evaluation']['per_seed'][0]['episodes']
    assert len(days['gradmap'])==len(days['fixed'])==31
    paired=[];families=[]
    for index,(gradmap,fixed) in enumerate(zip(days['gradmap'],days['fixed'],strict=True)):
        assert (gradmap['source_block_id'],gradmap['timeline_start'],gradmap['timeline_end']) == (
            fixed['source_block_id'],fixed['timeline_start'],fixed['timeline_end'])
        paired.append(dict(source_day=gradmap['source_block_id'],timeline_start=gradmap['timeline_start'],
            timeline_end=gradmap['timeline_end'],gradmap_cost=gradmap['economic_cost'],fixed_cost=fixed['economic_cost'],
            gradmap_normalized_violation=gradmap['normalized_constraint_violation'],
            fixed_normalized_violation=fixed['normalized_constraint_violation'],
            gradmap_voltage_events=gradmap['global_constraints']['voltage']['violation_events'],
            fixed_voltage_events=fixed['global_constraints']['voltage']['violation_events'],
            gradmap_solver_failures=gradmap['solvers']['network']['failure_count'],
            fixed_solver_failures=fixed['solvers']['network']['failure_count'],
            gradmap_max_residual=gradmap['solvers']['network']['residual_max'],
            fixed_max_residual=fixed['solvers']['network']['residual_max'],
            gradmap_source=reference(f'{base}/gradmap/final-test.json',f'/evaluation/per_seed/0/episodes/{index}'),
            fixed_source=reference(f'{base}/fixed/final-test.json',f'/evaluation/per_seed/0/episodes/{index}')))
        for method,day in [('GradMAP',gradmap),('Fixed',fixed)]:
            for scope in ['agent_constraints','global_constraints']:
                for family,point in day[scope].items():
                    families.append(dict(source_day=day['source_block_id'],method=method,family=family,
                        violation_events=point['violation_events'],applicable_events=point['applicable_events'],
                        frequency=point['frequency'],normalized_magnitude=point['normalized_cumulative_magnitude']))
    tables=[long_table('Every paired held-out day for the million-agent local experiment, seed 42, B=1 and 96 steps per day. '
        'Fixed controls are the predeclared naive policy. Costs use configured GBP/day; normalized violations aggregate the public families. '
        'Network voltage events and PF failures are retained even when zero.',
        'app:cs4-days',['Day','Fixed cost','GradMAP cost','Fixed violation','GradMAP violation','Voltage F/G','PF fail F/G'],
        [[str(row['source_day']),number(row['fixed_cost'],6),number(row['gradmap_cost'],6),
          number(row['fixed_normalized_violation'],6),number(row['gradmap_normalized_violation'],6),
          f"{row['fixed_voltage_events']}/{row['gradmap_voltage_events']}",
          f"{row['fixed_solver_failures']}/{row['gradmap_solver_failures']}"] for row in paired],'.08'),
        long_table('Every held-out day and constraint family for both million-agent policies. '
        'Counts and applicability denominators are explicit, including zero network voltage events. '
        'Step-device statistics can describe requested commands before safe clipping; terminal targets have their own definitions.',
        'app:cs4-daily-families',['Day','Policy','Family','Events','Applicable',r'Frequency \%','Normalized'],
        [[str(row['source_day']),row['method'],text_cell(row['family']),str(row['violation_events']),
          str(row['applicable_events']),number(100*row['frequency']),number(row['normalized_magnitude'])]
         for row in families],'.08')]
    return paired,families,'\n'.join(tables)


def h100_table():
    name='benchmarks/cloud/results/2026-11-16-h100x8-formal/large-pf-summary.json'
    rows=read_json(name)
    for index,row in enumerate(rows):row['source']=reference(name,f'/{index}')
    return rows,long_table('All eight supplementary H100 nominal-point measurements. Each configuration uses one H100 independently, '
        'three warm-ups and 30 synchronized calls. The compiler constant-folding pass is disabled; these are not hardware-only speedup comparisons '
        'with the default-compiler local matrix. An incomplete gradient retains its valid forward measurement.',
        'app:cs2-h100',['Network','$B$','PF ms','PF+AD ms','PF valid','AD valid','Phase'],
        [[text_cell(row['network']),str(row['batch']),number(row['PF_ms']),number(row['gradient_ms']),
          yes_no(row['PF_valid']),yes_no(row['gradient_valid']),text_cell(row['phase'])] for row in rows])


def training_table(naive_directory):
    """Join measured train-only naive episodes to their original training updates."""
    report_name = str((naive_directory / 'result.json').resolve().relative_to(ROOT))
    report = read_json(report_name)
    assert report['phase'] == 'complete' and report['completed_episodes'] == 200
    episodes_path = naive_directory / 'episodes.jsonl'
    content = episodes_path.read_bytes()
    episodes_name = str(episodes_path.resolve().relative_to(ROOT))
    SOURCES[episodes_name] = {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}
    naive_rows = [json.loads(line) for line in content.decode().splitlines()]
    assert len(naive_rows) == 200
    base = 'benchmarks/case_study_4/records/2026-11-16-local-n1m-f120-b1/gradmap'
    original_report = read_json(base + '/result.json')
    original_path = ROOT / base / 'metrics.jsonl'
    original_content = original_path.read_bytes()
    SOURCES[base + '/metrics.jsonl'] = {'sha256': hashlib.sha256(original_content).hexdigest(), 'bytes': len(original_content)}
    original_rows = [json.loads(line) for line in original_content.decode().splitlines()]
    cost_index = original_report['metric_names'].index('cost')
    assert len(original_rows) == 200
    paired = []
    clock = 0.
    for index, (training, naive) in enumerate(zip(original_rows, naive_rows, strict=True)):
        assert training['update'] == naive['update'] == index + 1
        assert training['source_block_ids'] == [naive['source_block_id']]
        assert 0 <= naive['source_block_id'] < 365
        assert naive['active_steps'] == 96 and naive['solver_failure_count'] == 0
        assert naive['nonfinite_residual_count'] == 0
        clock += training['seconds']
        cost = training['metric_values'][cost_index]
        paired.append(dict(update=training['update'],source_day=naive['source_block_id'],
            committed_environment_steps=96*training['update'],time_in_learner_updates_seconds=clock,
            training_cost=cost,naive_cost=naive['naive_cost'],
            cost_delta_gbp=cost-naive['naive_cost'],
            naive_reset_key=naive['reset_key'],naive_step_keys_sha256=naive['step_keys_sha256'],
            naive_solver_failures=naive['solver_failure_count'],naive_residual_max=naive['residual_max'],
            training_source=reference(base+'/metrics.jsonl',f'JSONL row {index+1}'),
            naive_source=reference(episodes_name,f'JSONL row {index+1}'),
            naive_protocol=reference(report_name,'/')))
    assert len({row['source_day'] for row in paired}) == 200
    tex = long_table('Every committed million-agent training update and its measured same-day naive control baseline. '
        r'Cost difference is $C-C_0$ in GBP/day: lower values are better and negative values mean lower GradMAP cost than naive controls. '
        'The same training source day, reset and environment-step random streams are used for each pair; held-out test costs are not substituted for training-day baselines. '
        'The clock sums synchronized learner-update calls only. There are 200 distinct training days from the 365-day pool, not 200 independent training seeds. '
        'These archived computational results do not establish consistency with the historical single-feeder reference.',
        'app:cs4-training', ['Update','Day','Env steps','Update time s','GradMAP cost','Naive cost','Difference GBP'],
        [[str(row['update']),str(row['source_day']),str(row['committed_environment_steps']),
          number(row['time_in_learner_updates_seconds'],6),number(row['training_cost'],6),
          number(row['naive_cost'],6),number(row['cost_delta_gbp'],6)] for row in paired], '.08')
    return paired, tex


def execution_tables():
    """Retain unsuccessful cloud attempts and the user-cancelled local baseline separately."""
    base = 'benchmarks/cloud/results/2026-11-16-h100x8-formal'
    cloud = []
    for name, batch, description in [
        ('stalled-compile-result.json',8,'Stopped: compiler constant folding'),
        ('b8-final-result.json',8,'First collective: 7/8 participants'),
        ('capacity96/result.json',96,'Compiler profiling allocation OOM'),
    ]:
        relative = base + '/' + name
        document = read_json(relative)
        cloud.append(dict(configuration=name,agents=document['agents'],global_batch=batch,
            parameter_sets=document['parameter_sets'],completed_updates=0,
            saved_phase=document['phase'],outcome=description,source=reference(relative,'/')))
    local_base = 'benchmarks/case_study_4/records/2026-11-16-local-n1m-f120-b1'
    local = []
    for method in ['gradmap','fixed']:
        relative = local_base+'/'+method+'/result.json'; document = read_json(relative)
        local.append(dict(method=method,completed_updates=document.get('completed_updates',document.get('training_updates')),
            evaluated_test_days=document.get('evaluated_test_days',document.get('test_days')),phase=document['phase'],
            source=reference(relative,'/')))
    cancelled_name='benchmarks/case_study_4/results/2026-11-16-local-gpu1-n1m-f120-b1/ippo-user-cancelled.json'
    cancelled=read_json(cancelled_name)
    local.append(dict(method='ippo',completed_updates=cancelled['completed_ippo_updates'],evaluated_test_days=None,
        phase='user cancelled',source=reference(cancelled_name,'/')))
    cloud_tex=long_table('All retained million-agent cloud learning/capacity attempts on the 120-feeder network. '
        'Requested global batch does not certify simultaneous-environment capacity. No attempt records a committed update. '
        'The first B=8 attempt was stopped after slow compiler constant folding; the restarted B=8 attempt ends at a seven-of-eight collective after earlier GPU0 allocation warnings, with causality unresolved. '
        'B=96 fails during compiler profiling when an additional 34.35 GiB allocation is requested. These observations do not prove a universal capacity limit.',
        'app:cs4-cloud-executions',['Configuration','Requested $B$','Parameter sets','Updates','Recorded outcome'],
        [[('B8 default compiler' if index==0 else 'B8 constant folding off' if index==1 else 'B96 capacity attempt'),
          str(row['global_batch']),str(row['parameter_sets']),str(row['completed_updates']),
          ('compiler stopped' if index==0 else 'collective 7/8' if index==1 else 'allocation OOM')]
         for index,row in enumerate(cloud)], '.27')
    local_tex=long_table('Million-agent local execution ledger on the 120-feeder network, B=1. '
        'GradMAP and the separately constructed predeclared fixed baseline complete chronological saved-policy/control testing. '
        'IPPO was cancelled by the user during compile/warm-up before a committed update; this is not a numerical, memory or process-budget failure.',
        'app:cs4-local-executions',['Method','Committed updates','Test days','Status'],
        [[row['method'],str(row['completed_updates']),number(row['evaluated_test_days']),row['phase']] for row in local], '.24')
    return cloud,local,cloud_tex+local_tex


def dispatch_tables(csv_path, report_path):
    """Print every scalar and fixed-representative column of the measured replay CSV."""
    report_relative = str(report_path.resolve().relative_to(ROOT))
    report = read_json(report_relative)
    assert report['phase'] == 'complete' and report['agents'] == 1000000
    relative = str(csv_path.resolve().relative_to(ROOT))
    content = csv_path.read_bytes()
    SOURCES[relative] = {'sha256': hashlib.sha256(content).hexdigest(), 'bytes': len(content)}
    with csv_path.open() as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        records = list(reader)
    assert len(records) == 192
    assert {row['method'] for row in records} == {'Naive', 'GradMAP'}
    method_sources, voltage_applicability = {}, {}
    for method in ['Naive', 'GradMAP']:
        assert [int(row['step']) for row in records if row['method'] == method] == list(range(1, 97))
        source_relative = str((report_path.parent / method.lower() / 'timeseries.json').resolve().relative_to(ROOT))
        traces = read_json(source_relative)
        assert SOURCES[source_relative]['sha256'] == report['methods'][method]['source_sha256']['timeseries.json']
        method_sources[method] = reference(source_relative, '/')
        applicability = traces['network_applicability']['voltage']['array']
        assert applicability['dtype'] == 'bool' and applicability['shape'] == [96]
        voltage_applicability[method] = applicability['values']
    for index, row in enumerate(records):
        row['source'] = reference(relative, f'CSV data row {index+1}')
        row['dispatch_source'] = reference(report_relative, '/')
        row['timeseries_source'] = method_sources[row['method']]
        row['voltage_applicable'] = voltage_applicability[row['method']][int(row['step'])-1]
    metadata = ['method','step','interval_start_hour','state_time_hour']
    powers = ['fleet_net_power_kW/'+name for name in ['demand','solar','battery','heat_pump','gen']]
    means = [stem+'_'+stat for stem in ['battery_soc','temperature','generator_fraction']
             for stat in ['min','mean','max']]
    phases = [name+'/'+str(phase) for phase in range(3)
              for name in ['phase_voltage_min','phase_voltage_max']]
    network = ['active','terminated','truncated','network_converged','network_iterations','network_residual',
               'network_raw_violation/voltage','network_normalized_violation/voltage']
    events = ['raw_constraint_events/'+family for family in ['soc_step','soc_end','temp_step','temp_end','gen_ramp']]
    representative_columns = [name+'/'+str(index) for name in ['battery_soc_representatives',
        'temperature_representatives','generator_fraction_representatives'] for index in range(3)]
    action_columns = ['requested_action/'+name+'/'+str(index) for name in ['battery','heat_pump','gen'] for index in range(3)]
    shown = metadata+powers+means+phases+network+events+representative_columns+action_columns+[
        'substation_power_kW','cost','import_price_mean']
    assert set(shown) == set(columns), {'unprinted':set(columns)-set(shown),'absent':set(shown)-set(columns)}
    boolean = {'True':'Y','False':'N'}
    tables = [long_table('Every applied fleet-power and interval-cost sample on the predeclared first held-out day, '
        'for the naive controls and final saved GradMAP policy. Device and substation powers are MW, import positive; '
        'solar and generator net contributions can be negative. Substation power also includes independent feeder demand and network losses. '
        'Cost is GBP per interval, not GBP/day, and price is the configured mean import price. All million agents execute together.',
        'app:cs4-dispatch-power',['Policy','Step','$t$ h','Demand','Solar','Battery','HP','Gen.','Substat.','Price','Cost'],
        [[row['method'],row['step'],number(float(row['interval_start_hour'])),
          *[number(float(row[field])/1000) for field in powers],number(float(row['substation_power_kW'])/1000),
          number(float(row['import_price_mean'])),number(float(row['cost']))] for row in records],'.09')]
    tables.append(long_table('Every post-transition physical-state summary on the same replay day. '
        'States occur at 0.25 through 24 hours, while applied powers correspond to intervals beginning at 0 through 23.75 hours. '
        r'$s$ denotes battery SoC, $T$ indoor temperature in Celsius and $g$ generator applied power divided by rating. '
        'Minus/bar/plus give minimum/mean/maximum. Battery mean is total stored energy divided by total capacity; temperature and generator means are arithmetic.',
        'app:cs4-dispatch-states',['Policy','Step','$t$ h','$s_-$',r'$\bar s$','$s_+$','$T_-$',r'$\bar T$','$T_+$','$g_-$',r'$\bar g$','$g_+$'],
        [[row['method'],row['step'],number(float(row['state_time_hour'])),
          *[number(float(row[field])) for field in means]] for row in records],'.09'))
    tables.append(long_table('Every phase-voltage minimum and maximum on the same replay day, in pu. '
        'Ranges use the public energized-node telemetry rather than treating unused allocated phase rows as physical zero-voltage nodes. '
        'These are full-network ranges, not sampled-agent values.',
        'app:cs4-dispatch-voltage',['Policy','Step','$t$ h','$V_{A,-}$','$V_{A,+}$','$V_{B,-}$','$V_{B,+}$','$V_{C,-}$','$V_{C,+}$'],
        [[row['method'],row['step'],number(float(row['interval_start_hour'])),
          *[number(float(row[field]),6) for field in phases]] for row in records],'.09'))
    tables.append(long_table('Every network convergence, residual and voltage-constraint sample on the same replay day. '
        'A, T and X denote active transition, termination and truncation; C denotes PF convergence. '
        'V app. records the public voltage-constraint applicability mask from the original trace. '
        'Raw voltage violation is in pu and normalized violation uses the public network constraint definition. '
        'Zero values are retained, and no failed solve is replaced by stale physics.',
        'app:cs4-dispatch-network',['Policy','Step','A','T','X','C','Iterations','Residual','V app.','Raw voltage','Norm. voltage'],
        [[row['method'],row['step'],*[boolean[row[field]] for field in network[:4]],
          row['network_iterations'],number(float(row['network_residual']),6),yes_no(row['voltage_applicable']),
          number(float(row['network_raw_violation/voltage']),6),number(float(row['network_normalized_violation/voltage']),6)]
         for row in records],'.09'))
    tables.append(long_table('Every device-constraint event count on the same replay day. '
        'Counts include the public applicability masks; terminal constraints need not apply at all time steps. '
        'Step-device margins concern requested commands before safe clipping, whereas the state table describes actual applied states.',
        'app:cs4-dispatch-events',['Policy','Step','SOC step','SOC end','Temp. step','Temp. end','Gen. ramp'],
        [[row['method'],row['step'],*[row[field] for field in events]] for row in records],'.09'))
    for stem, device, unit in [('battery_soc','battery','SoC fraction'),
                               ('temperature','heat_pump','Celsius'),
                               ('generator_fraction','gen','applied power/rating')]:
        state_fields = [stem+'_representatives/'+str(index) for index in range(3)]
        action_fields = ['requested_action/'+device+'/'+str(index) for index in range(3)]
        tables.append(long_table(f'Every fixed {device.replace("_"," ")} representative on the same replay day. '
            f'States use {unit}; requested actions use the normalized policy action coordinate. '
            f"The fixed physical-device indices are {report['representative_device_indices'][device]}. "
            'The state is after the transition; its paired request acts over the interval immediately before that state time. '
            'Representatives are for display only and do not partition the full-population computation.',
            'app:cs4-representatives-'+device,['Policy','Step','$t$ h','State 1','State 2','State 3','Request 1','Request 2','Request 3'],
            [[row['method'],row['step'],number(float(row['state_time_hour'])),
              *[number(float(row[field]),6) for field in state_fields+action_fields]] for row in records],'.09'))
    return records, '\n'.join(tables)


def hardware_ledger(formal, tuning, h100):
    """Anchor caption models in the saved inventories without filling missing captures."""
    cs1_name = 'benchmarks/case_study_1/records/2026-11-15-agent-env-boundaries-gpu1.json'
    cs1 = read_json(cs1_name)['hardware']
    assert cs1['cpu_model'] == 'AMD EPYC 7453 28-Core Processor'
    assert cs1['cuda_visible_devices'] == '1'
    assert any('NVIDIA RTX A6000' in line for line in cs1['gpu_inventory'])
    nominal_name = 'benchmarks/case_study_2/records/2026-11-15-gpu0/measurements.json'
    nominal = read_json(nominal_name)
    runtimes = [row['report']['runtime'] for row in nominal['records']
                if row.get('report') is not None and 'runtime' in row['report']]
    assert {row['cpu_model'] for row in runtimes} == {'AMD EPYC 7453 28-Core Processor'}
    assert {row['device_kind'] for row in runtimes if row['backend'] == 'gpu'} == {'NVIDIA RTX PRO 5000 Blackwell'}
    cs3_metadata = []
    for row in formal:
        path = Path(row['run_directory']) / 'metadata.json'
        relative = str(path.relative_to(ROOT))
        runtime = read_json(relative)['runtime']
        assert {device['kind'] for device in runtime['jax']['devices']} == {'NVIDIA RTX A6000'}
        assert runtime.get('cpu_model') is None
        cs3_metadata.append(reference(relative, '/runtime'))
    for row in tuning:
        relative = row['source']['path']
        trial = read_json(relative)
        metadata_relative = str((Path(trial['run_directory']) / 'metadata.json').relative_to(ROOT))
        runtime = read_json(metadata_relative)['runtime']
        assert {device['kind'] for device in runtime['jax']['devices']} == {'NVIDIA RTX A6000'}
    surrogate_hardware = []
    for environment in ['hems', 'distnet', 'coupled']:
        relative = f'benchmarks/case_study_3/records/surrogate/{environment}/result.json'
        runtime = read_json(relative)['runtime']
        assert runtime['jax']['backend'] == 'cpu' and runtime.get('cpu_model') is None
        surrogate_hardware.append(reference(relative, '/runtime'))
    cs4_name = 'benchmarks/case_study_4/records/2026-11-16-local-n1m-f120-b1/gradmap/result.json'
    runtime = read_json(cs4_name)['runtime']
    assert {device['kind'] for device in runtime['jax']['devices']} == {'NVIDIA RTX A6000'}
    assert runtime.get('cpu_model') is None
    cloud_hardware = []
    for row in h100:
        relative = 'benchmarks/cloud/results/2026-11-16-h100x8-formal/' + row['report']
        runtime = read_json(relative)['runtime']
        assert runtime['cpu_model'] == 'Intel(R) Xeon(R) Platinum 8480+'
        assert runtime['device_kind'] == 'NVIDIA H100 80GB HBM3'
        cloud_hardware.append(reference(relative, '/runtime'))
    return dict(cs1=reference(cs1_name, '/hardware'),
        cs2_nominal=[reference(nominal_name, f'/records/{index}/report/runtime')
            for index,row in enumerate(nominal['records'])
            if row.get('report') is not None and 'runtime' in row['report']],
        cs3_formal=cs3_metadata, cs3_surrogate=surrogate_hardware,
        cs4=reference(cs4_name, '/runtime'), h100=cloud_hardware,
        controller_host_for_cs3_cs4=reference(cs1_name, '/hardware/cpu_model'),
        missing_cpu_scope='CS3/CS4 and CPU surrogate runtime records do not recapture a CPU model; captions attribute AMD EPYC7453 to the separate controller-host inventory. This does not fill missing per-run identity. The largest compact primary CPU run still lacks host identity and its GPU ratios remain absent.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('/tmp/sageflex-complete-appendix'))
    parser.add_argument('--training-naive',type=Path,help='Completed train-only naive run with result.json and episodes.jsonl.')
    parser.add_argument('--dispatch-csv',type=Path,help='Complete measured192-row dispatch-timeseries.csv.')
    parser.add_argument('--dispatch-report',type=Path,help='Completed dispatch result.json supplying the selected day and representative indices.')
    args=parser.parse_args();output=args.output;output.mkdir(parents=True,exist_ok=True)
    nominal,nominal_tex=nominal_tables()
    primary,diagnostics,primary_tex=primary_tables(nominal)
    jit,scaling,cs1_tex=cs1_tables()
    formal,formal_families,tune,surrogate,cs3_tex=cs3_tables()
    paired,paired_families,cs4_tex=cs4_tables()
    h100,h100_tex=h100_table()
    cloud,local,execution_tex=execution_tables()
    hardware=hardware_ledger(formal,tune,h100)
    sections={'cs1_jit':jit,'cs1_transmission_scaling':scaling,
        'cs2_heterogeneous_timings':primary,'cs2_heterogeneous_diagnostics':diagnostics,
        'cs2_nominal':nominal,'cs2_h100':h100,
        'cs3_formal':formal,'cs3_formal_families':formal_families,
        'cs3_tuning':tune,'cs3_surrogate':surrogate,
        'cs4_test_days':paired,'cs4_daily_families':paired_families,
        'cs4_cloud_executions':cloud,'cs4_local_executions':local}
    training_tex=''
    if args.training_naive is not None:
        training,training_tex=training_table(args.training_naive)
        sections['cs4_training']=training
    dispatch_tex=''
    if args.dispatch_csv is not None:
        dispatch,dispatch_tex=dispatch_tables(args.dispatch_csv,args.dispatch_report)
        sections['cs4_dispatch']=dispatch
    for name,rows in sections.items():write_csv(output,name,rows)
    document=dict(scope='Every reported primary/nominal configuration is retained, including failed and budget-excluded records. Seeds and repeated calls retain distinct meanings. Per-row sources include SHA256 and explicitly typed JSON pointers, JSONL rows or CSV data rows.',
        counts={name:len(rows) for name,rows in sections.items()},sources=SOURCES,hardware_sources=hardware,sections=sections,
        pending_sections=(['CS4 training-day paired naive costs and absolute GBP cost reduction: supplied by the separately running train-only baseline.'] if args.training_naive is None else [])+
                         (['CS4 selected-day voltage/dispatch trajectory: supplied by the independent saved-policy/naive replay.'] if args.dispatch_csv is None else []))
    (output/'complete-results.json').write_text(json.dumps(document,indent=2)+'\n')
    preamble='''\\clearpage
\\appendix
\\section{Complete experimental results}
\\label{app:complete-results}
This appendix lists every configuration in the current reported matrices, including unsuccessful and budget-excluded cases. Numerical tables are projections of the saved records; raw signed values, repeated timings and source SHA256 pointers are retained in the companion machine-readable tables. A dash denotes an unavailable or unrecorded quantity, never zero. Timed repetitions are not independent training seeds. Nominal-point numerical checks, heterogeneous persistent-worker comparisons, H100 supplements, validation tuning, formal training and held-out tests retain their separate protocols.

\\subsection{CS1: compiled execution and scaling}
'''
    tex=preamble+cs1_tex+'\n\\clearpage\n\\subsection{CS2: every external-reference comparison}\n'+primary_tex
    tex+='\n\\clearpage\n\\subsection{CS2: every nominal-point solver and derivative configuration}\n'+nominal_tex+h100_tex
    tex+='\n\\clearpage\n\\subsection{CS3: tuning, formal learning and derivative differences}\n'+cs3_tex
    tex+='\n\\clearpage\n\\subsection{CS4: every paired held-out day and constraint family}\n'+execution_tex+cs4_tex+training_tex+dispatch_tex
    (output/'appendix.tex').write_text(tex)
    payload_names=['appendix.tex','complete-results.json',*[name+'.csv' for name in sections]]
    manifest={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in payload_names}
    (output/'MANIFEST.json').write_text(json.dumps(dict(exporter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),counts=document['counts'],sources=SOURCES,files=manifest,pending_sections=document['pending_sections']),indent=2)+'\n')
    print(json.dumps(document['counts'],sort_keys=True))


if __name__=='__main__':
    main()
