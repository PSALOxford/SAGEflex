"""Protect the clock and paired-mean semantics of the published figures."""

import json

from benchmarks.case_study_4.plots import comparison_records, training_records


def test_training_curve_clock_excludes_workflow_and_construction(tmp_path):
    report=dict(phase='complete',agents=1_000_000,global_batch=1,completed_updates=2,
        adam_steps=160,metric_names=['cost','normalized_constraint_violation_mean','vio_voltage'],
        total_workflow_seconds=100.,construction_seconds=50.,final_policy_sha256='fixture')
    (tmp_path/'result.json').write_text(json.dumps(report))
    rows=[dict(update=index,seconds=seconds,metric_values=[cost,.5,0.],source_block_ids=[index])
          for index,seconds,cost in ((1,2.,10.),(2,3.,9.))]
    (tmp_path/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    (tmp_path/'final-test.json').write_text(json.dumps(dict(policy_sha256='fixture',evaluation={'aggregate':{}})))
    records=training_records(tmp_path)
    assert records['committed_environment_steps']==[96,192]
    assert records['cumulative_update_seconds']==[2.,5.]
    assert records['method_workflow_seconds']==100.
    assert records['construction_seconds']==50.


def test_training_cost_difference_pairs_complete_batch_in_saved_order(tmp_path):
    report=dict(phase='complete',agents=8500,global_batch=5,completed_updates=2,
        adam_steps=160,metric_names=['cost','normalized_constraint_violation_mean','vio_voltage'],
        total_workflow_seconds=100.,construction_seconds=50.,final_policy_sha256='fixture')
    (tmp_path/'result.json').write_text(json.dumps(report))
    rows=[dict(update=update,seconds=2.,metric_values=[cost,.5,0.],source_block_ids=days)
          for update,days,cost in ((1,[37,91,52,9,8],10.),(2,[91,37,51,7,11],9.))]
    (tmp_path/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    (tmp_path/'final-test.json').write_text(json.dumps(dict(
        policy_sha256='fixture',evaluation={'aggregate':{'economic_cost_mean':99999.}})))
    naive=tmp_path/'naive';naive.mkdir()
    (naive/'result.json').write_text(json.dumps({'phase':'complete','format':'cs4-paired-training-v1'}))
    # File order is independent of the training updates; the episode identity is not.
    baseline=[dict(update=2,source_block_ids=[91,37,51,7,11],naive_cost=10.),
              dict(update=1,source_block_ids=[37,91,52,9,8],naive_cost=20.)]
    (naive/'updates.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in baseline))
    (naive/'episodes.jsonl').write_text('')
    records=training_records(tmp_path,naive_training_directory=naive)
    assert records['naive_training_cost']==[20.,10.]
    assert records['cost_difference']==[-10.,-1.]
    assert 'cost_reduction' not in records
    assert records['voltage_constraint_violation']==[0.,0.]
    assert records['committed_environment_steps']==[480,960]


def test_negative_naive_cost_preserves_gradmap_minus_naive_direction(tmp_path):
    report=dict(phase='complete',agents=1_000_000,global_batch=1,completed_updates=2,
        adam_steps=160,metric_names=['cost','normalized_constraint_violation_mean','vio_voltage'],
        total_workflow_seconds=100.,construction_seconds=50.,final_policy_sha256='fixture')
    (tmp_path/'result.json').write_text(json.dumps(report))
    rows=[dict(update=update,seconds=2.,metric_values=[cost,.5,0.],source_block_ids=[day])
          for update,day,cost in ((1,77,-12.),(2,78,-8.))]
    (tmp_path/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
    (tmp_path/'final-test.json').write_text(json.dumps(dict(
        policy_sha256='fixture',evaluation={'aggregate':{}})))
    naive=tmp_path/'naive';naive.mkdir()
    (naive/'result.json').write_text(json.dumps({'phase':'complete'}))
    baseline=[dict(update=update,source_block_id=day,naive_cost=-10.)
              for update,day in ((1,77),(2,78))]
    (naive/'episodes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in baseline))
    records=training_records(tmp_path,naive_training_directory=naive)
    assert records['cost_difference']==[-2.,2.]
    assert 'cost_reduction' not in records


def test_paired_comparison_reports_gradmap_minus_naive_mean_difference(tmp_path):
    for name, costs in (('gradmap', [-12., 90.]), ('fixed', [-10., 100.])):
        directory = tmp_path / name
        directory.mkdir()
        episodes = [dict(source_block_id=index, timeline_start=index * 96,
                         timeline_end=index * 96 + 95, evaluation_seed=12,
                         economic_cost=cost, normalized_constraint_violation=cost / 100)
                    for index, cost in enumerate(costs)]
        aggregate = dict(economic_cost_mean=sum(costs) / 2,
                         normalized_constraint_violation_mean=sum(costs) / 200)
        (directory / 'final-test.json').write_text(json.dumps(dict(evaluation=dict(
            aggregate=aggregate, per_seed=[dict(episodes=episodes)]))))
    records = comparison_records(tmp_path / 'gradmap', tmp_path / 'fixed')
    assert records['mean_cost_difference_gbp_per_day'] == -6.
    assert 'mean_cost_reduction_gbp_per_day' not in records
    assert abs(records['mean_normalized_constraint_reduction'] - .06) < 1e-12
    assert 'mean_reduction_percent' not in records
    assert records['gradmap_lower_days']['economic_cost'] == 2
