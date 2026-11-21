"""Extract CS4 paper inputs from the independent fleet and one complete heldout replay."""
import hashlib
import json
from pathlib import Path
import numpy as np
from benchmarks.case_study_4.dispatch_plots import dispatch_records

ROOT=Path(__file__).resolve().parent
RUN=ROOT.parent/'results/train-h100nvl94x2-b4-e16-du10-pu40-lr600-control180-load040-independent120-20261120/attempt-02'
ANALYSIS=RUN/'analysis-20261121'
EVALUATION=ROOT/'normalized-test31'
DAYS=(8,17,25)

def main():
    training=json.loads((RUN/'million.json').read_text())
    paired=[json.loads(line) for line in (ANALYSIS/'matched-training-costs/updates.jsonl').read_text().splitlines()]
    assert training['phase']=='complete' and len(training['updates'])==len(paired)==400
    assert [row['update'] for row in paired]==list(range(1,401))
    arrays=dict(update=np.arange(1,401),cost_difference=np.asarray([row['cost_difference'] for row in paired]),
        training_voltage=np.asarray([row['metrics']['vio_voltage'] for row in training['updates']]),
        environment_episodes=np.cumsum([len(row['source_block_ids']) for row in training['updates']]),
        training_wall_hours=np.cumsum([row['provider_and_update_seconds'] for row in training['updates']])/3600)
    for name in ('soc_end','temp_end'):
        arrays['training_'+name]=np.asarray([row['metrics']['vio_'+name] for row in training['updates']])
    for original,baseline in zip(training['updates'],paired,strict=True):
        assert original['source_block_ids']==baseline['source_block_ids']
        assert original['metrics']['cost']==baseline['gradmap_cost']
    workflow=json.loads((EVALUATION/'workers/gpu0/workflow.json').read_text())
    assert workflow['phase']=='complete' and workflow['completed_days']==31
    reports=[];decoded=[];source_sha={}
    comparisons=[]
    for day in range(31):
        folder=EVALUATION/f'day-{day:02d}-source-{365+day}'
        report,methods=dispatch_records(folder)
        assert report['episode']['source_block_id']==365+day and report['agents']==1020000
        assert report['policy_sha256']=='4d9574895f56380fd5869dfefa01d490bee425f773d2486b3782a8c1f0af6a95'
        previous=ANALYSIS/'test31-native-gpu'/folder.name
        previous_report,previous_methods=dispatch_records(previous)
        for field in ('reset_key','initial_action_key','initial_environment_key','evaluation_seed','episode'):
            assert report[field]==previous_report[field]
        for method in ('Naive','GradMAP'):
            traces=methods[method]['traces'];active=np.asarray(traces['active'])
            assert active.all() and len(active)==96 and np.asarray(traces['network_converged']).all()
            assert traces['cost'].dtype==np.float32 and np.isfinite(traces['cost']).all()
            assert np.isfinite(traces['normalized_constraint_violation']).all()
            for values in traces['agent_normalized_violation'].values():assert np.isfinite(values).all()
            comparisons.append(dict(day=day,method=method,
                economic_cost_difference=report['methods'][method]['economic_cost']-previous_report['methods'][method]['economic_cost'],
                voltage_event_difference=report['methods'][method]['network_violation_steps']['voltage']-previous_report['methods'][method]['network_violation_steps']['voltage'],
                heatmap_max_absolute_difference=float(np.max(np.abs(methods[method]['heatmap']-previous_methods[method]['heatmap'])))))
            for name in ('timeseries.json','heatmap.npz'):
                p=folder/method.lower()/name
                source_sha[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
        reports.append(report);decoded.append(methods)
    scores={}
    for method in ('Naive','GradMAP'):
        episodes=[]
        for report,methods in zip(reports,decoded,strict=True):
            t=methods[method]['traces'];active=np.asarray(t['active'])
            agent={name:dict(normalized=float(np.sum(values[active],dtype=np.float64)),
                events=int(np.sum(t['raw_constraint_events'][name][active],dtype=np.int64)),
                applicable=int(np.sum(t['agent_applicable_events'][name][active],dtype=np.int64)))
                for name,values in t['agent_normalized_violation'].items()}
            global_metrics={name:dict(normalized=float(np.sum(np.where(t['network_applicability'][name],values,0.0)[active],dtype=np.float64)),
                events=int(np.count_nonzero(active & t['network_applicability'][name] & (t['network_raw_violation'][name]>1e-8))),
                applicable=int(np.count_nonzero(active & t['network_applicability'][name])))
                for name,values in t['network_normalized_violation'].items()}
            episodes.append(dict(source=report['episode']['source_block_id'],economic_cost=float(np.sum(t['cost'][active],dtype=np.float64)),
                normalized_constraint_violation=float(np.sum(t['normalized_constraint_violation'][active],dtype=np.float64)),
                agent_constraints=agent,global_constraints=global_metrics))
        score=dict(episode_count=31,step_count=2976,economic_cost_mean=float(np.mean([e['economic_cost'] for e in episodes])),
            normalized_constraint_violation_mean=float(np.mean([e['normalized_constraint_violation'] for e in episodes])),
            agent_constraints={},global_constraints={},episodes=episodes)
        for scope in ('agent_constraints','global_constraints'):
            for name in episodes[0][scope]:
                values=[e[scope][name] for e in episodes]
                events=sum(v['events'] for v in values);applicable=sum(v['applicable'] for v in values)
                score[scope][name]=dict(mean_episode_normalized_magnitude=float(np.mean([v['normalized'] for v in values])),
                    violation_events=events,applicable_events=applicable,frequency=events/applicable)
        scores[method]=score
    provenance=dict(phase='complete',job_id=9432180,days_zero_based=list(DAYS),source_days=[365+d for d in DAYS],
        test_scores=scores,training_runtime=training['runtime'],training_total_seconds=training['total_seconds'],
        median_fresh_update_seconds=float(np.median([row['seconds'] for row in training['updates']])),
        global_parallel_envs=4,episode_batch_size=16,updates=400,proximal_updates=80,
        physical_variant=training['physical_variant'],dual_learning_rates=training['dual_learning_rates'],dataset=training['dataset'],
        parameter_count=training['parameter_count'],policy_sha256=reports[0]['policy_sha256'],
        sampling='120independentfleets usingSeedSequence42childstreams forratings,6batterycoefficients andlocalplacements; sharedsourceprofiles/weather unchanged.',
        dispatch_backend='GPU0 RTX PRO5000Blackwell/native_lu; onecompleteenvironment pertrajectory; samecomplete31run suppliesalltableanddispatchscores.',
        evaluation_runtime=workflow['runtime'],dispatch_days={},source_sha256=source_sha,
        metric_formula='Public evaluator: perstepF32sum(maskedagentnormalized)/configuredtypecount; F32orderedaggregate; activeF64timesum perepisode then31mean.',
        prior_native_dispatch_comparison=comparisons)
    for day in DAYS:
        report,methods=reports[day],decoded[day]
        provenance['dispatch_days'][str(day)]=dict(control_counts=report['control_counts'],methods=report['methods'])
        for method in ('Naive','GradMAP'):
            stem=f'day{day}_{method}';arrays[stem+'_heatmap']=methods[method]['heatmap']
            for key in ('phase_voltage_min','phase_voltage_max'):arrays[stem+'_'+key]=methods[method]['traces'][key]
    for p in (RUN/'million.json',RUN/'fleet-sampling.npz',ANALYSIS/'matched-training-costs/updates.jsonl',ROOT/'normalized_dispatch.py',ROOT/'evaluate.py'):
        provenance['source_sha256'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    np.savez_compressed(ROOT/'paper_data.npz',**arrays)
    (ROOT/'paper_metrics.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(json.dumps({method:{key:score[key] for key in ('economic_cost_mean','normalized_constraint_violation_mean')} for method,score in scores.items()}))

if __name__=='__main__':main()
