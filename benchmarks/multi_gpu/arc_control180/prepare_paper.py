"""Extract compact paper inputs from the archived ARC run and CPU dispatch replays."""
import hashlib
import json
from pathlib import Path
import numpy as np
from benchmarks.case_study_4.dispatch_plots import dispatch_records

ROOT=Path(__file__).resolve().parent
RESULTS=ROOT.parent/'results'
TRAIN=RESULTS/'train-h100nvl94x2-b4-e16-du10-pu40-lr600-control180-load040-weather-rerun-20261119/final-model'
EVAL=RESULTS/'evaluation-gpu1-20261119/9418026'
DAYS=(8,17,25)

def main():
    training=json.loads((TRAIN/'million.json').read_text())
    paired=[json.loads(line) for line in (EVAL/'paired-training/updates.jsonl').read_text().splitlines()]
    assert len(paired)==len(training['updates'])==400
    arrays={'update':np.arange(1,401),'cost_difference':np.array([r['cost_difference'] for r in paired]),
            'training_voltage':np.array([r['metrics']['vio_voltage'] for r in training['updates']])}
    arrays['environment_episodes']=np.cumsum([len(r['source_block_ids']) for r in training['updates']])
    arrays['training_wall_hours']=np.cumsum([r['provider_and_update_seconds'] for r in training['updates']])/3600
    for constraint in ('soc_end','temp_end'):
        arrays['training_'+constraint]=np.array([r['metrics']['vio_'+constraint] for r in training['updates']])
    for actual,baseline in zip(training['updates'],paired,strict=True):
        assert actual['source_block_ids']==baseline['source_block_ids']
        assert actual['metrics']['cost']==baseline['gradmap_cost']
    scores={name:json.loads((EVAL/name/'final-test.json').read_text())['evaluation']['aggregate']
            for name in ('naive','gradmap')}
    provenance=dict(job_id=9418026,days_zero_based=list(DAYS),source_days=[365+d for d in DAYS],
        test_scores=scores,training_runtime=training['runtime'],training_total_seconds=training['total_seconds'],
        global_parallel_envs=4,episode_batch_size=16,updates=400,proximal_updates=80,
        physical_variant=training['physical_variant'],dual_learning_rates=training['dual_learning_rates'],
        dataset=training['dataset'],parameter_count=training['parameter_count'],
        policy_sha256=json.loads((EVAL/'gradmap/final-test.json').read_text())['policy_sha256'],
        dispatch_backend='CPU sparsax_klu; figures only, original GPU test scores retained',dispatch_days={},
        source_sha256={})
    for day in DAYS:
        folder=EVAL/'dispatch-all-test-cpu-20261120'/f'day-{day:02d}-source-{365+day}'
        report,methods=dispatch_records(folder)
        assert report['episode']['source_block_id']==365+day
        provenance['dispatch_days'][str(day)]=dict(control_counts=report['control_counts'],methods=report['methods'])
        for method in ('Naive','GradMAP'):
            stem=f'day{day}_{method}'
            arrays[stem+'_heatmap']=methods[method]['heatmap']
            for key in ('phase_voltage_min','phase_voltage_max'):
                arrays[stem+'_'+key]=methods[method]['traces'][key]
            assert np.asarray(methods[method]['traces']['network_converged']).all()
            for name in ('heatmap.npz','timeseries.json'):
                path=folder/method.lower()/name
                provenance['source_sha256'][str(path.relative_to(RESULTS))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for path in (TRAIN/'million.json',EVAL/'paired-training/updates.jsonl',EVAL/'gradmap/final-test.json',EVAL/'naive/final-test.json'):
        provenance['source_sha256'][str(path.relative_to(RESULTS))]=hashlib.sha256(path.read_bytes()).hexdigest()
    np.savez_compressed(ROOT/'paper_data.npz',**arrays)
    (ROOT/'paper_metrics.json').write_text(json.dumps(provenance,indent=2)+'\n')

if __name__=='__main__':main()
