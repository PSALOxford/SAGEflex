"""Keep compact evidence for the completed million-agent test comparison."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from benchmarks.case_study_4.plots import comparison_records


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--fixed',type=Path,required=True)
    parser.add_argument('--dataset',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    gradmap=args.run/'run/gradmap';fixed=args.fixed/'run/fixed'
    for method,directory,names in (
        ('gradmap',gradmap,('result.json','metrics.jsonl','final-test.json','protocol.json','learner-final.json')),
        ('fixed',fixed,('result.json','final-test.json')),
    ):
        report=json.loads((directory/'result.json').read_text());assert report['phase']=='complete'
        target=args.output/method;target.mkdir(exist_ok=True)
        for name in names:shutil.copy2(directory/name,target/name)
        provenance=dict(actual_directory=str(directory.resolve()),
            config_sha256=file_sha256(directory/'config.py'),
            file_sha256={name:file_sha256(directory/name) for name in names})
        if method=='gradmap':
            checkpoint=json.loads((directory/'learner-final.json').read_text())
            provenance.update(checkpoint_sha256=checkpoint['checkpoint_sha256'],
                checkpoint_bytes=(directory/'learner-final.msgpack').stat().st_size,
                final_policy_sha256=report['final_policy_sha256'],
                final_policy_bytes=(directory/'final-policy.msgpack').stat().st_size,
                normalization_sha256=file_sha256(directory/'normalization.npz'))
        else:
            provenance['runtime_scope']='The fixed method has no separate runtime/dataset document. Its frozen launch plan, exact source overlays, configuration and independently hashed dataset identify the run; no GradMAP runtime is relabeled as a fixed measurement.'
            launch = args.fixed / 'launch.sh'
            provenance['launch_sha256'] = file_sha256(launch)
            provenance['declared_environment_lines'] = [
                line for line in launch.read_text().splitlines()
                if line.startswith(('export ', 'unset '))
            ]
        (target/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    for source,name in ((args.run/'plan.json','gradmap-launch-plan.json'),
                        (args.fixed/'plan.json','fixed-launch-plan.json'),
                        (args.fixed/'run/workflow.json','fixed-workflow.json'),
                        (args.run/'source/SOURCE-MANIFEST.json','source-manifest.json')):
        shutil.copy2(source,args.output/name)
    components=('manifest.json','agent.csv','demand.csv','solar.csv','heat_pump.csv',
                'distribution_demand.csv','profile_clock.csv','encoding.json')
    dataset=dict(path=str(args.dataset.resolve()),
        components={name:dict(bytes=(args.dataset/name).stat().st_size,
                             sha256=file_sha256(args.dataset/name)) for name in components})
    (args.output/'dataset-manifest.json').write_text(json.dumps(dataset,indent=2)+'\n')
    comparison = comparison_records(gradmap, fixed)
    summary = {name: comparison[name] for name in (
        'mean_cost_difference_gbp_per_day', 'gradmap_lower_days', 'comparison_scope',
        'constraint_scope', 'source_sha256')}
    (args.output/'comparison-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    files={str(path.relative_to(args.output)):file_sha256(path)
           for path in sorted(args.output.rglob('*')) if path.is_file() and path.name!='MANIFEST.json'}
    (args.output/'MANIFEST.json').write_text(json.dumps(dict(
        scope='Completed GradMAP 200 updates and final 31-day GradMAP/fixed evaluation. Original 200 training rows and all 31 daily KPIs are copied unchanged. Large arrays, checkpoints and source code are represented by their recorded or independently checked hashes, not copied.',
        exporter_sha256=file_sha256(Path(__file__)),files=files),indent=2)+'\n')
    print(json.dumps(dict(files=len(files),training_rows=200,test_days_per_method=31)))


if __name__=='__main__':
    main()
