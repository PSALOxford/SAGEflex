"""Archive small published PF measurements and hashes without copying arrays."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .matched_plots import file_sha256


def archive_manifest(document, output):
    encoded=json.dumps(document,sort_keys=True,separators=(',',':')).encode()
    digest=hashlib.sha256(encoded).hexdigest()
    path=output/'manifests'/f'{digest}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(document,indent=2)+'\n')
    return digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',type=Path,required=True)
    parser.add_argument('--matched',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    primary=json.loads((args.primary/'primary-coverage.json').read_text())
    matched=json.loads((args.matched/'matched-summary.json').read_text())
    cpu=[]
    for network in primary['networks']:
        for report_name in network['reports']:
            report_path=Path(report_name);report=json.loads(report_path.read_text())
            input_path=report_path.parent/'inputs.npz'
            with np.load(input_path) as archive:
                multipliers=archive['multipliers']
                inputs=dict(path=str(input_path),file_sha256=file_sha256(input_path),
                    multipliers_sha256=hashlib.sha256(multipliers.tobytes()).hexdigest(),
                    shape=list(multipliers.shape),dtype=str(multipliers.dtype))
            protocol={name:value for name,value in report['protocol'].items() if name!='voltage_rows'}
            rows=np.asarray(report['protocol']['voltage_rows'],dtype='<i8')
            protocol['voltage_row_count']=len(rows)
            protocol['voltage_rows_int64_sha256']=hashlib.sha256(rows.tobytes()).hexdigest()
            runtime_manifest=archive_manifest(report['runtime'],args.output)
            manifest=archive_manifest(dict(runtime_manifest_sha256=runtime_manifest,protocol=protocol,inputs=inputs,
                normalization=report.get('normalization')),args.output)
            for timing in report['cpu']:
                if timing['batch_size'] not in (1,100):
                    continue
                assert len(timing['seconds'])==5
                fields=('processes','batch_size','seconds','median_seconds','solves_per_second',
                    'converged_count','reference_converged','reference_voltage_finite',
                    'max_voltage_error_pu','max_voltage_error_all_nodes_pu','matched',
                    'finite','repetition_diagnostics','worker_pids','start_method',
                    'actual_unique_worker_count')
                cpu.append(dict(kind=report['kind'],network=report['case'],
                    source_report=report_name,source_report_sha256=file_sha256(report_path),
                    manifest_sha256=manifest,measurement={name:timing[name] for name in fields if name in timing}))
    gpu=[]
    for point in matched['gpu']:
        path=Path(point['report']);report=json.loads(path.read_text())
        assert file_sha256(path)==point['report_sha256'] and len(report['seconds'])==5
        runtime_manifest=archive_manifest(report['runtime'],args.output)
        manifest=archive_manifest(dict(runtime_manifest_sha256=runtime_manifest,protocol=report['protocol'],
            invocation=report['invocation'],canonical_source_checks=report.get('canonical_source_checks'),
            canonical_version_checks=report.get('canonical_version_checks')),args.output)
        fields=('kind','case','phase','batch_size','seconds','median_seconds','solves_per_second',
            'repetitions','solver_converged_and_finite','matched','multipliers_sha256','multiplier_shape',
            'nominal_load_sha256','voltage_rows_sha256','voltage_rows_count','oracle_report_sha256',
            'oracle_source','oracle_converged','input_transfer_seconds','lower_compile_seconds',
            'first_execute_seconds','warmup_seconds','voltage_transfer_seconds','last_voltage_sha256',
            'numerical_check_scope','timing_scope')
        gpu.append(dict(source_report=str(path),source_report_sha256=point['report_sha256'],
            inputs_file_sha256=file_sha256(path.parent/'inputs.npz'),manifest_sha256=manifest,
            measurement={name:report[name] for name in fields if name in report}))
    ratios=[]
    for ratio in matched['qualified_ratios']:
        identity=archive_manifest(ratio['identity'],args.output)
        ratios.append({name:value for name,value in ratio.items() if name!='identity'}
                      |dict(identity_manifest_sha256=identity))
    document=dict(scope=matched['scope'],primary_totals=primary['totals'],cpu=cpu,gpu=gpu,
        qualified_ratios=ratios,worker_scaling=primary['worker_scaling'],
        unvalidated_points=primary['unvalidated_points'],
        input_hash_scope='File hashes cover the stored inputs; multiplier hashes cover exact array bytes. Large arrays and source files are not copied.',
        cpu_status_scope='Recorded CPU aggregates are retained as recorded. Older spawn records lack per-repetition voltage/status arrays; no missing fields are invented.',
        provenance=dict(primary_sha256=file_sha256(args.primary/'primary-coverage.json'),
            matched_sha256=file_sha256(args.matched/'matched-summary.json'),comparisons=matched['comparisons'],
            exporter_sha256=file_sha256(Path(__file__))))
    assert len(cpu)==292 and len(gpu)==146 and len(ratios)==280
    (args.output/'measurements.json').write_text(json.dumps(document,indent=2)+'\n')
    files={str(path.relative_to(args.output)):file_sha256(path)
           for path in sorted(args.output.rglob('*.json')) if path.name!='MANIFEST.json'}
    (args.output/'MANIFEST.json').write_text(json.dumps(dict(files=files),indent=2)+'\n')
    print(json.dumps(dict(cpu=len(cpu),gpu=len(gpu),qualified_ratios=len(ratios),files=len(files))))


if __name__=='__main__':
    main()
