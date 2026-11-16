"""Summarize saved CS2 outcomes without rerunning any numerical program."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def finite_max(numbers):
    """Return a numeric maximum only when the recorded differences are finite."""
    if numbers is None:
        return None
    array = np.asarray(numbers, dtype=float)
    return float(np.max(array)) if np.isfinite(array).all() else None


def finite_mean(numbers):
    """Average identical nominal-batch entries without hiding nonfinite entries."""
    if numbers is None:
        return None
    array = np.asarray(numbers, dtype=float)
    return float(np.mean(array)) if np.isfinite(array).all() else None


def table_rows(records):
    rows = []
    for record in records:
        job = record['job'];report = record.get('report') or {}
        forward = report.get('forward') or {};gradient = report.get('gradient') or {}
        differences = gradient.get('differences') or {};dimensions = report.get('dimensions') or {}
        reference = report.get('reference') or {}
        fd_statuses = [gradient.get(name) for name in ('FD_plus_status', 'FD_minus_status')]
        internal_fd_converged = (all(status is not None
            and status['converged_count'] == job['batch_size']
            and all(status[name] for name in ('finite_voltage', 'finite_source_power', 'finite_measurements'))
            for status in fd_statuses) if gradient else None)
        rows.append({
            'id':job['id'],'kind':job['kind'],'network':job['network'],
            'configuration':job['configuration'],'platform':job['platform'],
            'batch_size':job['batch_size'],'status':record['status'],
            'phase':report.get('phase'),'buses':dimensions.get('buses'),
            'conductor_rows':dimensions.get('conductor_rows'),
            'energised_conductors':dimensions.get('energised_conductors'),
            'forward_valid':forward.get('valid',False),'gradient_valid':gradient.get('valid',False),
            'forward_ms':1000*forward['median_seconds'] if 'median_seconds' in forward else None,
            'gradient_ms':1000*gradient['median_seconds'] if 'median_seconds' in gradient else None,
            'voltage_error_pu':forward.get('max_voltage_error_pu'),
            'AD_mean':finite_mean(differences.get('AD')),
            'internal_FD_mean':finite_mean(differences.get('internal_FD')),
            'independent_FD':differences.get('independent_FD'),
            'independent_FD_converged':reference.get('FD_converged'),
            'internal_FD_converged':internal_fd_converged,
            'mean_AD_minus_internal_FD':finite_mean(differences.get('AD_minus_internal_FD')),
            'mean_AD_minus_independent_FD':finite_mean(differences.get('AD_minus_independent_FD')),
            'max_abs_AD_minus_internal_FD':finite_max(differences.get('absolute_internal_difference')),
            'max_relative_internal_difference':finite_max(differences.get('relative_internal_difference')),
            'max_abs_AD_minus_independent_FD':finite_max(differences.get('absolute_independent_difference')),
            'max_relative_independent_difference':finite_max(differences.get('relative_independent_difference')),
            'reference_kind':reference.get('kind'),
            'nominal_input_sha256':report.get('nominal_input_sha256'),
            'NVML_sampled_process_peak_bytes':record.get('sampled_NVML_process_peak_bytes'),
            'host_lifetime_peak_RSS_bytes':report.get('host_peak_RSS_bytes',report.get('host_peak_RSS_after_forward_bytes')),
            'JAX_allocator_lifetime_peak_bytes':(report.get('memory_after_gradient') or report.get('memory_after_forward') or {}).get('peak_bytes_in_use'),
            'dense_matrix_theoretical_bytes':record.get('theoretical_dense_matrix_bytes'),
            'native_adjoint_tolerance':job['native_adjoint_tolerance'],
            'native_adjoint_regularization':job['native_adjoint_regularization'],
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    raw_path = args.campaign/'matrix/results.json';metadata_path=args.campaign/'matrix/metadata.json'
    records=json.loads(raw_path.read_text());metadata=json.loads(metadata_path.read_text())
    expected={j['id'] for j in metadata['jobs']};assert len(records)==len(expected)
    assert {r['job']['id'] for r in records}==expected
    assert all(r['source_sha256']==metadata['source_sha256'] for r in records)
    for relative,sha in metadata['files'].items():
        assert hashlib.sha256((args.campaign/'matrix/source'/relative).read_bytes()).hexdigest()==sha,relative
    inputs={}
    for record in records:
        report=record.get('report')
        if not report:
            continue
        key=(record['job']['kind'],record['job']['network']);digest=report['nominal_input_sha256']
        if key in inputs:
            assert inputs[key]==digest,key
        inputs[key]=digest
        for section in ('forward','gradient'):
            measured=report.get(section)
            if measured:
                assert len(measured['seconds'])==record['job']['repeats']
                assert np.isfinite(measured['seconds']).all() and min(measured['seconds'])>0
                assert len(measured['statuses'])==record['job']['repeats']
    rows=table_rows(records)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (args.output/'summary.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
    bundle={'metadata':metadata,'records':records,'summary':rows,
        'counts':{'planned':len(records),'status':dict(Counter(r['status'] for r in records)),
            'forward_valid':sum(r['forward_valid'] for r in rows),'gradient_valid':sum(r['gradient_valid'] for r in rows)},
        'scope':{'inputs':'Identical nominal operating points; not a heterogeneous or random robustness study.',
            'gradient':'AD-FD differences are primary; pass flags are secondary. Only a common-load direction is checked.',
            'references':'ABC: admittance-equivalent OpenDSS; transmission: consistent ppci pandapower NR. Compact: frozen base/copy equivalence and internal FD only.',
            'memory':'JAX allocator and processRSS lifetime peaks; NVML sampled process GPU maximum includes external allocations. Not exact algorithm working sets.',
            'native':'User-requested1e-8 tolerance/zero regularization, explicit benchmark options; production defaults unchanged.',
            'hardware':metadata['gpu']}}
    (args.output/'measurements.json').write_text(json.dumps(bundle,indent=2,allow_nan=False)+'\n')
    print(json.dumps(bundle['counts']))


if __name__=='__main__':
    main()
