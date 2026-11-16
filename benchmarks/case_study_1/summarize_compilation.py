"""Export CS1 compilation and warm-up windows from saved GPU measurements."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmarks.case_study_1.jit_plots import plot_jit_boundaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study = Path(__file__).parent
    parser.add_argument('--records', type=Path,
        default=study/'records/2026-11-15-agent-env-boundaries-gpu1.json')
    parser.add_argument('--output', type=Path,
        default=study/'results/2026-11-16-local-gpu-summary')
    args = parser.parse_args()
    bundle = json.loads(args.records.read_text())
    records = bundle['jit_records']
    groups = defaultdict(list)
    for record in records:
        if record['status'] == 'completed':
            groups[(record['environment'], record['boundary'], record['num_envs'])].append(record)
    summaries = []
    for (environment, boundary, batch), seeds in sorted(groups.items()):
        summary = dict(environment=environment, network=seeds[0]['network'],
            num_agents=seeds[0]['num_agents'], num_envs=batch, boundary=boundary,
            seed_count=len(seeds), seeds=[seed['seed'] for seed in seeds])
        measurements = {
            'compile_seconds': [seed['compile_seconds'] for seed in seeds],
            'warmup_seconds': [seed['warmup_seconds'] for seed in seeds],
            'program_preparation_seconds': [seed['progress']['program_preparation_seconds'] for seed in seeds],
            'other_program_preparation_seconds': [seed['progress']['program_preparation_seconds']
                - seed['compile_seconds'] for seed in seeds],
            'interface_shape_seconds': [seed['progress']['interface_shape_seconds'] for seed in seeds],
            'setup_preload_seconds': [seed['progress']['setup_preload_seconds'] for seed in seeds],
        }
        for metric, samples in measurements.items():
            summary[metric+'_mean'] = float(np.mean(samples))
            summary[metric+'_sample_std'] = float(np.std(samples, ddof=1))
        summaries.append(summary)
    args.output.mkdir(parents=True, exist_ok=True)
    document = dict(
        scope='Saved-only summary of explicit outer JAX compilation, setup and discarded warm-up; no training or numerical replay.',
        source_path=str(args.records),
        source_sha256=hashlib.sha256(args.records.read_bytes()).hexdigest(),
        source_record_count=len(records), summary_count=len(summaries),
        timing={
            'compile_seconds':'Sum of timed outer-program lower().compile() calls, including tracing/lowering inside those calls. Not total JAX initialization or process startup.',
            'warmup_seconds':'One discarded complete 10-update trainer execution, timed after explicit outer compilation; not a committed learning window.',
            'program_preparation_seconds':'Encloses compile_boundary, including the explicit compile calls and other program/shape preparation.',
            'other_program_preparation_seconds':'program_preparation_seconds minus compile_seconds; excludes the separate interface_shape_seconds window.',
            'interface_shape_seconds':'Earlier interface-shape preparation, before compile_boundary.',
            'setup_preload_seconds':'Earlier environment/learner setup and profile preload window.',
            'statistics':'One compilation measurement per seed and configuration. Mean and sample standard deviation across seeds 42,43,44; timing repetitions are not extra compilation samples.',
        }, summaries=summaries)
    (args.output/'compilation-summary.json').write_text(json.dumps(document, indent=2)+'\n')
    with (args.output/'compilation-summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    plot_jit_boundaries(records, args.output/'figures')
    plt.close('all')
    print(json.dumps(dict(summary_count=len(summaries), output=str(args.output))))


if __name__ == '__main__':
    main()
