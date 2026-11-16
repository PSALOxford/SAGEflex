"""Check the scientific scope of saved-data GPU/CPU comparisons."""

import json

from benchmarks.case_study_2.matched_plots import compared_measurements, file_sha256


def test_primary_projection_excludes_probe_aliases_and_unqualified_ratios(tmp_path):
    primary=tmp_path/'primary';primary.mkdir()
    cpu=tmp_path/'cpu';cpu.mkdir()
    (tmp_path/'unused').mkdir()
    source=cpu/'results.json';source.write_text('{"fixture":"primary-five-call-report"}')
    probe=tmp_path/'probe.json';probe.write_text('{"fixture":"one-call-memory-probe"}')
    raw=tmp_path/'gpu.json';raw.write_text(json.dumps(dict(seconds=[.1]*5)))
    points=[dict(network='example',nodes=3,batch_size=100,workers=worker) for worker in (1,100)]
    (primary/'coverage-summary.json').write_text(json.dumps(dict(points=points)))
    (primary/'primary-coverage.json').write_text(json.dumps(dict(
        networks=[dict(network='example',reports=[str(source)])])))
    paired=dict(processes=1,cpu_seconds=2.,cpu_reference_matched=True,
        speedup_cpu_over_gpu=20.,source_report=str(source),
        source_report_sha256=file_sha256(source),identity={'fixture':'qualified-primary'})
    alias=dict(paired,source_report=str(tmp_path/'unused'/'..'/'cpu'/'results.json'))
    unqualified=dict(paired,processes=100,speedup_cpu_over_gpu=None)
    probe_pair=dict(paired,source_report=str(probe),source_report_sha256=file_sha256(probe))
    comparison=tmp_path/'comparison.json'
    comparison.write_text(json.dumps(dict(rows=[dict(kind='transmission',network='example',
        batch_size=100,phase='complete',report=str(raw),report_sha256=file_sha256(raw),
        gpu_seconds=.1,gpu_oracle_matched=True,solver_converged_and_finite=True,
        cpu=[paired,alias,unqualified,probe_pair])])))
    selected=compared_measurements(primary,[comparison])
    assert len(selected['cpu'])==2 and len(selected['gpu'])==1
    assert len(selected['qualified_ratios'])==1
    assert selected['qualified_ratios'][0]['speedup']==20.
