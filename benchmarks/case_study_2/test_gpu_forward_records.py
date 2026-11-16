"""Saved-data checks for input pairing and the scope of reported GPU errors."""

import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from benchmarks.case_study_2.gpu_forward import (
    cpu_lineage, file_sha256, multiplier_checks, paired_cpu_timings, pairing_context, voltage_differences,
)


@pytest.fixture
def saved_pair(tmp_path):
    directory=tmp_path/'cpu';directory.mkdir()
    source=tmp_path/'source'
    parallel=source/'benchmarks/case_study_2/parallel.py'
    parallel.parent.mkdir(parents=True)
    parallel.write_text("import multiprocessing as mp\ncontext=mp.get_context('spawn')\n")
    scenarios=np.random.default_rng(0).uniform(.8,1.2,(100,3))
    np.savez(directory/'inputs.npz',multipliers=scenarios)
    runtime=dict(cpu_model='Measured CPU',platform='Measured platform',cpu_affinity=[0,1],
        source_sha256={'benchmarks/case_study_2/parallel.py':file_sha256(parallel)},
        network_files_sha256={'case-file':'same-network'},versions={'jax':'measured-version'})
    report=dict(case='case14',kind='transmission',runtime=runtime,reference='pandapower prepared',
        protocol=dict(reference_mode='prepared'),invocation=dict(reference='prepared'),
        cpu=[dict(processes=1,batch_size=100,median_seconds=2.,matched=True),
             dict(processes=100,batch_size=100,median_seconds=.1,matched=None)])
    path=directory/'results.json';path.write_text(json.dumps(report))
    gpu_runtime=runtime|dict(device_kind='Measured GPU',cpu_affinity=[2])
    context=pairing_context(gpu_runtime,dict(case='case14',kind='transmission',reference='prepared'))
    inputs=multiplier_checks(scenarios,[directory])
    return directory,source,path,report,gpu_runtime,context,inputs


def test_pairing_uses_actual_scenario_prefix_not_a_nominal_batch(tmp_path):
    directory=tmp_path/'cpu';directory.mkdir()
    scenarios=np.random.default_rng(0).uniform(.8,1.2,(100,3))
    np.savez(directory/'inputs.npz',multipliers=scenarios)
    checks=multiplier_checks(scenarios[:10],[directory])
    assert checks[0]['matched'] and checks[0]['checked_scenarios']==10
    with pytest.raises(ValueError,match='input prefix differs'):
        multiplier_checks(np.ones((10,3)),[directory])


def test_auxiliary_node_difference_stays_visible():
    reference=np.ones((3,4))
    measured=reference.copy();measured[:,1]+=1e-8;measured[:,3]+=.1
    active,whole,finite=voltage_differences(measured,reference,np.asarray([0,1,2]),chunk_size=2)
    assert finite
    np.testing.assert_allclose(active,1e-8,rtol=1e-7)
    np.testing.assert_allclose(whole,.1)


def test_speedup_requires_both_actual_cpu_and_gpu_validation(saved_pair):
    directory,source,path,report,runtime,context,inputs=saved_pair
    lineage=cpu_lineage(runtime,[directory],context=context,input_checks=inputs,source_root=source)
    paired=paired_cpu_timings(lineage,100,.01,matched=True,context=context)
    assert paired[0]['speedup_cpu_over_gpu']==200.
    assert paired[1]['speedup_cpu_over_gpu'] is None
    assert paired[0]['identity']['worker_start_method']=='spawn'
    assert paired[0]['start_method_origin']['kind']=='source_declared'
    unavailable=paired_cpu_timings(lineage,100,.01,matched=None,context=context)
    assert all(row['speedup_cpu_over_gpu'] is None for row in unavailable)
    unknown_start=cpu_lineage(runtime,[directory],context=context,input_checks=inputs,source_root=None)
    assert unknown_start[0]['identity']['worker_start_method'] is None
    assert all(row['speedup_cpu_over_gpu'] is None for row in
        paired_cpu_timings(unknown_start,100,.01,matched=True,context=context))
    report['cpu'][0]['median_seconds']=3.;path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='report changed'):
        paired_cpu_timings(lineage,100,.01,matched=True,context=context)
    report['runtime']['cpu_model']=None;path.write_text(json.dumps(report))
    unknown_host=cpu_lineage(runtime,[directory],context=context,input_checks=inputs,source_root=source)
    assert unknown_host[0]['identity']['cpu_model'] is None
    assert all(row['speedup_cpu_over_gpu'] is None for row in
        paired_cpu_timings(unknown_host,100,.01,matched=True,context=context))


def test_cpu_hardware_is_bound_to_the_declared_gpu_pair(saved_pair):
    directory,source,path,report,runtime,context,inputs=saved_pair
    lineage=cpu_lineage(runtime,[directory],context=context,input_checks=inputs,source_root=source)
    original=paired_cpu_timings(lineage,100,.01,matched=True,context=context)[0]
    report['runtime']['cpu_model']='Other measured CPU';path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='pairing identity differs'):
        cpu_lineage(runtime,[directory],context=context,input_checks=inputs,source_root=source)
    explicit=pairing_context(runtime,dict(case='case14',kind='transmission',reference='prepared',
        expected_cpu_model='Other measured CPU'))
    lineage=cpu_lineage(runtime,[directory],context=explicit,input_checks=inputs,source_root=source)
    cross_host=paired_cpu_timings(lineage,100,.01,matched=True,context=explicit)[0]
    assert cross_host['speedup_cpu_over_gpu']==200.
    assert cross_host['series_key']!=original['series_key']
    assert 'Other measured CPU' in cross_host['series_label']


def test_reference_mode_cannot_be_relabelled_as_the_prepared_arm(saved_pair):
    directory,source,path,report,runtime,context,inputs=saved_pair
    lineage=cpu_lineage(runtime,[directory],context=context,input_checks=inputs,source_root=source)
    original=paired_cpu_timings(lineage,100,.01,matched=True,context=context)[0]
    report['reference']='pandapower public'
    report['protocol']['reference_mode']='public';report['invocation']['reference']='public'
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError,match='pairing identity differs'):
        cpu_lineage(runtime,[directory],context=context,input_checks=inputs,source_root=source)
    public=pairing_context(runtime,dict(case='case14',kind='transmission',reference='public'))
    lineage=cpu_lineage(runtime,[directory],context=public,input_checks=inputs,source_root=source)
    comparison=paired_cpu_timings(lineage,100,.01,matched=True,context=public)[0]
    assert comparison['speedup_cpu_over_gpu']==200.
    assert comparison['series_key']!=original['series_key']
    assert 'pandapower public' in comparison['series_label']


def test_compact_lineage_checks_factory_without_requiring_unused_cpu_wrappers(saved_pair):
    directory,source,path,report,runtime,_,inputs=saved_pair
    runtime=json.loads(json.dumps(runtime))
    factory='benchmarks/case_study_2/compact_opendss.py'
    core='src/sageflex/networks/ieee8500.py'
    network='src/sageflex/data/networks/ieee8500/network.npz'
    report.update(case='ieee8500',kind='distribution',reference='OpenDSS equivalent',
        protocol=dict(seed=0,reference_start_method='prepared-fork'))
    report['runtime'].update(cpu_model=None,platform=None,
        source_sha256={core:'same-core',factory:'same-factory',
            'benchmarks/case_study_2/parallel.py':'actual-new-CPU-wrapper'},
        network_files_sha256={network:'same-network'},versions={'jax':'same-package'})
    runtime.update(source_sha256={core:'same-core',factory:'same-factory',
        'benchmarks/case_study_2/parallel.py':'unused-old-GPU-wrapper'},
        network_files_sha256={network:'same-network','unrelated-case-file':'extra'},
        versions={'jax':'same-package','unrelated-GPU-package':'extra'})
    path.write_text(json.dumps(report))
    canonical=source/'canonical';canonical.mkdir()
    (canonical/'metadata.json').write_text(json.dumps(dict(case='ieee8500',seed=0,
        source_sha256='same-factory')))
    (canonical/'provenance.json').write_text(json.dumps(dict(
        source_sha256={core:'same-core',factory:'same-factory',network:'same-network'},
        versions={'jax':'same-package'},actual_cpu_report_sha256=file_sha256(path))))
    context=pairing_context(runtime,dict(case='ieee8500',kind='distribution',reference='prepared'))
    lineage=cpu_lineage(runtime,[directory],context=context,input_checks=inputs,source_root=source,
        canonical_directory=canonical)
    assert lineage[0]['matched']
    assert lineage[0]['compact_canonical_checks']['cpu_wrapper_source_sha256'][
        'benchmarks/case_study_2/parallel.py']=='actual-new-CPU-wrapper'
    compared=paired_cpu_timings(lineage,100,.01,matched=True,context=context)
    assert all(row['identity']['cpu_model'] is None and not row['identity_qualified']
        and row['speedup_cpu_over_gpu'] is None for row in compared)
    runtime['source_sha256'][factory]='changed-factory'
    with pytest.raises(ValueError,match='scientific or pairing identity differs'):
        cpu_lineage(runtime,[directory],context=context,input_checks=inputs,source_root=source,
            canonical_directory=canonical)


def test_cpu_source_alias_is_one_observation_but_independent_equal_reports_remain(saved_pair):
    directory,source,_,_,runtime,context,_=saved_pair
    alias=directory.with_name('alias');alias.symlink_to(directory,target_is_directory=True)
    independent=directory.with_name('independent');shutil.copytree(directory,independent)
    directories=[directory,alias,independent]
    with np.load(directory/'inputs.npz') as archive:
        inputs=multiplier_checks(archive['multipliers'],directories)
    lineage=cpu_lineage(runtime,directories,context=context,input_checks=inputs,source_root=source)
    compared=paired_cpu_timings(lineage,100,.01,matched=True,context=context)
    assert len(compared)==4
    identities={(Path(row['source_report']).resolve(),row['source_report_sha256'],
        row['processes'],row['batch_size']) for row in compared}
    assert len(identities)==4
    assert {row['source_report_sha256'] for row in compared}=={lineage[0]['report_sha256']}
    assert {Path(row['source_report']).resolve() for row in compared}=={
        directory/'results.json',independent/'results.json'}
