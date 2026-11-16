"""Protect the declared CS2 workload/device matrix without executing benchmarks."""

import importlib.util
from pathlib import Path


def test_solver_controls_and_representative_batches():
    path = Path(__file__).with_name('run.py')
    spec = importlib.util.spec_from_file_location('cs2_run',path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    jobs = module.experiment_jobs({'distribution':['ieee13','4Bus-DY-Bal'],
        'transmission':['case14','case5']},(1,10,30,100,300),3,30,
        native_tolerance=1e-8,native_regularization=0.)
    assert len(jobs)==48
    assert {j['batch_size'] for j in jobs if j['network']=='4Bus-DY-Bal'}=={1}
    assert {j['batch_size'] for j in jobs if j['network']=='case14'}=={1,10,30,100,300}
    dense = [j for j in jobs if j['configuration'].startswith('dense')]
    assert {j['platform'] for j in dense}=={'cpu','cuda'}
    assert all(j['solver']=='native_bicgstab' and j['power_flow']=='explicit_zbus' for j in dense)
    assert all(j['warmups']==3 and j['repeats']==30 for j in jobs)
    assert all(j['native_adjoint_tolerance']==1e-8 and j['native_adjoint_regularization']==0. for j in jobs)
    cloud = module.experiment_jobs({'distribution':['ieee8500'],
        'transmission':['GBnetwork']},(1,10),3,30,
        configurations=('sparse_gpu','cudss_gpu'))
    assert len(cloud)==4
    assert all(j['platform']=='cuda' and j['solver']=='spineax_cudss' for j in cloud)
