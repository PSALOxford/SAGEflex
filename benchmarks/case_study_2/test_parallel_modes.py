"""Public CPU CLI checks for saved scenario provenance and oracle scope."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.skipif(sys.platform != 'linux', reason='Prepared-fork memory measurements use Linux procfs.')
def test_chunked_fork_cli_preserves_input_provenance(tmp_path):
    output = tmp_path/'compact'
    environment = os.environ | dict(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='',
        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        SPARSAX_NUM_THREADS='1', NUMBA_NUM_THREADS='1', MPLBACKEND='Agg',
        MPLCONFIGDIR=str(tmp_path/'matplotlib'))
    subprocess.run([sys.executable, '-m', 'benchmarks.case_study_2.parallel',
        'distribution', '--case', 'ieee8500', '--solver', 'sparsax_klu',
        '--batch-sizes', '1', '2', '--workers', '1', '2', '--repeats', '1',
        '--oracle-batch-size', '1', '--reference-start-method', 'prepared-fork',
        '--output', str(output)],
        cwd=Path(__file__).resolve().parents[2], env=environment, check=True)
    report = json.loads((output/'results.json').read_text())
    with np.load(output/'inputs.npz') as archive:
        checksum = hashlib.sha256(archive['multipliers'].tobytes()).hexdigest()
    assert report['protocol']['multipliers_sha256'] == checksum
    assert report['fork_coordinator']['parent_has_jax'] is False
    assert {(row['processes'], row['batch_size']) for row in report['cpu']} == {
        (1, 1), (1, 2), (2, 1), (2, 2)}
    assert all(row['matched'] for row in report['cpu'])
    assert all(row['speedup_cpu_over_jax'] is None for row in report['cpu'])
    assert all(row['median_seconds'] is None for row in report['sageflex'])
