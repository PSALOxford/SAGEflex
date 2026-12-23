"""Check physical normalization, conductor mapping and shared-source copies."""

import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from demonstration_projects.case_study_2.scripts.distribution_forward import (
    CompactOpenDSSReference, compact_distribution_case, compact_reference_setup,
)


def test_partial_replay_keeps_unmatched_timings_out_of_speedups(tmp_path):
    project = Path(__file__).resolve().parents[2] / "demonstration_projects/case_study_2"
    case = "ieee8500_multi_100"
    with gzip.open(project / "data/sparse-solver-timings.csv.gz", "rt") as stream:
        reference = next(
            row for row in csv.DictReader(stream)
            if row["network"] == case and row["B"] == "100" and row["method"] == "cudss"
            and row["phase"] == "forward" and row["gpu"] == "NVIDIA RTX A6000"
        )
    # PR 128 has a forward cuDSS measurement for this case but no joint one.
    trace = dict(network=case, kind="distribution", B=100, gpu=reference["gpu"],
                 gpu_uuid="test-device", power_sha256=reference["power_sha256"])
    for phase, offset in (("forward", 0), ("joint", 30)):
        intervals = [(i * 1000000, (i + 1) * 1000000) for i in range(offset, offset + 30)]
        report = dict(intervals_ns=intervals, ms_per_instance=0.01,
                      converged=100, finite=True, varied_instances=0)
        trace[phase] = dict(warmup=[["cudss_gpu"]] * 6, timed=[["cudss_gpu"]] * 30,
                            methods={"cudss_gpu": report})
    folder = tmp_path / "interleaved" / f"{case}-b100"
    folder.mkdir(parents=True)
    command = [sys.executable, "-m", "scripts.compare_pr", str(tmp_path)]
    for gpu, expected in ((reference["gpu"], 1), ("unlisted GPU", 0)):
        trace["gpu"] = gpu
        (folder / "trace.json").write_text(json.dumps(trace))
        subprocess.run(command, cwd=project, check=True)
        with (tmp_path / "pr-comparison.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert [row["phase"] for row in rows] == ["forward", "joint"]
        assert sum(bool(row["ratio"]) for row in rows) == expected
        assert rows[1]["differences"] == "no reference"
        assert rows[1]["pr_ms"] == rows[1]["ratio"] == ""
        with (tmp_path / "pr-summary.csv").open() as stream:
            summary = csv.DictReader(stream)
            assert "geomean" in summary.fieldnames
            assert len(list(summary)) == expected


def test_unequal_voltage_bases_match_analytic_constant_power_feeders():
    bases = np.asarray([11000., 6600., 3300., 120., 480.])
    source = np.exp(1j * np.deg2rad([7., -113., 127.]))
    impedances = np.asarray([.1+.03j, 1.+.1j])
    admittances = 1/impedances
    taps = bases[3:] / bases[:2]
    source_to_load = np.zeros((3, 2), dtype=complex)
    source_to_load[np.arange(2), np.arange(2)] = -admittances*taps
    source_admittance = np.diag(np.r_[admittances*taps**2, 0.]).astype(complex)
    load_admittance = sparse.diags(admittances)
    normalized = sparse.diags(bases[3:]) @ load_admittance @ sparse.diags(bases[3:])/1000
    normalized = normalized.tocsr()
    power_va = np.asarray([100.+20.j, 150.+40.j])
    model = SimpleNamespace(case=dict(voltage_bases=bases, source_voltage=source,
        no_load=source[:2], source_to_load_admittance=source_to_load,
        source_admittance=source_admittance),
        Y_sparse_jax=SimpleNamespace(data=normalized.data, indices=normalized.indices,
            indptr=normalized.indptr, shape=normalized.shape), N_iter=200)
    setup = compact_reference_setup(SimpleNamespace(
        feeder=SimpleNamespace(pf_model=model, base_sw=power_va)))
    expected = sparse.bmat([[sparse.csr_matrix(source_admittance),
        sparse.csr_matrix(source_to_load)],
        [sparse.csr_matrix(source_to_load.T), load_admittance]], format='csr')
    np.testing.assert_allclose(setup['admittance_S'].toarray(), expected.toarray(), atol=1e-14)
    reference = CompactOpenDSSReference(setup)
    assert reference.solve()
    loss = impedances*np.conj(power_va)
    imaginary = -loss.imag/bases[3:]
    real = (bases[3:] + np.sqrt(bases[3:]**2
        - 4*(imaginary**2+loss.real)))/2
    expected_voltage = np.abs(real+1j*imaginary)/bases[3:]
    np.testing.assert_allclose(reference.bus_voltage_pu(), expected_voltage, atol=2e-9, rtol=0.)
    physical_voltage = np.asarray(reference.engine.Circuit.YNodeVArray()).view(np.complex128)
    np.testing.assert_allclose(physical_voltage[reference.node_rows[3:]],
        (real+1j*imaginary)*source[:2], atol=2e-7, rtol=0.)


@pytest.mark.parametrize('case', ['ieee8500', 'ieee8500_multi_2'])
def test_compact_conductors_and_source_copies_match_public_solver(case):
    import jax

    jax.config.update('jax_enable_x64', True)
    network, solve, powers, multipliers, setup, contract = compact_distribution_case(
        SimpleNamespace(case=case, power_flow='implicit_zbus', solver='sparsax_klu',
                        batch_sizes=[1, 2]), np.random.default_rng(0))
    reference = CompactOpenDSSReference(setup)
    active = np.asarray(contract['voltage_rows'])
    for index in range(2):
        reference.set_load_powers_kVA(multipliers[index]*setup['nominal_load_kVA'])
        assert reference.solve()
        output = jax.block_until_ready(solve(powers[index], network.initial_solver_state()))
        assert bool(output.status.converged)
        assert len(reference.node_rows) == len(network.feeder.pf_model.case['node_names'])
        assert len(np.unique(reference.node_rows)) == len(reference.node_rows)
        expected = np.asarray(output.measurements.bus_voltage_pu)
        np.testing.assert_allclose(reference.bus_voltage_pu()[active], expected[active],
                                   atol=2e-5, rtol=0.)
