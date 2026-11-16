"""Protect the full-population meaning of compact dispatch heatmaps."""

import json

import numpy as np

from sageflex.viz_tools.dispatch import block_mean_heatmap
from benchmarks.case_study_4.dispatch_plots import dispatch_records
from sageflex.algorithm_tools.provenance import to_json_value


def test_display_bins_represent_every_agent_in_uneven_device_groups():
    powers = np.asarray([[.2, .4, .6, .8, .1, .3, .5, -.2, -.8],
                         [.1, .3, .5, .7, .2, .4, .6, -.4, -.6]], dtype=np.float32)
    heatmap, counts = block_mean_heatmap(powers, [4, 3, 2], bins_per_type=2)
    assert counts.tolist() == [2, 2, 1, 2, 1, 1]
    assert counts.sum() == powers.shape[1]
    np.testing.assert_allclose((heatmap*counts[:, None]).sum(axis=0), powers.sum(axis=1), atol=2e-7)
    assert (heatmap[-2:] < 0).all()


def test_dispatch_reader_decodes_actual_saved_provenance_arrays(tmp_path):
    report = dict(phase='complete', agents=3,
                  methods={name: {'steps': 96} for name in ('Naive', 'GradMAP')})
    (tmp_path/'result.json').write_text(json.dumps(report))
    values = np.arange(288, dtype=np.float32).reshape(96, 3)
    for name in ('naive', 'gradmap'):
        directory = tmp_path/name
        directory.mkdir()
        traces = {'phase_voltage_min': values,
                  'network_raw_violation': {'voltage': np.zeros(96, dtype=np.float32)}}
        (directory/'timeseries.json').write_text(json.dumps(to_json_value(traces)))
        np.savez(directory/'heatmap.npz', power_fraction=np.zeros((3, 96), dtype=np.float32),
                 bin_counts=np.ones(3, dtype=np.int64))
    _, methods = dispatch_records(tmp_path)
    restored = methods['GradMAP']['traces']['phase_voltage_min']
    assert restored.dtype == np.float32
    np.testing.assert_array_equal(restored, values)
    np.testing.assert_array_equal(methods['Naive']['traces']['network_raw_violation']['voltage'], 0.)
