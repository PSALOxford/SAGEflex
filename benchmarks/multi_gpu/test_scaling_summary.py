"""Do not report hardware speedup across different physical workloads."""

from copy import deepcopy

import pytest

from benchmarks.multi_gpu.scaling_summary import assert_same_work


def test_scaling_pairs_require_matching_physics_and_shared_sources():
    report = dict.fromkeys((
        'feeders', 'agents', 'nodes', 'parameter_count', 'script_sha256',
        'global_parallel_envs', 'global_episode_batch', 'dataset',
        'steps_per_environment_per_update', 'proximal_updates',
        'policy_updates_per_dual_update', 'profile_mapping_sha256',
        'allocation_environment', 'runtime'), 1)
    report.update(
        updates=[dict(source_block_ids=[day]) for day in range(11)],
        physical_variant=dict(controllable_capacity_multiplier=1.8),
        support_source_sha256={'probe.py': 'original'},
        dual_learning_rates={'voltage': 600.},
    )
    assert_same_work(report, deepcopy(report))
    for field, changed in (
        ('physical_variant', dict(controllable_capacity_multiplier=2.2)),
        ('support_source_sha256', {'probe.py': 'changed'}),
        ('dual_learning_rates', {'voltage': 150.}),
    ):
        with pytest.raises(AssertionError, match=field):
            assert_same_work(report, report | {field: changed})
