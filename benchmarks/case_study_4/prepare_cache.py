"""Prepare the exact static profile cache without constructing a learner."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import time

import sageflex
import sageflex.data.profile_cache as cache_module
import sageflex.data.profile_source as source_module
from sageflex.data.profile_cache import prepare_profile_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    report = dict(phase='configuration', started_utc=datetime.now(timezone.utc).isoformat(),
        scope='Offline profile cache only; no learner, training normalization or GPU capacity evidence.',
        modules={name: dict(path=str(Path(module.__file__).absolute()),
            sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest())
            for name, module in (('profile_cache', cache_module), ('profile_source', source_module))})
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    config = sageflex.load_config(args.config)
    report.update(phase='cache_preparation', agents=config.num_agents,
        configuration_seconds=time.perf_counter()-start)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    profiles = prepare_profile_cache(config)
    report.update(phase='complete', cache_path=str(profiles['path']),
        cache_key=profiles['cache_key'], cache_hit=profiles['cache_hit'],
        dataset_identity=asdict(profiles['dataset_identity']),
        passive_bound_count=len(profiles['passive_net_max_abs_by_agent']),
        total_seconds=time.perf_counter()-start,
        host_lifetime_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
