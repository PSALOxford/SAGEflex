"""Export or install a profile cache through the core data tools."""

import argparse
import json
from pathlib import Path

import sageflex
from sageflex.data.profile_cache import export_profile_cache, install_profile_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('export', 'install'))
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    config = sageflex.load_config(args.config)
    if args.action == 'export':
        path = export_profile_cache(config, args.bundle)
    else:
        path = install_profile_cache(config, args.bundle)
    report = dict(action=args.action, cache=str(path), bundle=str(args.bundle))
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
