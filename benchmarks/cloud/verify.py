"""Check every extracted compute payload file against its saved manifest."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    for relative, expected in manifest['files'].items():
        path = args.root/relative
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while block := stream.read(1024*1024):
                digest.update(block)
        observed = digest.hexdigest()
        if observed != expected['sha256'] or path.stat().st_size != expected['bytes']:
            raise ValueError(f'Payload bytes differ: {relative}')
    print(json.dumps(dict(status='passed', files=len(manifest['files']),
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())))


if __name__ == '__main__':
    main()
