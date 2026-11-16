"""Package the checked experiment source, profile data and prepared CS4 cache."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    contents = parser.add_mutually_exclusive_group()
    contents.add_argument('--source-only', action='store_true',
                        help='Small source/lock/tool archive for overlapping setup with data transfer.')
    contents.add_argument('--data-only', action='store_true',
                         help='Separate data/cache archive that never overwrites installed source.')
    parser.add_argument('--uv-binary', type=Path, required=True)
    args = parser.parse_args()
    if not args.data_only:
        uv_sha = 'b65f23a420c4acc96427efb30e5ed9bc0f7e25d2d712000f6ede77c1a0de5f46'
        assert hashlib.sha256(args.uv_binary.read_bytes()).hexdigest() == uv_sha
    paths = [(ROOT/name, name) for name in ('pyproject.toml', 'uv.lock', 'README.md', 'LICENSE')]
    for path in sorted((ROOT/'src').rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
            paths.append((path, str(path.relative_to(ROOT))))
    for path in sorted((ROOT/'benchmarks').rglob('*')):
        relative = path.relative_to(ROOT)
        if path.is_file() and path.suffix in ('.py', '.sh', '.md') and not any(
                part in ('results', 'artifacts', 'records', '__pycache__') for part in relative.parts):
            paths.append((path, str(relative)))
    profile_root = ROOT/'data/cs4_ieee8500_100k_trainonly_20261115'
    for path in sorted(profile_root.iterdir()):
        if path.is_file():
            paths.append((path, str(path.relative_to(ROOT))))
    cache_root = ROOT/'benchmarks/case_study_4/artifacts/mixed-million-profile-cache'
    for path in sorted(cache_root.iterdir()):
        if path.is_file():
            paths.append((path, 'profile-cache/'+path.name))
    producer = ROOT/'benchmarks/case_study_4/results/mixed-cache-preparation'
    paths.extend((producer/name, 'cache-production/'+name)
                 for name in ('producer.json', 'config.py', 'result.json', 'export.json'))
    paths.append((producer/'source/src/sageflex/data/profile_cache.py',
                  'cache-production/profile_cache.py'))
    if args.source_only:
        paths = [(source, relative) for source, relative in paths
                 if not relative.startswith(('data/', 'profile-cache/', 'cache-production/'))]
    if args.data_only:
        paths = [(source, relative) for source, relative in paths
                 if relative.startswith(('data/', 'profile-cache/', 'cache-production/'))]
    else:
        paths.append((args.uv_binary, '.tools/uv-0.12.5'))
    manifest = dict(scope='Private compute payload; source/data/cache only, no credentials or repository history.',
        source_only=args.source_only, data_only=args.data_only, files={})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for source, relative in paths:
            digest = hashlib.sha256()
            size = 0
            with source.open('rb') as stream, archive.open(relative, 'w', force_zip64=True) as destination:
                while block := stream.read(1024*1024):
                    destination.write(block)
                    digest.update(block)
                    size += len(block)
            manifest['files'][relative] = dict(bytes=size, sha256=digest.hexdigest())
        manifest_name = ('SOURCE-MANIFEST.json' if args.source_only else
                         'DATA-MANIFEST.json' if args.data_only else 'PAYLOAD-MANIFEST.json')
        archive.writestr(manifest_name, json.dumps(manifest, indent=2)+'\n')
    # Verify every archived payload byte before renting a machine.
    with zipfile.ZipFile(args.output) as archive:
        for relative, record in manifest['files'].items():
            with archive.open(relative) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert digest == record['sha256']
            assert archive.getinfo(relative).file_size == record['bytes']
    with args.output.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    args.output.with_suffix(args.output.suffix+'.sha256').write_text(sha+'  '+args.output.name+'\n')
    print(json.dumps(dict(path=str(args.output.absolute()), bytes=args.output.stat().st_size,
        files=len(manifest['files']), sha256=sha)))


if __name__ == '__main__':
    main()
