"""Publish immutable local snapshots from the explicit CS4 workflow layout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time


ROOT_NAMES = ('workflow.json', 'setup-and-hardware.log', 'training.log', 'gpu-memory.csv',
              'nvidia-smi-full.txt', 'dependency-input.sha256', 'jax-hardware.json',
              'cudss-ieee13.json', 'same-input-gate.json', 'cache-install.json',
              'small-gate-config.py', 'cache-config.py', 'same-input-gate/result.json')


def signature(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def contained_file(output, relative):
    path = output / relative
    if not path.resolve().is_relative_to(output):
        raise ValueError(f'Artifact leaves the workflow directory: {relative}')
    return path


def read_json(path):
    if not path.exists():
        return None
    before = signature(path)
    try:
        document = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None  # workflow.json itself is currently written non-atomically.
    if signature(path) != before:
        return None
    return document, before


def publish_once(output, instance_id, entries, seen):
    snapshots = output / 'backup-snapshots'
    if not snapshots.resolve().is_relative_to(output):
        raise ValueError('Snapshot directory leaves the registered output.')
    snapshots.mkdir(parents=True, exist_ok=True)

    def publish(relative, *, marker=None, expected_sha=None):
        source = contained_file(output, relative)
        if not source.is_file():
            return
        before = signature(source)
        # A stale completed phase cannot authorize a newly overwritten file.
        if marker is not None and before[2] > marker[1][2]:
            return
        if seen.get(relative) == before:
            return
        target = snapshots / f'{time.time_ns()}-{relative.replace("/", "--")}'
        temporary = target.with_suffix(target.suffix + '.tmp')
        if source.suffix in ('.json', '.jsonl', '.log', '.csv'):
            payload = source.read_bytes()
            if source.suffix == '.json':
                try:
                    json.loads(payload)
                except json.JSONDecodeError:
                    return
            else:
                payload = payload[:payload.rfind(b'\n') + 1]
            temporary.write_bytes(payload)
        else:
            # Snapshot completed binaries too: a later overwrite must never
            # mutate a path already advertised as an immutable artifact.
            shutil.copyfile(source, temporary)
        checksum = hashlib.sha256()
        with temporary.open('rb') as stream:
            while block := stream.read(1024*1024):
                checksum.update(block)
        digest = checksum.hexdigest()
        stable = signature(source) == before
        if marker is not None:
            stable = stable and signature(marker[0]) == marker[1]
        if not stable or (expected_sha is not None and digest != expected_sha):
            temporary.unlink()
            return
        temporary.replace(target)
        published = target.relative_to(output).as_posix()
        # Old immutable snapshots stay on disk; the pull index points to the
        # latest complete version of each source instead of a growing backlog.
        entries[relative] = dict(path=published, source_path=relative,
            size=target.stat().st_size, sha256=digest)
        seen[relative] = before

    workflow_path = contained_file(output, 'workflow.json')
    workflow = read_json(workflow_path)
    for name in ROOT_NAMES:
        publish(name)
    if workflow is None:
        return False
    complete = []
    for method in workflow[0]["methods"]:
        method_root = output / method
        if method == "fixed":
            report = read_json(method_root / "result.json")
            for name in ("config.py", "controls.json", "result.json", "final-test.json"):
                publish(f"{method}/{name}")
            complete.append(report is not None and report[0]["phase"] == "complete")
            continue
        bundles = sorted((method_root / "runs").glob("*"))
        complete.append(bool(bundles))
        for bundle in bundles:
            # Keep the whole native bundle, including sidecar arrays and copied
            # project source. A list of selected legacy filenames is insufficient.
            for path in sorted(bundle.rglob("*")):
                if path.is_file() and not path.name.endswith(".tmp"):
                    publish(path.relative_to(output).as_posix())
            metadata = read_json(bundle / "metadata.json")
            complete.append(metadata is not None
                            and metadata[0]["details"]["status"] == "completed"
                            and (bundle / "evaluation.json").is_file())
    temporary_index = output / 'artifact-index.tmp'
    temporary_index.write_text(json.dumps(dict(instance_id=instance_id, files=list(entries.values()))) + '\n')
    temporary_index.replace(output / 'artifact-index.json')
    return bool(complete) and all(complete) and workflow[0].get('phase') == 'complete'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--instance-id', required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    entries, seen = {}, {}
    while not publish_once(output, args.instance_id, entries, seen):
        time.sleep(15)


if __name__ == '__main__':
    main()
