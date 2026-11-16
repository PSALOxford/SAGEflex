"""Publish immutable local snapshots from the explicit CS4 workflow layout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time


METHODS = ('gradmap', 'ippo', 'fixed')
LIVE_NAMES = ('result.json', 'metrics.jsonl', 'training.log', 'gpu-memory.csv')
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
    if workflow_path.exists():
        if workflow is None:
            return False
        methods = workflow[0]['methods']
        if not isinstance(methods, list) or any(method not in METHODS for method in methods):
            raise ValueError('Unknown workflow method directory.')
        layouts = [(method, method + '/') for method in methods]
    else:
        layouts = [('gradmap', '')]  # Explicit legacy single-method root layout.

    complete = []
    for method, prefix in layouts:
        for name in ('config.py', 'protocol.json', *LIVE_NAMES):
            publish(prefix + name)
        if method == 'fixed':
            publish(prefix + 'controls.json')
        marker_path = contained_file(output, prefix + 'result.json')
        report = read_json(marker_path)
        if report is None:
            complete.append(False)
            continue
        phase = report[0].get('phase')
        marker = (marker_path, report[1])
        method_complete = phase == 'complete'
        if method != 'fixed' and phase in ('evaluation', 'complete'):
            sidecar = read_json(contained_file(output, prefix + 'learner-final.json'))
            checkpoint_sha = None if sidecar is None else sidecar[0].get('checkpoint_sha256')
            policy_sha = report[0].get('final_policy_sha256')
            if checkpoint_sha and sidecar[1][2] <= marker[1][2]:
                publish(prefix + 'learner-final.json', marker=marker)
                publish(prefix + 'learner-final.msgpack', marker=marker, expected_sha=checkpoint_sha)
            if policy_sha:
                publish(prefix + 'final-policy.msgpack', marker=marker, expected_sha=policy_sha)
            publish(prefix + 'normalization.npz', marker=marker)
        if phase == 'complete':
            publish(prefix + 'final-test.json', marker=marker)
            required = ['config.py', 'result.json', 'final-test.json']
            required += (['controls.json'] if method == 'fixed' else
                ['protocol.json', 'learner-final.json', 'learner-final.msgpack',
                 'normalization.npz', 'final-policy.msgpack'])
            method_complete = all(
                contained_file(output, prefix + name).is_file()
                and seen.get(prefix + name) == signature(contained_file(output, prefix + name))
                for name in required)
        complete.append(method_complete)
    temporary_index = output / 'artifact-index.tmp'
    temporary_index.write_text(json.dumps(dict(instance_id=instance_id, files=list(entries.values()))) + '\n')
    temporary_index.replace(output / 'artifact-index.json')
    return bool(complete) and all(complete) and (workflow is None or workflow[0].get('phase') == 'complete')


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
