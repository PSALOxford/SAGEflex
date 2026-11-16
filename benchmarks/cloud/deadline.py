"""Proposal: two independent local processes; no instance creation or science fallback.

No Brev command runs unless --arm is supplied and the operator has supplied
approval for this exact name/ID. Merely editing JSON is not user permission.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request


def run_cli(config, arguments, timeout=25):
    environment = os.environ | {'DO_NOT_TRACK': '1', 'BREV_NO_ANALYTICS': '1'}
    command = [config['brev_binary'], '--no-check-latest', '--org', config['organization_name'], *arguments]
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True, start_new_session=True, env=environment)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
        raise TimeoutError(f'Local Brev command exceeded {timeout}s: {arguments[0]}')
    if process.returncode:
        raise RuntimeError(f'{arguments[0]} failed ({process.returncode}): {stderr[-2000:]}')
    return stdout


def verify_organization(config):
    rows = json.loads(run_cli(config, ['ls', 'orgs', '--json']))
    matches = [row for row in rows
               if row['name'].casefold() == config['organization_name'].casefold()]
    if len(matches) != 1 or matches[0]['id'] != config['organization_id']:
        raise ValueError('Registered organization name/ID does not match organization inventory.')


def instance(config):
    rows = json.loads(run_cli(config, ['ls', '--json']))['workspaces'] or []
    matches = [row for row in rows if row['id'] == config['instance_id']]
    if not matches:
        return None
    if len(matches) != 1 or matches[0]['name'] != config['instance_name']:
        raise ValueError('Registered instance ID/name does not match inventory.')
    # Copy addresses the verified name; deletion always addresses the immutable ID.
    if sum(row['name'] == config['instance_name'] for row in rows) != 1:
        raise ValueError('Registered instance name is not unique.')
    return matches[0]


def emit(config, event, **fields):
    record = dict(utc=datetime.now(timezone.utc).isoformat(), event=event,
                  instance_id=config['instance_id'], **fields)
    with (Path(config['local_directory']) / 'controller.jsonl').open('a') as stream:
        stream.write(json.dumps(record) + '\n')
    print(json.dumps(record), flush=True)


def best_effort_emit(config, event, **fields):
    # Cleanup must survive full backup disks, closed stdout and log failures.
    try:
        emit(config, event, **fields)
    except Exception:
        pass


def copy_file(config, relative, destination, timeout):
    path = PurePosixPath(relative)
    if path.is_absolute() or '..' in path.parts or not re.fullmatch(r'[A-Za-z0-9_./-]+', relative):
        raise ValueError('Artifact path escapes the registered directory.')
    remote = f"{config['instance_name']}:{config['remote_directory']}/{relative}"
    run_cli(config, ['copy', remote, str(destination)], timeout=timeout)


class RejectRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        return None


def delete_registered_instance(config):
    # This official ID-only endpoint bypasses CLI name-or-ID resolution.
    workspace_id = config['instance_id']
    if not re.fullmatch(r'[A-Za-z0-9_-]+', workspace_id):
        raise ValueError('Invalid registered immutable instance ID.')
    credentials = json.loads(Path('~/.brev/credentials.json').read_text())
    request = urllib.request.Request(
        'https://brevapi.us-west-2-prod.control-plane.brev.dev/api/workspaces/' + workspace_id,
        headers={'Authorization': 'Bearer ' + credentials['access_token'],
                 'Content-Type': 'application/json'}, method='DELETE')
    opener = urllib.request.build_opener(RejectRedirect)
    try:
        with opener.open(request, timeout=25) as response:
            status = response.status
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return 404
        raise RuntimeError(f'ID-only DELETE failed with HTTP {error.code}.') from None
    except Exception as error:
        raise RuntimeError('ID-only DELETE transport failed: ' + type(error).__name__) from None
    if not 200 <= status < 300:
        raise RuntimeError(f'ID-only DELETE failed with HTTP {status}.')
    return status


def deadline_watch(config, deadline):
    row = instance(config)
    if row is None:
        raise ValueError('Registered instance was not found; controller was not armed.')
    best_effort_emit(config, 'deadline_armed', deadline_epoch=config['deadline_epoch'])
    # Start deletion two minutes before the outer budget limit; do not wait
    # for artifact transfers or a training job to return.
    deletion_time = deadline - 120
    while time.monotonic() < deletion_time:
        remaining = deadline - time.monotonic()
        best_effort_emit(config, 'heartbeat', seconds_to_budget_deadline=remaining)
        time.sleep(min(30, max(0, deletion_time-time.monotonic())))
    deletion_accepted = False
    deletion_attempted = False
    while not deletion_attempted or time.monotonic() < deadline + 180:
        try:
            # The CLI refreshes its managed credentials through these reads.
            # Deletion itself uses only the registered ID at the fixed endpoint.
            if not deletion_accepted:
                deletion_attempted = True
                verify_organization(config)
                if instance(config) is None:
                    best_effort_emit(config, 'instance_absent', deletion_request_accepted=False)
                    return
                status = delete_registered_instance(config)
                deletion_accepted = True
                best_effort_emit(config, 'delete_response_absent' if status == 404
                                 else 'delete_request_accepted', http_status=status)
            verify_organization(config)
            row = instance(config)
            if row is None:
                best_effort_emit(config, 'instance_absent', deletion_request_accepted=deletion_accepted)
                return
        except Exception as exc:
            best_effort_emit(config, 'cleanup_error', error=str(exc),
                 seconds_past_budget_deadline=max(0, time.monotonic()-deadline))
        if time.monotonic() >= deadline:
            best_effort_emit(config, 'budget_deadline_exceeded',
                 action='Operator must confirm termination in console; charges may continue.')
        time.sleep(15)
    best_effort_emit(config, 'manual_cleanup_required',
         action='Instance disappearance unconfirmed; do not launch a second instance.')
    raise SystemExit(2)


def pull_artifacts(config, deadline):
    directory = Path(config['local_directory'])
    while time.monotonic() < deadline:
        try:
            if instance(config) is None:
                best_effort_emit(config, 'artifact_pull_finished_instance_absent')
                return
            temporary_index = directory / 'artifact-index.download.json'
            copy_file(config, 'artifact-index.json', temporary_index, 20)
            manifest = json.loads(temporary_index.read_text())
            if manifest['instance_id'] != config['instance_id']:
                raise ValueError('Artifact manifest belongs to another instance.')
            # Producer publishes only complete immutable files and atomically
            # replaces this small index. Entries contain path/size/sha256.
            for entry in sorted(manifest['files'], key=lambda entry: entry['size']):
                relative = entry['path']
                if PurePosixPath(relative).is_absolute() or '..' in PurePosixPath(relative).parts or not re.fullmatch(r'[A-Za-z0-9_./-]+', relative):
                    raise ValueError('Artifact path escapes the registered directory.')
                target = directory / 'artifacts' / relative
                if target.exists():
                    with target.open('rb') as stream:
                        already_verified = hashlib.file_digest(stream, 'sha256').hexdigest() == entry['sha256']
                    if already_verified:
                        continue
                remaining = deadline-time.monotonic()
                if remaining < 5:
                    return
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name(target.name + '.download')
                copy_file(config, relative, temporary, min(120, remaining))
                if temporary.stat().st_size != entry['size']:
                    raise ValueError('Artifact size mismatch.')
                with temporary.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != entry['sha256']:
                        raise ValueError('Artifact SHA256 mismatch.')
                temporary.replace(target)
                best_effort_emit(config, 'artifact_verified', path=relative, sha256=entry['sha256'])
            temporary_index.replace(directory / 'artifact-index.json')
        except Exception as exc:
            best_effort_emit(config, 'artifact_pull_error', error=str(exc))
        time.sleep(min(20, max(0, deadline-time.monotonic())))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('--role', choices=('deadline','pull'), required=True)
    parser.add_argument('--arm', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config['plan'] == 'h100x2-pilot':
        minutes, rate, reserved_compute_cost = 40, 5.688, 5.688
    elif config['plan'] == 'h100x8-formal':
        minutes, rate, reserved_compute_cost = 90, 24.99, 37.485
    elif config['plan'] == 'h100x8-user-deadline':
        minutes = (config['delete_requested_epoch'] + 120 - config['create_requested_epoch']) / 60
        rate = 24.99
        reserved_compute_cost = minutes * rate / 60
    else:
        raise ValueError('Unapproved machine plan.')
    # Reserve a whole hour; sub-hour proration has not been verified.
    # This is a planning allowance, not a provider billing guarantee.
    budget_limit = (config.get('authorized_task_budget_usd', 47.0)
                    if config['plan'] == 'h100x8-user-deadline' else 42.0)
    if not 0 <= config['previous_task_spend_usd'] <= budget_limit - reserved_compute_cost:
        raise ValueError('Plan exceeds the reserved task budget.')
    config['deadline_epoch'] = config['create_requested_epoch'] + minutes*60
    if not args.arm:
        print(json.dumps(dict(plan=config['plan'], role=args.role, maximum_minutes=minutes,
            estimated_prorated_compute_cost=minutes*rate/60,
            reserved_compute_cost=reserved_compute_cost, billing_granularity='unverified',
            organization_name=config['organization_name'], organization_id=config['organization_id'],
            instance_name=config['instance_name'],
            instance_id=config['instance_id'], armed=False), indent=2))
        return
    if not config['authorization_reference'] or config['authorized_exact_id_delete'] is not True:
        raise PermissionError('Explicit authorization for this exact instance is required.')
    if config['authorized_deadline_delete_even_if_artifacts_incomplete'] is not True:
        raise PermissionError('Deadline deletion with possibly incomplete artifacts is not authorized.')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', config['instance_id']) or 'REPLACE' in config['instance_id']:
        raise ValueError('Actual immutable instance ID is required.')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', config['instance_name']):
        raise ValueError('Invalid instance name.')
    if not re.fullmatch(r'/[A-Za-z0-9_./-]+', config['remote_directory']) or '..' in PurePosixPath(config['remote_directory']).parts:
        raise ValueError('Invalid registered remote directory.')
    if not config['organization_name'] or not config['organization_id'] or 'REPLACE' in config['organization_id']:
        raise ValueError('Actual organization name and ID are required.')
    verify_organization(config)
    try:
        Path(config['local_directory']).mkdir(parents=True, exist_ok=True)
    except OSError:
        if args.role != 'deadline':
            raise
    deadline = time.monotonic() + (config['deadline_epoch']-time.time())
    if args.role == 'deadline':
        deadline_watch(config, deadline)
    else:
        pull_artifacts(config, deadline)


if __name__ == '__main__':
    main()
