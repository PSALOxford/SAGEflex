"""Author and verify the single-device package, then reuse exact compact sources."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import sageflex

from sageflex.data.assignments import build_profile_requirements
from sageflex.data.profile_cache import (
    _profile_cache_key,
    _profile_cache_metadata,
    build_portable_dataset_identity,
    load_cached_profile_data,
    resolve_profile_cache_directory,
)
from sageflex.data.profile_manifest import load_profile_manifest, resolve_config_data_path
from sageflex.data.profile_schema import resolve_profile_plan
from sageflex.data.profile_source import (
    LoadedProfileData,
    build_data_assignments,
    resolve_profile_loading,
    validate_scaled_profile_maxima,
)
from sageflex.data.setup import initialise_data_package
from sageflex.data.verification import _build_profile_data_groups, verify_data_package
from sageflex.networks.profiles import build_network_profile_requirements


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--source-dataset', type=Path, required=True)
    parser.add_argument('--source-cache', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    config = sageflex.load_config(args.config)
    destination = resolve_config_data_path(config.data_path, config_path=args.config)
    source_manifest = json.loads((args.source_dataset/'manifest.json').read_text())
    source_certificate = json.loads((args.source_dataset/'verification.json').read_text())
    encoding = json.loads((args.source_dataset/'encoding.json').read_text())
    groups = _build_profile_data_groups(config)
    device_names = tuple(name for name, group in groups.items() if group.owner == 'device')
    network_names = tuple(name for name, group in groups.items() if group.owner == 'network')
    answers = ['24', '15', '396', 'yes', 'yes']
    answers += [','.join(str(index+1) for index, name in enumerate(device_names)
                         if name in source_manifest['groups'])]
    if device_names:
        answers += ['no']
    answers += [','.join(str(index+1) for index, name in enumerate(network_names)
                         if name in source_manifest['groups']), 'no', '1']
    responses = iter(answers)
    transcript = []

    def answer(prompt):
        response = next(responses)
        transcript.append(dict(prompt=prompt, answer=response))
        return response

    report = dict(phase='authoring', started_utc=datetime.now(timezone.utc).isoformat(),
        dataset=str(destination), config=str(args.config.resolve()),
        config_sha256=file_sha256(args.config),
        scope='Public init-data and verification, unchanged source CSVs and training-only scaling; no learner or physics run.')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    initialise_data_package(config=config, input_fn=answer)
    manifest = json.loads((destination/'manifest.json').read_text())
    assert set(manifest['groups']) == set(source_manifest['groups'])
    manifest['time_axis'] = source_manifest['time_axis']
    # Column names are declared by the author; ownership comes from requirements.
    for name, group in manifest['groups'].items():
        group['id_column'] = source_manifest['groups'][name]['id_column']
    (destination/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    instructions = destination/'README.md'
    description = instructions.read_text()
    for name in ('demand', 'solar'):
        description = description.replace(
            f'`{name}.csv` (network-owned): ID column `network_profile_id`',
            f'`{name}.csv` (network-owned): ID column `device_id`')
    instructions.write_text(description)
    source_hashes = {}
    for group in manifest['groups'].values():
        filename = group['file']
        source = args.source_dataset/filename
        target = destination/filename
        target.unlink()
        os.link(source, target)
        assert not target.is_symlink() and target.stat().st_ino == source.stat().st_ino
        source_hashes[filename] = file_sha256(target)
        assert source_hashes[filename] == source_certificate['files'][filename]
        assert source_hashes[filename] == encoding['files'][filename]
    shutil.copyfile(args.source_dataset/'encoding.json', destination/'encoding.json')
    report.update(phase='verification', source_csv_sha256=source_hashes,
        authoring_answers=transcript,
        authoring_scope='Public init-data writes the plan. The manifest preserves original ID column names and independent daily segments. CSVs are regular hardlinks; source bytes and normalization are unchanged.')
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    certificate = verify_data_package(destination, config=config)
    assert certificate['groups']['demand']['owner'] == 'network'
    assert certificate['groups']['solar']['owner'] == 'network'
    report.update(phase='cache_rekey', certificate_sha256=file_sha256(destination/'verification.json'),
        verified_owners={name: group['owner'] for name, group in certificate['groups'].items()})
    args.report.write_text(json.dumps(report, indent=2)+'\n')

    environment = config.environment
    requirements = (*build_profile_requirements(config.agent_configs,
        environment.device_specs, environment.agent_spec),
        *build_network_profile_requirements(config, environment))
    assignments = deepcopy(config.profile_assignments)
    assignments['path'] = str(destination)
    request = resolve_profile_loading(agent_configs=config.agent_configs,
        profile_assignments=assignments, profile_requirements=requirements)
    source_metadata = json.loads((args.source_cache/'cache.json').read_text())
    provenance = json.loads((args.source_cache/'provenance.json').read_text())
    for filename, expected in provenance['files'].items():
        assert file_sha256(args.source_cache/filename) == expected
    assert source_metadata['dataset_identity'] == provenance['dataset_identity']
    original_identity = build_portable_dataset_identity(dataset_root=args.source_dataset,
        manifest=load_profile_manifest(args.source_dataset), profile_requirements=requirements)
    assert asdict(original_identity) == provenance['dataset_identity']
    for requirement in requirements:
        name = requirement.schema.group
        assert certificate['groups'][name]['schema'] == source_certificate['groups'][name]['schema']
    source_ids = {name: tuple(group['source_ids'])
                  for name, group in source_metadata['groups'].items()}
    plan = resolve_profile_plan(requirements, source_ids_by_group=source_ids,
        assignment_by_group=request.assignment, assignment_seed=request.assignment_seed)
    maxima = {name: {signal: np.asarray(values, dtype=np.float32)
                    for signal, values in group['max_abs_by_source'].items()}
              for name, group in source_metadata['groups'].items()}
    validate_scaled_profile_maxima(maxima, plan)
    signals = {requirement.schema.group: {
        signal: np.load(args.source_cache/source_metadata['groups'][requirement.schema.group]['signals'][signal]['file'],
                        mmap_mode='r', allow_pickle=False)
        for signal in requirement.schema.signal_names}
        for requirement in requirements}
    timeline = np.load(args.source_cache/source_metadata['timeline']['file'], allow_pickle=False)
    profiles = LoadedProfileData(timeline=timeline, signals=signals, profile_plan=plan,
        assignments=build_data_assignments(profile_plan=plan, manifest=request.manifest),
        num_devices=len(request.flat_devices))
    identity = build_portable_dataset_identity(dataset_root=destination,
        manifest=request.manifest, profile_requirements=requirements)
    key = _profile_cache_key(dataset_root=destination, manifest=request.manifest,
        profile_requirements=requirements, assignment=request.assignment,
        assignment_seed=request.assignment_seed)
    metadata = _profile_cache_metadata(profiles, key, identity)
    cache = resolve_profile_cache_directory()/key
    cache.mkdir(parents=True)
    links = {metadata['timeline']['file']: source_metadata['timeline']['file']}
    for name, group in metadata['groups'].items():
        for signal, specification in group['signals'].items():
            links[specification['file']] = source_metadata['groups'][name]['signals'][signal]['file']
    for target, source in links.items():
        os.link(args.source_cache/source, cache/target)
        assert file_sha256(cache/target) == provenance['files'][source]
    (cache/'cache.json').write_text(json.dumps(metadata, indent=2)+'\n')
    loaded = load_cached_profile_data(agent_configs=config.agent_configs,
        profile_assignments=assignments, profile_requirements=requirements,
        episode_length=config.episode_length)
    assert loaded['cache_hit']
    assert len(loaded['passive_net_max_abs_by_agent']) == config.num_agents
    report.update(phase='complete', total_seconds=time.perf_counter()-started,
        cache_path=str(cache), cache_key=key, cache_hit=loaded['cache_hit'],
        dataset_identity=asdict(identity),
        cache_metadata_sha256=file_sha256(cache/'cache.json'),
        source_cache_metadata_sha256=provenance['files']['cache.json'],
        original_dataset_identity=asdict(original_identity),
        compact_array_links=links,
        cache_scope='Exact checksummed timeline and raw compact signals are hardlinked from the archived bundle. New target assignments, scales, dataset identity, key and per-agent passive bounds are recomputed using the current profile equations. No trained normalization or old per-agent bound is reused.',
        source_sha256=file_sha256(Path(__file__)))
    args.report.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(phase=report['phase'], dataset=str(destination),
        cache=str(cache), seconds=report['total_seconds'])))


if __name__ == '__main__':
    main()
