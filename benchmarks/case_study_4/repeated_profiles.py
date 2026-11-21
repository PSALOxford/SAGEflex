"""Repeat one verified feeder's profile assignments without expanding episodes.

This benchmark provider owns the supplied single-feeder Grain provider. It
repeats household assignments and training statistics, while Grain continues
to read the same compact source bank and chronological episode schedule.
All configured agents still enter one environment and one network solve.
"""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path

import numpy as np

from sageflex.api import build_environment, build_episode_provider
from sageflex.algorithms.api import build_environment_metadata
from sageflex.data.assignments import build_profile_requirements
from sageflex.data.profile_schema import (
    ResolvedProfileGroup, ResolvedProfilePlan, profile_plan_manifest,
)
from sageflex.data.providers import BaseEpisodeProvider, GrainEpisodeProvider
from sageflex.networks.profiles import build_network_profile_requirements


def repeated_profile_plan(config, base_plan, feeders):
    """Use full target ownership with repeated base household source rows."""
    environment = config.environment
    requirements = (
        *build_profile_requirements(config.agent_configs, environment.device_specs,
                                    environment.agent_spec),
        *build_network_profile_requirements(config, environment),
    )
    groups = []
    for requirement in requirements:
        base = base_plan.group(requirement.schema.group)
        targets = requirement.targets
        # Only household demand has multiple source rows in this experiment.
        source_rows = (np.tile(base.source_rows, feeders)
                       if base.group == 'demand'
                       else np.zeros(len(targets), dtype=np.int32))
        groups.append(ResolvedProfileGroup(
            requirement=requirement,
            assignment_mode=('repeat_single_feeder' if base.group == 'demand'
                             else 'shared'),
            source_ids=base.source_ids,
            target_indices=np.asarray([target.target_index for target in targets]),
            owner_indices=np.asarray([target.owner_index for target in targets]),
            source_rows=source_rows,
            scales=np.asarray([target.scale for target in targets]),
        ))
    return ResolvedProfilePlan(tuple(groups))


class RepeatedFeederProfiles(BaseEpisodeProvider):
    """Compose a single-feeder reader with the full repeated target layout.

    ``config`` must describe identical copies of the base feeder fleet in
    feeder-major order. The base experiment uses shared tariff, temperature,
    solar, fixed-demand and clock sources, plus sampled household demand.
    This is an explicit repeated-sample scenario, rather than the public
    global ``sample_with_replacement`` assignment rule.
    """

    def __init__(self, config, base_provider: GrainEpisodeProvider):
        super().__init__(allowed_splits=tuple(base_provider.allowed_splits))
        self.base_provider = base_provider
        self.split = base_provider.split
        self.feeders = config.num_agents // base_provider.num_agents
        self.num_agents = config.num_agents
        self.num_devices = config.num_agents
        self.num_parallel_envs = base_provider.num_parallel_envs
        self.episode_length = base_provider.episode_length
        self.interval_seconds = base_provider.interval_seconds
        self.dataset_identity = base_provider.dataset_identity
        self.profile_plan = repeated_profile_plan(config, base_provider.profile_plan,
                                                 self.feeders)
        self.agent_signature = tuple(agent['agent_name'] for agent in config.agent_configs)
        profile_scales = np.ones(self.num_devices, dtype=np.float32)
        for group in self.profile_plan.groups:
            if group.requirement.target_kind == 'device':
                profile_scales[group.target_indices] = group.scales
        self.device_signature = tuple(
            (agent['agent_name'], agent['devices'][0]['device_name'],
             agent['devices'][0]['type'], float(profile_scales[index]))
            for index, agent in enumerate(config.agent_configs))
        self.passive_net_max_abs_by_agent = np.tile(
            np.asarray(base_provider.passive_net_max_abs_by_agent), self.feeders)
        self.tariff_max_abs_by_agent = np.tile(
            np.asarray(base_provider.tariff_max_abs_by_agent), self.feeders)
        # Agent statistics and heat-pump target statistics each retain their
        # own base ordering. Both repeat once per complete feeder fleet.
        self.training_statistics = {
            name: np.tile(np.asarray(values), self.feeders)
            for name, values in base_provider.get_normalization_stats('train').items()
        }
        base_manifest = profile_plan_manifest(base_provider.profile_plan)
        effective_manifest = profile_plan_manifest(self.profile_plan)
        self.profile_cache_hit = base_provider.profile_cache_hit
        self.dataset_root = base_provider.dataset_root
        self.data_storage = base_provider.data_storage
        self.compact_bytes = base_provider.compact_bytes
        self.episode_batch_bytes = base_provider.episode_batch_bytes
        self.assignment_summary = (
            f"Repeat {base_provider.num_agents} household assignments across "
            f"{self.feeders} feeders; source rows stay fixed across episodes.\n"
            + base_provider.assignment_summary
        )
        scenario = (base_provider.cache_key + ':' + effective_manifest['sha256']).encode()
        self.cache_key = 'repeated-' + hashlib.sha256(scenario).hexdigest()
        self.metadata = dict(
            format='cs4-repeated-single-feeder-profiles-v1',
            feeders=self.feeders, base_agents=base_provider.num_agents,
            agents=self.num_agents, physical_devices=self.num_devices,
            dataset=asdict(self.dataset_identity),
            source_cache_key=base_provider.cache_key,
            source_cache_hit=base_provider.profile_cache_hit,
            effective_cache_key=self.cache_key,
            base_profile_plan=base_manifest, effective_profile_plan=effective_manifest,
            training_statistics={name: dict(shape=list(values.shape), dtype=str(values.dtype),
                sha256=hashlib.sha256(values.tobytes()).hexdigest())
                for name, values in self.training_statistics.items()},
            scope='Same compact source bank and chronological schedule. Household '
                  'source rows and training-only statistics repeat per feeder. '
                  'Cache hit describes the base source cache; the effective '
                  'mapping is an explicit benchmark scenario, not a new disk cache. '
                  'Environment and learner execute all agents together.')
        # This is a compact mapping description, not a million-row CSV preview.
        self.data_assignments = self.metadata

    @property
    def dataset_splits(self):
        return self.base_provider.dataset_splits

    def get_split_episode_count(self, split='train'):
        return self.base_provider.get_split_episode_count(split)

    def get_split_episode_ids(self, split='train'):
        return self.base_provider.get_split_episode_ids(split)

    def get_normalization_stats(self, split=None):
        self.base_provider.get_normalization_stats(split)
        return self.training_statistics

    def contiguous(self, *, split, start, count):
        return self.base_provider.contiguous(split=split, start=start, count=count)

    def get_episode_profiles(self, split_index, split='test'):
        return self.base_provider.get_episode_profiles(split_index, split)

    def get_episode_metadata(self, split_index, split='test'):
        return self.base_provider.get_episode_metadata(split_index, split)

    def batches(self, *, split, batch_size, seed, shuffle, repeat):
        return self.base_provider.batches(split=split, batch_size=batch_size,
            seed=seed, shuffle=shuffle, repeat=repeat)

    def restore_batches(self, snapshot):
        return self.base_provider.restore_batches(snapshot)

    def set_split(self, split):
        self.base_provider.set_split(split)
        self.split = self.base_provider.split

    def begin_epoch(self):
        self.base_provider.begin_epoch()

    def __next__(self):
        return next(self.base_provider)

    @property
    def profile_shapes(self):
        return self.base_provider.profile_shapes

    def write_metadata(self, output):
        """Save both mappings so repeated source assignments can be reconstructed."""
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for prefix, plan in (('base', self.base_provider.profile_plan),
                             ('effective', self.profile_plan)):
            for index, group in enumerate(plan.groups):
                for name in ('target_indices', 'owner_indices', 'source_rows', 'scales'):
                    arrays[f'{prefix}_{index}_{name}'] = getattr(group, name)
        for name, values in self.training_statistics.items():
            arrays['training_' + name] = values
        arrays['passive_net_max_abs_by_agent'] = self.passive_net_max_abs_by_agent
        arrays['tariff_max_abs_by_agent'] = self.tariff_max_abs_by_agent
        mapping = output / 'repeated-profile-mapping.npz'
        np.savez_compressed(mapping, **arrays)
        document = dict(self.metadata, mapping_file=mapping.name,
                        mapping_sha256=hashlib.sha256(mapping.read_bytes()).hexdigest())
        (output / 'repeated-profiles.json').write_text(json.dumps(document, indent=2) + '\n')
        return document

    def close(self):
        self.base_provider.close()


def build_repeated_provider(config, **provider_options):
    """Build only the first feeder's source reader, then repeat its mapping.

    The full config retains every physical device. Only profile assignments
    and train-fitted statistics repeat; no environment or learner is built here.
    """
    count = config.agent_configs[0]['devices'][0]['agents_per_feeder']
    base_config = replace(
        config, agent_configs=config.agent_configs[:count],
        network_name='ieee8500',
        episode_provider_factory=None,
    )
    return RepeatedFeederProfiles(
        config, build_episode_provider(base_config, **provider_options),
    )


@dataclass
class RepeatedFeederRuntime:
    """Own one full environment and its composed profile reader."""

    environment: object
    episode_provider: RepeatedFeederProfiles
    environment_metadata: object

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.episode_provider.close()


def build_repeated_runtime(config, base_provider, *, data_split='test'):
    """Build the full environment through the public custom-provider entry."""
    provider = RepeatedFeederProfiles(config, base_provider)
    environment = build_environment(config, data_split=data_split,
                                    episode_provider=provider)
    return RepeatedFeederRuntime(environment, provider,
                                 build_environment_metadata(environment))
