"""Restore already fitted training statistics for this explicitly saved experiment."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from sageflex.data.providers import BaseEpisodeProvider
from benchmarks.case_study_4.independent_feeders import IndependentFeederProfiles
from benchmarks.case_study_4.repeated_profiles import repeated_profile_plan,profile_plan_manifest

class SavedTrainingProfiles(IndependentFeederProfiles):
    """Use the saved full-fleet normalization and numeric bounds without refitting."""
    def __init__(self,config,base_provider,source):
        BaseEpisodeProvider.__init__(self,allowed_splits=tuple(base_provider.allowed_splits))
        self.base_provider=base_provider
        self.split=base_provider.split
        self.feeders=config.num_agents//base_provider.num_agents
        self.num_agents=self.num_devices=config.num_agents
        self.num_parallel_envs=base_provider.num_parallel_envs
        self.episode_length=base_provider.episode_length
        self.interval_seconds=base_provider.interval_seconds
        self.dataset_identity=base_provider.dataset_identity
        self.profile_plan=repeated_profile_plan(config,base_provider.profile_plan,self.feeders)
        self.agent_signature=tuple(agent['agent_name'] for agent in config.agent_configs)
        scales=np.ones(self.num_devices,dtype=np.float32)
        for group in self.profile_plan.groups:
            if group.requirement.target_kind=='device':scales[group.target_indices]=group.scales
        self.device_signature=tuple((agent['agent_name'],agent['devices'][0]['device_name'],
            agent['devices'][0]['type'],float(scales[index])) for index,agent in enumerate(config.agent_configs))
        self.tariff_max_abs_by_agent=np.tile(np.asarray(base_provider.tariff_max_abs_by_agent),self.feeders)
        source=Path(source)
        recorded=json.loads((source/'million.json').read_text())
        assert self.dataset_identity.content_sha256 == recorded['dataset']['content_sha256']
        saved_metadata=json.loads((source/'independent-profiles.json').read_text())
        mapping=source/'independent-profile-mapping.npz'
        assert hashlib.sha256(mapping.read_bytes()).hexdigest() == saved_metadata['mapping_sha256']
        with np.load(mapping,allow_pickle=False) as saved:
            for index,group in enumerate(self.profile_plan.groups):
                for name in ('target_indices','owner_indices','source_rows','scales'):
                    np.testing.assert_array_equal(getattr(group,name),saved[f'group_{index}_{name}'])
            self.passive_net_max_abs_by_agent=saved['passive_net_max_abs_by_agent'].copy()
        with np.load(source/'normalization.npz',allow_pickle=False) as saved:
            self.training_statistics={name:saved[name].copy() for name in saved.files}
        effective=profile_plan_manifest(self.profile_plan)
        self.cache_key='independent-fleet-'+hashlib.sha256(
            (base_provider.cache_key+':'+effective['sha256']).encode()).hexdigest()
        self.profile_cache_hit=base_provider.profile_cache_hit
        self.metadata=dict(format='cs4-independent-device-fleets-v1',feeders=self.feeders,
            base_agents=base_provider.num_agents,agents=self.num_agents,physical_devices=self.num_devices,
            dataset=asdict(self.dataset_identity),source_cache_key=base_provider.cache_key,
            source_cache_hit=self.profile_cache_hit,effective_cache_key=self.cache_key,
            base_profile_plan=profile_plan_manifest(base_provider.profile_plan),effective_profile_plan=effective,
            training_statistics={name:dict(shape=list(entries.shape),dtype=str(entries.dtype),
                sha256=hashlib.sha256(entries.tobytes()).hexdigest()) for name,entries in self.training_statistics.items()},
            scope='Saved training preprocessing and bounds, exact source/mapping verified; no refitting during evaluation. '
                  'Observation extrema are restored from the saved365day training fit. '
                  'Numeric passive bounds cover accessible episodes; solar-noise envelope stays in build_network.')

