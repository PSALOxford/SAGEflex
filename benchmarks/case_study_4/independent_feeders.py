"""Independent device fleets with the existing compact chronological source bank."""

from dataclasses import asdict, dataclass
from importlib.resources import files
import hashlib
import json
from pathlib import Path

import numpy as np

from sageflex.api import build_environment
from sageflex.algorithms.api import build_environment_metadata
from sageflex.data.providers import BaseEpisodeProvider
from sageflex.networks.ieee8500 import feeder_node_maps
from benchmarks.case_study_4.repeated_profiles import repeated_profile_plan, profile_plan_manifest
from benchmarks.case_study_4.single_device import single_device_config


CURVE_GRIDS = {
    'eta_1_chg': np.linspace(88,92,10), 'eta_0_chg': np.linspace(0,60,10),
    'k_chg': np.linspace(3,10,10), 'eta_1_dis': np.linspace(88,92,10),
    'eta_0_dis': np.linspace(20,60,10), 'k_dis': np.linspace(2.5,10,10),
}


def sample_feeder_devices(agents, base_scale, ratings, curves):
    """Use the archived marginal distributions with caller-owned random streams."""
    counts = [agents//3+(index<agents%3) for index in range(3)]
    devices = []
    for kind,count in zip(('battery','heat_pump','gen'),counts,strict=True):
        for within_type in range(count):
            if kind == 'battery':
                capacity = 10.*ratings.uniform(.7,1.3)
                power = .5*capacity
                control = dict(type=kind,device_name=kind,capacity=capacity,max_power=power,
                    end_soc_target=.5*capacity,use_nonlinear_efficiency=True,
                    device_safe_clipping=True,deg_cost_coeff=.005,
                    **{name:float(curves.choice(grid)) for name,grid in CURVE_GRIDS.items()})
            elif kind == 'heat_pump':
                power = 5.6*ratings.uniform(.7,1.3)
                control = dict(type=kind,device_name=kind,p_rated=power,p_rated_ref=5.6,
                    c_th=2.,r_th=5.,cop=2.25,theta_r=20.,end_temp_target=20.,deadband=1.,
                    deg_cost_coeff=.005,device_safe_clipping=True)
            else:
                power = 5.*ratings.uniform(.7,1.3)
                control = dict(type=kind,device_name=kind,p_max=power,p_min=.2*power,
                    ramp_up=.5,ramp_down=.5,cost_coeff_linear=.0916,cost_coeff_quad=.01,
                    device_safe_clipping=True)
            # The additional control-capacity multiplier does not scale passives.
            scaled = float(np.float32(np.float32(power)*np.float32(base_scale)))
            solar_ratio = .5 if within_type%2 == 0 else 1.5
            devices.append(dict(control,passive_demand_peak_kW=32.*scaled,
                passive_solar_peak_kW=2.*scaled*solar_ratio,agents_per_feeder=agents))
    return devices


def independent_device_config(*,feeders=120,agents_per_feeder=8500,fleet_seed=42,**settings):
    """Draw ratings, six battery coefficients and positions separately per feeder."""
    config = single_device_config(feeders=1,agents_per_feeder=agents_per_feeder,**settings)
    base_scale = .012*100000/agents_per_feeder
    with np.load(str(files('sageflex.data').joinpath('networks/ieee8500/network.npz'))) as archive:
        placement = archive['placement'].copy(); names = archive['node_names']
        node_maps = feeder_node_maps(names, feeders)
    fleet = []
    for feeder,seed in enumerate(np.random.SeedSequence(fleet_seed).spawn(feeders)):
        rating_seed,curve_seed,position_seed = seed.spawn(3)
        devices = sample_feeder_devices(agents_per_feeder,base_scale,
            np.random.default_rng(rating_seed),np.random.default_rng(curve_seed))
        chosen = np.random.default_rng(position_seed).choice(placement,agents_per_feeder,
            replace=agents_per_feeder>len(placement))
        global_positions = node_maps[feeder, chosen + 3] - 3
        for control,position in zip(devices,global_positions,strict=True):
            fleet.append(dict(agent_name=f'agent_{len(fleet)}',
                              devices=[dict(control,net_index=int(position))]))
    config.update(agent_configs=fleet,
        network_name='ieee8500' if feeders==1 else f'ieee8500_multi_{feeders}',
        run_name=f'cs4_independent_f{feeders}_n{len(fleet)}_fleet{fleet_seed}')
    return config


def fleet_sample_arrays(agent_configs):
    """Retain local physical samples without global names or feeder offsets."""
    per_feeder = agent_configs[0]['devices'][0]['agents_per_feeder']
    feeders = len(agent_configs)//per_feeder
    controls = [agent['devices'][0] for agent in agent_configs]
    ratings = np.asarray([control['capacity'] if control['type']=='battery' else
        control['p_rated'] if control['type']=='heat_pump' else control['p_max']
        for control in controls],dtype=np.float64).reshape(feeders,per_feeder)
    curves = np.asarray([[control[name] for name in CURVE_GRIDS] for control in controls
        if control['type']=='battery'],dtype=np.float64).reshape(feeders,-1,6)
    positions = np.asarray([control['net_index'] for control in controls],dtype=np.int32).reshape(feeders,per_feeder)
    if feeders>1:
        with np.load(str(files('sageflex.data').joinpath('networks/ieee8500/network.npz'))) as archive:
            node_maps = feeder_node_maps(archive['node_names'], feeders)
        positions = np.asarray([
            np.argsort(mapped)[np.searchsorted(np.sort(mapped), row + 3)] - 3
            for mapped, row in zip(node_maps, positions, strict=True)
        ], dtype=np.int32)
    return dict(raw_capacity_or_power=ratings,battery_curves=curves,local_net_index=positions,
                curve_names=np.asarray(tuple(CURVE_GRIDS)))


def fleet_sampling_manifest(samples,seed):
    """Hash actual local ratings, curves and positions independently."""
    hashes = {name:[hashlib.sha256(row.tobytes()).hexdigest() for row in samples[name]]
              for name in ('raw_capacity_or_power','battery_curves','local_net_index')}
    return dict(fleet_seed=seed,feeders=samples['local_net_index'].shape[0],
        agents_per_feeder=samples['local_net_index'].shape[1],
        generator='numpy SeedSequence(fleet_seed).spawn(feeders); each child spawns ratings, curves, positions',
        physical_sample_sha256=hashes,unique_feeders={name:len(set(entries)) for name,entries in hashes.items()},
        passive_scope='New ratings use original base-scale passive-peak formulas; control multiplier1.8 is applied separately.',
        source_scope='Household source-row assignment and shared tariff/weather/solar-noise protocol remain unchanged.')


class IndependentFeederProfiles(BaseEpisodeProvider):
    """Reuse compact source rows while fitting each independently scaled target."""

    def __init__(self,config,base_provider):
        super().__init__(allowed_splits=tuple(base_provider.allowed_splits))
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
        self.training_statistics={name:np.tile(np.asarray(entries),self.feeders)
            for name,entries in base_provider.get_normalization_stats('train').items()
            if name not in ('net_demand_min','net_demand_max')}
        train_min=np.full(self.num_agents,np.inf,dtype=np.float32)
        train_max=np.full(self.num_agents,-np.inf,dtype=np.float32)
        passive_bound=np.zeros(self.num_agents,dtype=np.float32)
        for split in ('train','validation','test'):
            if split not in self.allowed_splits or base_provider.get_split_episode_count(split) == 0:
                continue
            minimum, maximum = base_provider.net_demand_extrema(self.profile_plan, split=split)
            if split == 'train':
                train_min, train_max = minimum, maximum
            # These are numeric guards, not learned observation statistics.
            passive_bound = np.maximum(passive_bound, np.maximum(np.abs(minimum), np.abs(maximum)))
        self.training_statistics.update(net_demand_min=train_min,net_demand_max=train_max)
        self.passive_net_max_abs_by_agent=passive_bound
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
            scope='Independent device ratings, curves and placements; repeated compact household source rows. '
                  'Net-demand observation extrema are refitted exactly on training episodes with new scales. '
                  'Numeric passive bounds cover accessible episodes; solar-noise envelope stays in build_network.')

    def get_split_episode_count(self,split='train'):
        return self.base_provider.get_split_episode_count(split)

    def get_split_episode_ids(self,split='train'):
        return self.base_provider.get_split_episode_ids(split)

    def get_normalization_stats(self,split=None):
        self.base_provider.get_normalization_stats(split)
        return self.training_statistics

    def get_episode(self,*,split,index):
        return self.base_provider.get_episode(split=split,index=index)

    def get_episode_profiles(self,split_index,split='test'):
        return self.base_provider.get_episode_profiles(split_index,split)

    def get_episode_metadata(self,split_index,split='test'):
        return self.base_provider.get_episode_metadata(split_index,split)

    def batches(self,*,split,batch_size,seed,shuffle,repeat):
        return self.base_provider.batches(split=split,batch_size=batch_size,seed=seed,shuffle=shuffle,repeat=repeat)

    def restore_batches(self,snapshot):
        return self.base_provider.restore_batches(snapshot)

    def set_split(self,split):
        self.base_provider.set_split(split);self.split=self.base_provider.split

    def begin_epoch(self):
        self.base_provider.begin_epoch()

    def __next__(self):
        return next(self.base_provider)

    @property
    def profile_shapes(self):
        return self.base_provider.profile_shapes

    def write_metadata(self,output):
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        arrays={name:entries for name,entries in self.training_statistics.items()}
        arrays['passive_net_max_abs_by_agent']=self.passive_net_max_abs_by_agent
        for index,group in enumerate(self.profile_plan.groups):
            for name in ('target_indices','owner_indices','source_rows','scales'):
                arrays[f'group_{index}_{name}']=getattr(group,name)
        mapping=output/'independent-profile-mapping.npz';np.savez_compressed(mapping,**arrays)
        document=dict(self.metadata,mapping_file=mapping.name,mapping_sha256=hashlib.sha256(mapping.read_bytes()).hexdigest())
        (output/'independent-profiles.json').write_text(json.dumps(document,indent=2)+'\n')
        return document

    def close(self):
        self.base_provider.close()


@dataclass
class IndependentFeederRuntime:
    environment: object
    episode_provider: IndependentFeederProfiles
    environment_metadata: object

    def __enter__(self):
        return self

    def __exit__(self,exc_type,exc_value,traceback):
        self.episode_provider.close()


def build_independent_runtime(config,base_provider,*,data_split='train'):
    provider=IndependentFeederProfiles(config,base_provider)
    environment=build_environment(config,data_split=data_split,episode_provider=provider)
    return IndependentFeederRuntime(environment,provider,build_environment_metadata(environment))
