"""Independent IEEE8500 fleets, profile mapping and training settings."""

from dataclasses import asdict, replace
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from sageflex.api import build_episode_provider
from sageflex.algorithms.gradmap import PRDL_GRADMAP
from sageflex.data.assignments import build_profile_requirements
from sageflex.data.profile_schema import (
    ProfileRequirement,
    ProfileSchema,
    ProfileSignal,
    ProfileTarget,
    ResolvedProfileGroup,
    ResolvedProfilePlan,
    profile_plan_manifest,
)
from sageflex.data.providers import BaseEpisodeProvider
from sageflex.devices.demand import DEVICE_SPEC as DEMAND_SPEC
from sageflex.devices.solar import DEVICE_SPEC as SOLAR_SPEC
from sageflex.env_tools.numerics import float32_reduction_upper_bound
from sageflex.envs.distnet_env import DistNetEnv, EnvironmentParameters
from sageflex.networks import DistributionNetwork
from sageflex.networks.ieee8500 import feeder_node_maps
from sageflex.networks.profiles import build_network_profile_requirements

PAPER_PROFILES = "cs4_ieee8500_single_device_20261116"

CLOCK = ProfileRequirement(
    schema=ProfileSchema(
        "profile_clock",
        (ProfileSignal("source_global_step", "index", minimum=0.0, maximum=38015.0),),
    ),
    target_kind="network",
    targets=(
        ProfileTarget(
            target_index=0,
            owner_index=0,
            agent_name=None,
            device_name=None,
            network_target_name="clock",
            scale=1.0,
        ),
    ),
)

CURVE_GRIDS = {
    "eta_1_chg": np.linspace(88, 92, 10),
    "eta_0_chg": np.linspace(0, 60, 10),
    "k_chg": np.linspace(3, 10, 10),
    "eta_1_dis": np.linspace(88, 92, 10),
    "eta_0_dis": np.linspace(20, 60, 10),
    "k_dis": np.linspace(2.5, 10, 10),
}


class SharedWeatherDistNetEnv(DistNetEnv):
    """Keep passive demand/PV at the meter rather than creating extra devices."""

    @classmethod
    def network_profile_requirements(cls, config):
        requirements = list(DistNetEnv.network_profile_requirements(config)) + [CLOCK]
        for spec, name, sign in (
            (DEMAND_SPEC, "demand", 1.0),
            (SOLAR_SPEC, "solar", -1.0),
        ):
            targets = tuple(
                ProfileTarget(
                    target_index=index,
                    owner_index=index,
                    agent_name=agent["agent_name"],
                    device_name=None,
                    network_target_name=f"{name}_{index}",
                    scale=agent["devices"][0][f"passive_{name}_peak_kW"],
                )
                for index, agent in enumerate(config.agent_configs)
            )
            requirements.append(
                ProfileRequirement(
                    schema=spec.profile_schema,
                    target_kind="network",
                    targets=targets,
                    net_demand_signal=name,
                    net_demand_sign=sign,
                )
            )
        return tuple(requirements)

    def build_network(
        self, network_name, network_seed, hours, dt, environment_parameters, network
    ):
        self.agents_per_feeder = self.agent_configs[0]["devices"][0][
            "agents_per_feeder"
        ]
        # Bound the extra meter profiles before the public network is installed.
        demand = self.episode_provider.profile_plan.group("demand").scales
        solar = self.episode_provider.profile_plan.group("solar").scales
        passive_bound = demand.astype(np.float64) + 1.3 * solar.astype(np.float64)
        active_bound = np.asarray(self.net_load_power_bounds, dtype=np.float64)
        total_bound = np.nextafter(
            (active_bound + passive_bound).astype(np.float32), np.float32(np.inf)
        )
        reactive_bound = np.nextafter(
            (0.2 * total_bound.astype(np.float64)).astype(np.float32),
            np.float32(np.inf),
        )
        self.agent_net_load_abs_bounds = total_bound
        self.agent_q_abs_bounds = reactive_bound
        self.network_net_load_abs_bound = float32_reduction_upper_bound(
            total_bound, "CS4 meter power"
        )
        self.network_q_abs_bound = float32_reduction_upper_bound(
            reactive_bound, "CS4 meter reactive power"
        )
        if network is None:
            network = DistributionNetwork.create(
                network_name=network_name,
                num_meters=self.num_agents,
                seed=network_seed,
                v_min=environment_parameters.v_min,
                v_max=environment_parameters.v_max,
                i_limit=environment_parameters.line_amp_limit,
                feeder_base_load_scale=environment_parameters.feeder_base_load_scale,
                meter_to_bus=self.meter_bus_indices,
                distribution_derivative=environment_parameters.distribution_derivative,
                distribution_power_flow=environment_parameters.distribution_power_flow,
                distribution_linear_solver=environment_parameters.distribution_linear_solver,
                native_adjoint_tolerance=environment_parameters.native_adjoint_tolerance,
                native_adjoint_regularization=environment_parameters.native_adjoint_regularization,
            )
            network = network.replace(
                profile_requirements=tuple(
                    group.requirement
                    for group in self.episode_provider.profile_plan.groups
                    if group.requirement.target_kind == "network"
                )
            )
        DistNetEnv.build_network(
            self,
            network_name=network_name,
            network_seed=network_seed,
            hours=hours,
            dt=dt,
            environment_parameters=environment_parameters,
            network=network,
        )

    def build_state(
        self,
        t,
        stored_energy_kWh,
        indoor_temperature_degC,
        previous_generator_power_kW,
        profile_values,
        slack_p_kW,
        v_min_A,
        v_max_A,
        v_min_B,
        v_max_B,
        v_min_C,
        v_max_C,
        max_line_loading,
        user_state,
        network_state,
    ):
        tick = profile_values["profile_clock"]["source_global_step"][0].astype(
            jnp.int32
        )
        key = jax.random.fold_in(jax.random.PRNGKey(345), tick)
        # Replicated feeders see the verified single-feeder solar realization.
        multipliers = jax.random.uniform(
            key, (self.agents_per_feeder,), dtype=jnp.float64, minval=0.7, maxval=1.3
        )
        multipliers = jnp.tile(multipliers, self.num_agents // self.agents_per_feeder)
        solar = profile_values["solar"].copy(
            {
                "solar": (profile_values["solar"]["solar"] * multipliers).astype(
                    jnp.float32
                )
            }
        )
        return DistNetEnv.build_state(
            self,
            t,
            stored_energy_kWh,
            indoor_temperature_degC,
            previous_generator_power_kW,
            profile_values.copy({"solar": solar}),
            slack_p_kW,
            v_min_A,
            v_max_A,
            v_min_B,
            v_max_B,
            v_min_C,
            v_max_C,
            max_line_loading,
            user_state,
            network_state,
        )

    @staticmethod
    def passive_meter_power(state):
        return (
            state.profile_values["demand"]["demand"]
            - state.profile_values["solar"]["solar"]
        )

    def aggregate_agent_metrics(self, state, buffers):
        metrics = super().aggregate_agent_metrics(state, buffers)
        power = metrics.net_load + self.passive_meter_power(state)
        tariff = state.profile_values["agent"]
        energy_cost = (
            jax.nn.relu(power) * tariff["import_price"]
            - jax.nn.relu(-power) * tariff["export_price"]
        ) * self.dt
        local_cost = self.mapping.sum_device_values_to_agents(buffers.local_raw_cost)
        return metrics._replace(
            net_load=power.astype(jnp.float32),
            raw_cost=(local_cost + energy_cost).astype(jnp.float32),
        )

    def network_step(self, state, meter_p_kW, meter_q_kVAr, *, adjoint_diagnostic=None):
        # The archived model uses Q/P=.2 for the complete signed meter injection.
        return super().network_step(
            state, meter_p_kW, 0.2 * meter_p_kW, adjoint_diagnostic=adjoint_diagnostic
        )

    def get_obs(self, state, voltage_observation):
        observations = (
            super().get_obs(state, voltage_observation).reshape(self.num_agents, 8)
        )
        passive = (
            self.passive_meter_power(state) - self.net_demand_min
        ) / self.net_demand_normalisation
        # Preserve the archived intentional voltage feature scale, independently
        # of the unchanged physical voltage limits at 0.9 and 1.1 pu.
        voltage = (jnp.asarray(voltage_observation, dtype=jnp.float32) - 1.0) / 0.05
        observations = observations.at[:, 2].set(passive).at[:, 7].set(voltage)
        heat_pump = self.device_plans_by_type["heat_pump"][0].control_positions[0]
        return observations.at[:, 5].set(observations[heat_pump, 5]).reshape(-1)


def sample_controls(agents, ratings, curves):
    """Yield physical controls and passive solar ratios in the original RNG order."""
    counts = [agents // 3 + (index < agents % 3) for index in range(3)]
    for device_type, count in zip(("battery", "heat_pump", "gen"), counts, strict=True):
        for within_type in range(count):
            if device_type == "battery":
                capacity = 10.0 * ratings.uniform(0.7, 1.3)
                power = 0.5 * capacity
                control = dict(
                    type=device_type,
                    device_name=device_type,
                    capacity=capacity,
                    max_power=power,
                    end_soc_target=0.5 * capacity,
                    use_nonlinear_efficiency=True,
                    device_safe_clipping=True,
                    deg_cost_coeff=0.005,
                    **{
                        name: float(curves.choice(grid))
                        for name, grid in CURVE_GRIDS.items()
                    },
                )
            elif device_type == "heat_pump":
                power = 5.6 * ratings.uniform(0.7, 1.3)
                control = dict(
                    type=device_type,
                    device_name=device_type,
                    p_rated=power,
                    p_rated_ref=5.6,
                    c_th=2.0,
                    r_th=5.0,
                    cop=2.25,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                    deg_cost_coeff=0.005,
                    device_safe_clipping=True,
                )
            else:
                power = 5.0 * ratings.uniform(0.7, 1.3)
                control = dict(
                    type=device_type,
                    device_name=device_type,
                    p_max=power,
                    p_min=0.2 * power,
                    ramp_up=0.5,
                    ramp_down=0.5,
                    cost_coeff_linear=0.0916,
                    cost_coeff_quad=0.01,
                    device_safe_clipping=True,
                )
            yield control, power, 0.5 if within_type % 2 == 0 else 1.5


def fleet_sample_arrays(agent_configs):
    """Retain local physical samples without global names or feeder offsets."""
    per_feeder = agent_configs[0]["devices"][0]["agents_per_feeder"]
    feeders = len(agent_configs) // per_feeder
    controls = [agent["devices"][0] for agent in agent_configs]
    ratings = np.asarray(
        [
            (
                control["capacity"]
                if control["type"] == "battery"
                else (
                    control["p_rated"]
                    if control["type"] == "heat_pump"
                    else control["p_max"]
                )
            )
            for control in controls
        ],
        dtype=np.float64,
    ).reshape(feeders, per_feeder)
    curves = np.asarray(
        [
            [control[name] for name in CURVE_GRIDS]
            for control in controls
            if control["type"] == "battery"
        ],
        dtype=np.float64,
    ).reshape(feeders, -1, 6)
    positions = np.asarray(
        [control["net_index"] for control in controls], dtype=np.int32
    ).reshape(feeders, per_feeder)
    if feeders > 1:
        with np.load(
            str(files("sageflex.networks").joinpath("cases/ieee8500/network.npz"))
        ) as archive:
            node_maps = feeder_node_maps(archive["node_names"], feeders)
        positions = np.asarray(
            [
                np.argsort(mapped)[np.searchsorted(np.sort(mapped), row + 3)] - 3
                for mapped, row in zip(node_maps, positions, strict=True)
            ],
            dtype=np.int32,
        )
    return dict(
        raw_capacity_or_power=ratings,
        battery_curves=curves,
        local_net_index=positions,
        curve_names=np.asarray(tuple(CURVE_GRIDS)),
    )


def fleet_sampling_manifest(samples, seed):
    """Hash actual local ratings, curves and positions independently."""
    hashes = {
        name: [hashlib.sha256(row.tobytes()).hexdigest() for row in samples[name]]
        for name in ("raw_capacity_or_power", "battery_curves", "local_net_index")
    }
    return dict(
        fleet_seed=seed,
        feeders=samples["local_net_index"].shape[0],
        agents_per_feeder=samples["local_net_index"].shape[1],
        generator="numpy SeedSequence(fleet_seed).spawn(feeders); each child spawns ratings, curves, positions",
        physical_sample_sha256=hashes,
        unique_feeders={name: len(set(entries)) for name, entries in hashes.items()},
        passive_scope="New ratings use original base-scale passive-peak formulas; control multiplier1.8 is applied separately.",
        source_scope="Household source-row assignment and shared tariff/weather/solar-noise protocol remain unchanged.",
    )


def repeated_profile_plan(config, base_plan, feeders):
    """Use full target ownership with repeated base household source rows."""
    environment = config.environment
    requirements = (
        *build_profile_requirements(
            config.agent_configs, environment.device_specs, environment.agent_spec
        ),
        *build_network_profile_requirements(config, environment),
    )
    groups = []
    for requirement in requirements:
        base = base_plan.group(requirement.schema.group)
        targets = requirement.targets
        # Only household demand has multiple source rows in this experiment.
        source_rows = (
            np.tile(base.source_rows, feeders)
            if base.group == "demand"
            else np.zeros(len(targets), dtype=np.int32)
        )
        groups.append(
            ResolvedProfileGroup(
                requirement=requirement,
                assignment_mode=(
                    "repeat_single_feeder" if base.group == "demand" else "shared"
                ),
                source_ids=base.source_ids,
                target_indices=np.asarray([target.target_index for target in targets]),
                owner_indices=np.asarray([target.owner_index for target in targets]),
                source_rows=source_rows,
                scales=np.asarray([target.scale for target in targets]),
            )
        )
    return ResolvedProfilePlan(tuple(groups))


class IndependentFeederProfiles(BaseEpisodeProvider):
    """Reuse compact source rows while fitting each independently scaled target."""

    def __init__(self, config, base_provider, normalization_stats=None):
        super().__init__(allowed_splits=tuple(base_provider.allowed_splits))
        self.base_provider = base_provider
        self.split = base_provider.split
        self.feeders = config.num_agents // base_provider.num_agents
        self.num_agents = self.num_devices = config.num_agents
        self.num_parallel_envs = base_provider.num_parallel_envs
        self.episode_length = base_provider.episode_length
        self.interval_seconds = base_provider.interval_seconds
        self.dataset_identity = base_provider.dataset_identity
        self.dataset_root = base_provider.dataset_root
        self.data_storage = base_provider.data_storage
        self.compact_bytes = base_provider.compact_bytes
        self.episode_batch_bytes = base_provider.episode_batch_bytes
        self.assignment_summary = (
            f"{self.feeders} independent device fleets reuse the first feeder's source-row assignments; "
            "device ratings and training net-demand extrema remain independent.\n"
            + base_provider.assignment_summary
        )
        self.profile_plan = repeated_profile_plan(
            config, base_provider.profile_plan, self.feeders
        )
        self.agent_signature = tuple(
            agent["agent_name"] for agent in config.agent_configs
        )
        scales = np.ones(self.num_devices, dtype=np.float32)
        for group in self.profile_plan.groups:
            if group.requirement.target_kind == "device":
                scales[group.target_indices] = group.scales
        self.device_signature = tuple(
            (
                agent["agent_name"],
                agent["devices"][0]["device_name"],
                agent["devices"][0]["type"],
                float(scales[index]),
            )
            for index, agent in enumerate(config.agent_configs)
        )
        self.tariff_max_abs_by_agent = np.tile(
            np.asarray(base_provider.tariff_max_abs_by_agent), self.feeders
        )
        self.training_statistics = normalization_stats if normalization_stats is not None else {
            name: np.tile(np.asarray(entries), self.feeders)
            for name, entries in base_provider.get_normalization_stats("train").items()
            if name not in ("net_demand_min", "net_demand_max")
        }
        train_min = np.full(self.num_agents, np.inf, dtype=np.float32)
        train_max = np.full(self.num_agents, -np.inf, dtype=np.float32)
        passive_bound = np.zeros(self.num_agents, dtype=np.float32)
        for split in ("train", "validation", "test"):
            if (
                split not in self.allowed_splits
                or base_provider.get_split_episode_count(split) == 0
            ):
                continue
            minimum, maximum = base_provider.net_demand_extrema(
                self.profile_plan, split=split
            )
            if split == "train":
                train_min, train_max = minimum, maximum
            # These are numeric guards, not learned observation statistics.
            passive_bound = np.maximum(
                passive_bound, np.maximum(np.abs(minimum), np.abs(maximum))
            )
        if normalization_stats is None:
            self.training_statistics.update(net_demand_min=train_min, net_demand_max=train_max)
        self.passive_net_max_abs_by_agent = passive_bound
        effective = profile_plan_manifest(self.profile_plan)
        self.cache_key = (
            "independent-fleet-"
            + hashlib.sha256(
                (base_provider.cache_key + ":" + effective["sha256"]).encode()
            ).hexdigest()
        )
        self.profile_cache_hit = base_provider.profile_cache_hit
        self.metadata = dict(
            format="cs4-independent-device-fleets-v1",
            feeders=self.feeders,
            base_agents=base_provider.num_agents,
            agents=self.num_agents,
            physical_devices=self.num_devices,
            dataset=asdict(self.dataset_identity),
            source_cache_key=base_provider.cache_key,
            source_cache_hit=self.profile_cache_hit,
            effective_cache_key=self.cache_key,
            base_profile_plan=profile_plan_manifest(base_provider.profile_plan),
            effective_profile_plan=effective,
            training_statistics={
                name: dict(
                    shape=list(entries.shape),
                    dtype=str(entries.dtype),
                    sha256=hashlib.sha256(entries.tobytes()).hexdigest(),
                )
                for name, entries in self.training_statistics.items()
            },
            scope="Independent device ratings, curves and placements; repeated compact household source rows. "
            "Net-demand observation extrema are refitted exactly on training episodes with new scales. "
            "Numeric passive bounds cover accessible episodes; solar-noise envelope stays in build_network.",
        )
        self.data_assignments = self.metadata

    @property
    def dataset_splits(self):
        return self.base_provider.dataset_splits

    def get_split_episode_count(self, split="train"):
        return self.base_provider.get_split_episode_count(split)

    def get_split_episode_ids(self, split="train"):
        return self.base_provider.get_split_episode_ids(split)

    def get_normalization_stats(self, split=None):
        self.base_provider.get_normalization_stats(split)
        return self.training_statistics

    def get_episode(self, *, split, index):
        return self.base_provider.get_episode(split=split, index=index)

    def get_episode_profiles(self, split_index, split="test"):
        return self.base_provider.get_episode_profiles(split_index, split)

    def get_episode_metadata(self, split_index, split="test"):
        return self.base_provider.get_episode_metadata(split_index, split)

    def batches(self, *, split, batch_size, seed, shuffle, repeat):
        return self.base_provider.batches(
            split=split,
            batch_size=batch_size,
            seed=seed,
            shuffle=shuffle,
            repeat=repeat,
        )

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
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        arrays = {name: entries for name, entries in self.training_statistics.items()}
        arrays["passive_net_max_abs_by_agent"] = self.passive_net_max_abs_by_agent
        for index, group in enumerate(self.profile_plan.groups):
            for name in ("target_indices", "owner_indices", "source_rows", "scales"):
                arrays[f"group_{index}_{name}"] = getattr(group, name)
        mapping = output / "independent-profile-mapping.npz"
        np.savez_compressed(mapping, **arrays)
        document = dict(
            self.metadata,
            mapping_file=mapping.name,
            mapping_sha256=hashlib.sha256(mapping.read_bytes()).hexdigest(),
        )
        (output / "independent-profiles.json").write_text(
            json.dumps(document, indent=2) + "\n"
        )
        return document

    def close(self):
        self.base_provider.close()


def independent_provider(config, **options):
    """Read one compact source bank and retain the full target-device mapping."""
    count = config.agent_configs[0]["devices"][0]["agents_per_feeder"]
    base = replace(
        config,
        agent_configs=config.agent_configs[:count],
        network_name="ieee8500",
        episode_provider_factory=None,
    )
    reader = build_episode_provider(base, **options)
    return IndependentFeederProfiles(config, reader, options.get("normalization_stats"))


def experiment(
    *,
    feeders=120,
    agents_per_feeder=8500,
    fleet_seed=42,
    batch=4,
    episode_batch_size=16,
    training_device_ids=(0, 1),
    solver="spineax_cudss",
    data_path=f"{PAPER_PROFILES}/train",
    runs_directory="results/runs",
    seed=42,
    dual_updates=10,
    policy_updates_per_dual_update=40,
    control_multiplier=1.8,
    process_dual_lr=600.0,
    feeder_base_load_scale=0.4,
):
    """Keep independent physical samples, shared source rows and the paper budget explicit."""
    base_scale = 0.012 * 100000 / agents_per_feeder
    with np.load(
        str(files("sageflex.networks").joinpath("cases/ieee8500/network.npz"))
    ) as archive:
        placement = archive["placement"].copy()
        node_maps = feeder_node_maps(archive["node_names"], feeders)
    fleet = []
    for feeder, child in enumerate(np.random.SeedSequence(fleet_seed).spawn(feeders)):
        rating_seed, curve_seed, position_seed = child.spawn(3)
        controls = sample_controls(
            agents_per_feeder,
            np.random.default_rng(rating_seed),
            np.random.default_rng(curve_seed),
        )
        chosen = np.random.default_rng(position_seed).choice(
            placement, agents_per_feeder, replace=agents_per_feeder > len(placement)
        )
        positions = node_maps[feeder, chosen + 3] - 3
        for (control, power, solar_ratio), position in zip(
            controls, positions, strict=True
        ):
            scaled = float(np.float32(np.float32(power) * np.float32(base_scale)))
            device = dict(
                control,
                net_index=int(position),
                agents_per_feeder=agents_per_feeder,
                passive_demand_peak_kW=32.0 * scaled,
                passive_solar_peak_kW=2.0 * scaled * solar_ratio,
            )
            fleet.append(dict(agent_name=f"agent_{len(fleet)}", devices=[device]))
    return dict(
        algorithm=PRDL_GRADMAP,
        environment=SharedWeatherDistNetEnv,
        episode_provider_factory=independent_provider,
        network_name="ieee8500" if feeders == 1 else f"ieee8500_multi_{feeders}",
        agent_configs=fleet,
        environment_options=dict(
            network_seed=42,
            environment_parameters=EnvironmentParameters(
                capacity_scale=base_scale * control_multiplier,
                feeder_base_load_scale=feeder_base_load_scale,
                v_min=0.9,
                v_max=1.1,
                distribution_power_flow="implicit_zbus",
                distribution_derivative="implicit",
                distribution_linear_solver=solver,
                native_adjoint_tolerance=1e-8,
                native_adjoint_regularization=0.0,
            ),
        ),
        action_type="continuous",
        hidden_dims=(16,),
        activation="tanh",
        initial_log_std=-2.0,
        entropy_coefficient=0.01,
        learning_rate=5e-4,
        max_gradient_norm=0.5,
        proximal_updates=80,
        initial_proximal_coefficient=50.0,
        minimum_proximal_coefficient=50.0,
        maximum_proximal_coefficient=1e4,
        proximal_adjustment_factor=1.1,
        trust_region_radius=0.03,
        checkpoint_environment_step=True,
        dual_updates=dual_updates,
        policy_updates_per_dual_update=policy_updates_per_dual_update,
        dual_learning_rates={
            name: (150.0 if name in ("soc_end", "temp_end") else process_dual_lr)
            for name in (
                "voltage",
                "soc_step",
                "soc_end",
                "temp_step",
                "temp_end",
                "gen_ramp",
            )
        },
        seed=seed,
        training_episode_order_seed=4242,
        evaluation_seed=12387,
        num_parallel_envs=batch,
        episode_batch_size=episode_batch_size,
        training_device_ids=training_device_ids,
        hours=24.0,
        dt=0.25,
        steps_per_environment_per_update=96,
        data_path=data_path,
        profile_assignments={
            "assignment": {
                "agents": "shared",
                "devices": {
                    "demand": "sample_with_replacement",
                    "solar": "shared",
                    "heat_pump": "shared",
                },
                "network": {
                    "distribution_demand": "shared",
                    "profile_clock": "shared",
                    "demand": "sample_with_replacement",
                    "solar": "shared",
                },
            },
            "assignment_seed": 42,
        },
        validation_fraction=0.0,
        validation_seeds=(),
        selection_strategy="final",
        updates_per_chunk=1,
        checkpoint_interval_chunks=10,
        max_resume_checkpoints=2,
        record_episode_batches=True,
        evaluation_batch_size=1,
        tracking_mode="disabled",
        runs_directory=str(runs_directory),
        run_name=f"cs4_independent_f{feeders}_n{len(fleet)}_fleet{fleet_seed}",
    )
