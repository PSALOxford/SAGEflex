"""End-to-end proof that one schema-backed device stays locally extensible."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Self

from flax import struct
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from sageflex.data.profile_schema import ProfileSchema, ProfileSignal
from sageflex.data.providers import GrainEpisodeProvider
from sageflex.data.setup import initialise_data_package
from sageflex.data.verification import verify_data_package
from sageflex.envs.device_catalog import (
    DEVICE_SPECS,
    AgentSpec,
    DeviceSpec,
    ProfileTelemetry,
    build_profile_requirements,
)
from sageflex.envs.env_blocks import (
    BlockNonControllableDemand,
    BlockStepResult,
    DeviceNumericBounds,
)
from sageflex.envs.hems import HEMS
from sageflex.jaxmarl_util.spaces import Box
from sageflex.viz.rollouts import collect_rollout, plot_rollout


@struct.dataclass
class BlockProfiledLoad:
    """Controllable load whose available power comes from its own profile."""

    rated_power_kW: jax.Array  # float32 scalar

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        dt: float,
        episode_length: int,
        capacity_scale: float,
        default_action_type: str,
    ) -> Self:
        del dt, episode_length, default_action_type
        return cls(
            rated_power_kW=jnp.asarray(
                float(config["rated_power_kW"]) * capacity_scale,
                dtype=jnp.float32,
            )
        )

    def metadata_values(self) -> tuple[jax.Array, jax.Array, float, float]:
        return self.rated_power_kW, self.rated_power_kW, 0.0, 1.0

    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(self.rated_power_kW),
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    @staticmethod
    def get_action_space() -> Box:
        return Box(-1.0, 1.0, (1,), dtype=jnp.float32)

    def initial_state_bounds(
        self,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return zero, zero, self.rated_power_kW, zero

    def observe(
        self,
        global_state: Any,
        device_index: int,
        remaining_episode_fraction: Any,
        profile_values: Mapping[str, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        del remaining_episode_fraction
        previous_power = global_state.previous_generator_power[device_index]
        resource = previous_power / (self.rated_power_kW + 1e-5)
        urgency = 1.0 - profile_values["availability"]
        return resource.astype(jnp.float32), urgency.astype(jnp.float32)

    def step(
        self,
        global_state: Any,
        raw_action: jax.Array,
        device_index: int,
        profile_values: Mapping[str, jax.Array],
    ) -> BlockStepResult:
        del global_state
        duty = (jnp.clip(raw_action, -1.0, 1.0) + 1.0) / 2.0
        actual_power = (
            jnp.ravel(duty)[0]
            * self.rated_power_kW
            * profile_values["availability"]
        ).astype(jnp.float32)
        zero = jnp.asarray(0.0, dtype=jnp.float32)
        return BlockStepResult(
            next_phys_state=actual_power,
            net_load_contrib=actual_power,
            actual_power=actual_power,
            raw_cost=zero,
        )


@struct.dataclass
class BlockProfiledLoadWithAuxiliaryDemand(BlockProfiledLoad):
    """Test device whose network contribution differs from actuator power."""

    def numeric_bounds(self) -> DeviceNumericBounds:
        return DeviceNumericBounds(
            net_load_abs_kW=np.float32(self.rated_power_kW + 0.5),
            local_cost_abs=np.float32(0.0),
            constraints=(),
        )

    def step(
        self,
        global_state: Any,
        raw_action: jax.Array,
        device_index: int,
        profile_values: Mapping[str, jax.Array],
    ) -> BlockStepResult:
        result = super().step(
            global_state,
            raw_action,
            device_index,
            profile_values,
        )
        auxiliary_demand = jnp.asarray(0.5, dtype=jnp.float32)
        return result.replace(
            net_load_contrib=result.net_load_contrib + auxiliary_demand
        )


PROFILED_LOAD_SPEC = DeviceSpec(
    type_name="profiled_load",
    block_class=BlockProfiledLoad,
    controllable=True,
    state_field="previous_generator_power",
    constraints=(),
    type_code=99,
    q_over_p=0.0,
    profile_schema=ProfileSchema(
        group="profiled_load",
        signals=(
            ProfileSignal(
                "availability",
                "unitless",
                minimum=0.0,
                maximum=1.0,
            ),
        ),
    ),
)

PROFILED_LOAD_WITH_AUX_SPEC = replace(
    PROFILED_LOAD_SPEC,
    block_class=BlockProfiledLoadWithAuxiliaryDemand,
)


AGENT_SPEC_WITH_CARBON = AgentSpec(
    profile_schema=ProfileSchema(
        group="agent",
        signals=(
            ProfileSignal("import_price", "GBP_per_kWh"),
            ProfileSignal("export_price", "GBP_per_kWh"),
            ProfileSignal("carbon_intensity", "kgCO2_per_kWh"),
        ),
    )
)


class ProfiledLoadHEMS(HEMS):
    """HEMS extension with one profile-backed controllable load."""

    device_specs = (*DEVICE_SPECS, PROFILED_LOAD_SPEC)


class AuxiliaryDemandHEMS(HEMS):
    """HEMS extension whose profiled load also carries passive demand."""

    device_specs = (*DEVICE_SPECS, PROFILED_LOAD_WITH_AUX_SPEC)


class BlockProfiledPassiveDemand(BlockNonControllableDemand):
    @staticmethod
    def step_batch(blocks, global_state, device_indices, profile_values):
        del blocks, global_state, device_indices
        return profile_values["availability"]


class ProfiledPassiveHEMS(HEMS):
    device_specs = (*DEVICE_SPECS, replace(
        PROFILED_LOAD_SPEC,
        block_class=BlockProfiledPassiveDemand,
        controllable=False,
        state_field=None,
        profile_schema=replace(
            PROFILED_LOAD_SPEC.profile_schema, scale_parameter="peak_power_kW",
        ),
        profile_telemetry=ProfileTelemetry(
            "availability", "custom_demand_kW", "kW", net_demand_sign=1.0,
        ),
    ))


class CarbonAwareHEMS(ProfiledLoadHEMS):
    """HEMS extension that appends carbon intensity to observations."""

    agent_spec = AGENT_SPEC_WITH_CARBON

    def get_obs(self, state, voltage_observation):
        standard = super().get_obs(state, voltage_observation)
        carbon = self.profile_signal_values(
            state,
            self.agent_spec.profile_schema,
            "carbon_intensity",
        )
        return {
            agent: jnp.concatenate(
                (standard[agent], carbon[agent_index : agent_index + 1])
            ).astype(jnp.float32)
            for agent_index, agent in enumerate(self.agents)
        }


def _write_dataset(
    root: Path,
    *,
    environment: type[HEMS],
    include_carbon: bool = False,
) -> dict[str, object]:
    (root / "src" / "sageflex").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        "[project]\nname = 'sageflex-profile-device-test'\n",
        encoding="utf-8",
    )
    config = SimpleNamespace(
        data_path="profiles",
        config_source_path=str(root / "config.py"),
        environment=environment,
        environment_options={},
    )
    answers = ["2", "60", "2", "yes"]
    if not include_carbon:
        answers.append("yes")  # Provide custom standard agent data.
    answers.extend(("4", "1"))
    answer_iter = iter(answers)
    dataset = initialise_data_package(
        config=config,
        input_fn=lambda _: next(answer_iter),
        print_fn=lambda _: None,
    )
    time_idx = np.arange(4, dtype=np.int64)
    agent_columns = {
        "time_idx": time_idx,
        "agent_id": "tariff_source",
        "import_price__GBP_per_kWh": np.full(4, 0.2),
        "export_price__GBP_per_kWh": np.full(4, 0.1),
    }
    if include_carbon:
        agent_columns["carbon_intensity__kgCO2_per_kWh"] = np.asarray(
            [0.30, 0.35, 0.40, 0.45],
            dtype=np.float32,
        )
    pd.DataFrame(
        agent_columns
    ).to_csv(dataset / "agent.csv", index=False)
    pd.DataFrame(
        {
            "time_idx": time_idx,
            "device_id": "load_source",
            "availability__unitless": [0.25, 0.5, 0.25, 0.5],
        }
    ).to_csv(dataset / "profiled_load.csv", index=False)
    verify_data_package(dataset, config=config, print_fn=lambda _: None)
    return {
        "path": dataset,
        "assignment": {
            "agents": "shared",
            "devices": {"profiled_load": "shared"},
            "network": {},
        },
        "assignment_seed": 7,
    }


def test_profile_backed_device_changes_physics_without_core_edits(
    tmp_path: Path,
) -> None:
    agent_configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "profiled_load",
                    "device_name": "flexible_load",
                    "rated_power_kW": 4.0,
                }
            ],
        }
    ]
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(
            agent_configs,
            ProfiledLoadHEMS.device_specs,
        ),
        profile_assignments=_write_dataset(
            tmp_path,
            environment=ProfiledLoadHEMS,
        ),
        episode_length=2,
        num_parallel_envs=1,
        test_fraction=0.0,
        data_storage="memory",
    )
    try:
        env = ProfiledLoadHEMS(
            agent_configs=agent_configs,
            hours=2,
            dt=1.0,
            episode_provider=provider,
        )
        episode = next(iter(provider))
        current_step = jax.tree.map(lambda values: values[0, :, 0], episode)
        next_step = jax.tree.map(lambda values: values[0, :, 1], episode)
        state, _ = env.reset(jax.random.PRNGKey(0), current_step)

        assert tuple(state.profile_values) == ("agent", "profiled_load")
        availability = state.profile_values["profiled_load"]["availability"]
        assert availability.dtype == jnp.float32
        assert availability.shape == (1,)
        assert not hasattr(state, "demand")
        plan = env.device_plans_by_type["profiled_load"][0]
        np.testing.assert_array_equal(plan.profile_target_rows, [0])

        next_state, _, telemetry = env.step_with_telemetry(
            jax.random.PRNGKey(1),
            state,
            {"home": jnp.asarray([1.0], dtype=jnp.float32)},
            next_step,
        )

        # The current 0.25 availability caps a 4 kW request at exactly 1 kW.
        assert float(telemetry["device_action_power_kW"][0]) == 1.0
        assert float(next_state.previous_generator_power[0]) == 1.0
        assert float(
            next_state.profile_values["profiled_load"]["availability"][0]
        ) == 0.5
    finally:
        provider.close()


def test_custom_net_demand_normalization_and_cache(tmp_path: Path) -> None:
    agent_configs = [{"agent_name": "home", "devices": [
        {"type": "battery", "device_name": "battery"},
        {"type": "profiled_load", "device_name": "load", "peak_power_kW": 4.0},
    ]}]
    assignments = _write_dataset(tmp_path, environment=ProfiledPassiveHEMS)
    dataset = assignments["path"]
    profiles_path = dataset / "profiled_load.csv"
    frame = pd.read_csv(profiles_path)
    frame["availability__unitless"] = [0.25, 0.5, 0.75, 1.0]
    frame.to_csv(profiles_path, index=False)
    verify_data_package(
        dataset,
        config=SimpleNamespace(environment=ProfiledPassiveHEMS, environment_options={}),
        print_fn=lambda _: None,
    )
    requirements = build_profile_requirements(agent_configs, ProfiledPassiveHEMS.device_specs)
    provider_options = dict(
        agent_configs=agent_configs,
        profile_assignments=assignments,
        episode_length=2,
        num_parallel_envs=1,
        test_fraction=0.5,
        data_storage="disk",
    )
    for expected_cache_hit in (False, True):
        with GrainEpisodeProvider(
            profile_requirements=requirements, **provider_options,
        ) as provider:
            assert provider.profile_cache_hit is expected_cache_hit
            original_cache_key = provider.cache_key
            statistics = provider.get_normalization_stats("train")
            np.testing.assert_allclose(statistics["net_demand_min"], [1.0])
            np.testing.assert_allclose(statistics["net_demand_max"], [2.0])
            # Numerical bounds cover held-out values, unlike fitted normalization.
            np.testing.assert_allclose(provider.passive_net_max_abs_by_agent, [4.0])
            env = ProfiledPassiveHEMS(
                agent_configs=agent_configs, hours=2, dt=1.0, episode_provider=provider,
            )
            initial_profiles = provider.get_episode(split="train", index=0).step(0)
            state, time_step = env.reset(jax.random.PRNGKey(0), initial_profiles)
            np.testing.assert_allclose(time_step.observations["home"][2], 0.0)
            next_profiles = provider.get_episode(split="train", index=0).step(1)
            _, next_time_step = env.step(
                jax.random.PRNGKey(1), state,
                {"home": jnp.zeros(1, dtype=jnp.float32)}, next_profiles,
            )
            np.testing.assert_allclose(
                next_time_step.observations["home"][2], 1.0 / 1.00001, rtol=1e-6,
            )

    # Changing only the declared contribution must not reuse stale cached bounds.
    for sign in (0.0, -1.0):
        changed_contribution = replace(
            requirements[1],
            net_demand_signal=None if sign == 0.0 else "availability",
            net_demand_sign=sign,
        )
        with GrainEpisodeProvider(
            profile_requirements=(requirements[0], changed_contribution),
            **provider_options,
        ) as provider:
            assert not provider.profile_cache_hit
            assert provider.cache_key != original_cache_key
            np.testing.assert_allclose(provider.passive_net_max_abs_by_agent, [abs(sign) * 4])
            statistics = provider.get_normalization_stats("train")
            np.testing.assert_allclose(statistics["net_demand_min"], [sign * 2])
            np.testing.assert_allclose(statistics["net_demand_max"], [sign])


def test_profile_interval_must_match_environment_dt(tmp_path: Path) -> None:
    agent_configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "profiled_load",
                    "device_name": "flexible_load",
                    "rated_power_kW": 4.0,
                }
            ],
        }
    ]
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(
            agent_configs,
            ProfiledLoadHEMS.device_specs,
        ),
        profile_assignments=_write_dataset(
            tmp_path,
            environment=ProfiledLoadHEMS,
        ),
        episode_length=2,
        num_parallel_envs=1,
        test_fraction=0.0,
        data_storage="memory",
    )
    try:
        with pytest.raises(ValueError, match="interval_seconds=3600.*dt=0.5 h"):
            ProfiledLoadHEMS(
                agent_configs=agent_configs,
                hours=1,
                dt=0.5,
                episode_provider=provider,
            )
    finally:
        provider.close()


def test_class_level_agent_schema_reaches_provider_state_and_observation(
    tmp_path: Path,
) -> None:
    """An additive agent signal needs only one schema and observation hook."""
    agent_configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "profiled_load",
                    "device_name": "flexible_load",
                    "rated_power_kW": 4.0,
                }
            ],
        }
    ]
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(
            agent_configs,
            CarbonAwareHEMS.device_specs,
            CarbonAwareHEMS.agent_spec,
        ),
        profile_assignments=_write_dataset(
            tmp_path,
            environment=CarbonAwareHEMS,
            include_carbon=True,
        ),
        episode_length=2,
        num_parallel_envs=1,
        test_fraction=0.0,
        data_storage="memory",
    )
    try:
        env = CarbonAwareHEMS(
            agent_configs=agent_configs,
            hours=2,
            dt=1.0,
            episode_provider=provider,
        )
        episode = provider.get_episode_profiles(0, split="train")
        episode_step = jax.tree.map(lambda values: values[:, 0], episode)
        state, time_step = env.reset(jax.random.PRNGKey(0), episode_step)

        assert provider.profile_plan.group("agent").signal_names == (
            "import_price",
            "export_price",
            "carbon_intensity",
        )
        carbon = state.profile_values["agent"]["carbon_intensity"]
        assert carbon.dtype == jnp.float32
        assert carbon.shape == (1,)
        expected_carbon = episode_step["agent"]["carbon_intensity"][0]
        np.testing.assert_allclose(carbon, [expected_carbon])
        np.testing.assert_allclose(
            time_step.observations["home"][-1],
            expected_carbon,
        )
    finally:
        provider.close()


@pytest.mark.parametrize("custom_only_catalog", [False, True])
def test_profiled_custom_control_is_visible_in_generic_rollout_plot(
    tmp_path: Path,
    monkeypatch,
    custom_only_catalog: bool,
) -> None:
    class CustomOnlyHEMS(AuxiliaryDemandHEMS):
        device_specs = tuple(
            spec for spec in AuxiliaryDemandHEMS.device_specs
            if spec.type_name == "profiled_load"
        )

    environment = CustomOnlyHEMS if custom_only_catalog else AuxiliaryDemandHEMS
    agent_configs = [
        {
            "agent_name": "home",
            "devices": [
                {
                    "type": "profiled_load",
                    "device_name": "flexible_load",
                    "rated_power_kW": 4.0,
                }
            ],
        }
    ]
    provider = GrainEpisodeProvider(
        agent_configs=agent_configs,
        profile_requirements=build_profile_requirements(
            agent_configs,
            environment.device_specs,
            environment.agent_spec,
        ),
        profile_assignments=_write_dataset(
            tmp_path,
            environment=AuxiliaryDemandHEMS,
        ),
        episode_length=2,
        num_parallel_envs=1,
        test_fraction=0.5,
        data_storage="memory",
    )
    try:
        env = environment(
            agent_configs=agent_configs,
            hours=2,
            dt=1.0,
            episode_provider=provider,
        )

        def full_action(time_step, state, key):
            del time_step, state
            return {"home": jnp.ones((1,), dtype=jnp.float32)}, key

        rollout = collect_rollout(
            env,
            full_action,
            jax.random.PRNGKey(0),
            episode_index=0,
        )
        device_net_load = rollout.telemetry["device_net_load_kW"]
        device_action_power = rollout.telemetry["device_action_power_kW"]
        assert device_net_load.dtype == np.float32
        assert device_net_load.shape == device_action_power.shape
        np.testing.assert_allclose(
            device_net_load,
            device_action_power + np.float32(0.5),
        )
        output_path = tmp_path / "profiled-load-rollout.png"
        monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
        plot_rollout(env, rollout, save_path=output_path)

        assert output_path.is_file()
        assert any(
            line.get_label() == "Actual Power"
            for axis in plt.gcf().axes
            for line in axis.lines
        )
        plt.close(plt.gcf())
    finally:
        provider.close()
