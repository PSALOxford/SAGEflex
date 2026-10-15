"""
Tests for DistNetEnv.

Covers config validation, device/agent initialisation, the reset/step interface,
observation shapes, and typed timestep and telemetry fields.
"""

from sageflex.envs.tools import device_execution

from dataclasses import replace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.data.profile_schema import ProfileRequirement, resolve_profile_plan
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.distnet_env import DistNetEnv, EnvironmentParameters
from sageflex.envs.tools.feeder import AUTO_CAPACITY_SCALERS
from sageflex.envs.tools.feeder import resolve_capacity_scale
from sageflex.envs.tools.transition import TelemetryField
from sageflex.envs.networks.profiles import distribution_profile_requirement
from sageflex.envs.types import TimeStep
from sageflex.viz.dispatch import plot_dispatch
from sageflex.viz.grid import animate_rollout_grid, build_network_trace
from sageflex.viz.rollouts import collect_rollout, plot_rollout

from sageflex.envs.tools.grid_runtime import aggregate_agent_metrics


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

OBS_DIM_PER_DEVICE = 8  # t, resource, net_demand, p_imp, p_exp, temp, urgency, voltage
DEFAULT_NETWORK_REQUIREMENTS = (distribution_profile_requirement("ieee13"),)


class _ArrayEpisodeProvider(BaseEpisodeProvider):
    """Compact in-memory provider used by environment unit tests."""

    def __init__(
        self,
        *,
        num_agents: int,
        num_devices: int,
        episode_length: int,
        num_parallel_envs: int,
        device_types: tuple[str, ...] | None = None,
        split_episode_count: int = 3,
    ) -> None:
        super().__init__()
        self.num_agents = num_agents
        self.num_devices = num_devices
        self.episode_length = episode_length
        self.num_parallel_envs = num_parallel_envs
        self.split_episode_count = split_episode_count
        self.passive_net_max_abs_by_agent = np.full(
            (num_agents,), num_devices, dtype=np.float32
        )
        self.tariff_max_abs_by_agent = np.ones(
            (num_agents,), dtype=np.float32
        )

        configured_types = device_types or ("battery",) * num_devices
        if len(configured_types) != num_devices:
            raise ValueError("device_types must contain one entry per device.")
        self.num_heat_pumps = configured_types.count("heat_pump")

        self.agent_layout = {
            "source_indices": np.arange(num_agents, dtype=np.int32),
            "source_ids": tuple(
                f"agent_{source_index}" for source_index in range(num_agents)
            ),
        }
        agent_shape = (num_parallel_envs, num_agents, episode_length)
        self._batch = {
            "agent": {
                "import_price": jnp.full(agent_shape, 0.2, dtype=jnp.float32),
                "export_price": jnp.full(agent_shape, 0.1, dtype=jnp.float32),
            }
        }
        self.device_layouts = {}
        for device_type in ("demand", "solar", "heat_pump"):
            device_indices = np.asarray(
                [
                    device_index
                    for device_index, configured_type in enumerate(configured_types)
                    if configured_type == device_type
                ],
                dtype=np.int32,
            )
            if device_indices.size == 0:
                continue

            num_sources = int(device_indices.size)
            # Batch leaves are float32 (B, P_type, T).
            shape = (num_parallel_envs, num_sources, episode_length)
            signal_name = {
                "demand": "demand",
                "solar": "solar",
                "heat_pump": "outdoor_temp",
            }[device_type]
            fill_value = 15.0 if device_type == "heat_pump" else 1.0
            type_batch = {
                signal_name: jnp.full(shape, fill_value, dtype=jnp.float32)
            }

            self._batch[device_type] = type_batch
            self.device_layouts[device_type] = {
                "device_indices": device_indices,
                "source_indices": np.arange(num_sources, dtype=np.int32),
                "profile_scales": np.ones(num_sources, dtype=np.float32),
                "source_ids": tuple(
                    f"{device_type}_{source_index}"
                    for source_index in range(num_sources)
                ),
            }

    def __iter__(self):
        return self

    def __next__(self):
        return self._batch

    def get_split_episode_count(self, split: str = "train") -> int:
        self._validate_split(split)
        return self.split_episode_count

    def get_episode_profiles(self, split_index: int, split: str = "test"):
        self._validate_split(split)
        if split_index < 0 or split_index >= self.split_episode_count:
            raise IndexError(split_index)
        return jax.tree.map(
            lambda values: np.asarray(values[0], dtype=np.float32),
            self._batch,
        )

    def get_normalization_stats(self, split: str | None = None):
        del split
        agent_zeros = jnp.zeros((self.num_agents,), dtype=jnp.float32)
        agent_ones = jnp.ones((self.num_agents,), dtype=jnp.float32)
        outdoor_zeros = jnp.zeros((self.num_heat_pumps,), dtype=jnp.float32)
        outdoor_ones = jnp.ones((self.num_heat_pumps,), dtype=jnp.float32)
        return {
            "import_price_min": agent_zeros,
            "import_price_max": agent_ones,
            "export_price_min": agent_zeros,
            "export_price_max": agent_ones,
            "net_demand_min": agent_zeros,
            "net_demand_max": agent_ones,
            "outdoor_temp_min": outdoor_zeros,
            "outdoor_temp_max": outdoor_ones,
        }


class _TrackingNormalizationProvider(_ArrayEpisodeProvider):
    """Return visibly different train/test extrema and record the requested split."""

    def __init__(self) -> None:
        super().__init__(
            num_agents=1,
            num_devices=1,
            episode_length=24,
            num_parallel_envs=1,
        )
        self.agent_signature = ("home_0",)
        self.device_signature = (
            ("home_0", "battery_main", "battery", 1.0),
        )
        profile_requirements = (
            *build_profile_requirements(
                [
                    {
                        "agent_name": "home_0",
                        "devices": [
                            {"type": "battery", "device_name": "battery_main"}
                        ],
                    }
                ]
            ),
            *DEFAULT_NETWORK_REQUIREMENTS,
        )
        source_ids = {"agent": self.agent_layout["source_ids"]}
        for requirement in DEFAULT_NETWORK_REQUIREMENTS:
            group_name = requirement.schema.group
            num_sources = len(requirement.targets)
            source_ids[group_name] = tuple(
                f"{group_name}_{index}" for index in range(num_sources)
            )
            self._batch[group_name] = {
                signal.name: jnp.ones(
                    (1, num_sources, self.episode_length), dtype=jnp.float32
                )
                for signal in requirement.schema.signals
            }
        self.profile_plan = resolve_profile_plan(
            profile_requirements,
            source_ids_by_group=source_ids,
            assignment_by_group={
                requirement.schema.group: "unique"
                for requirement in profile_requirements
            },
            assignment_seed=0,
        )
        self.normalization_splits: list[str | None] = []

    def get_normalization_stats(self, split: str | None = None):
        self.normalization_splits.append(split)
        lower = 0.0 if split == "train" else 10.0
        upper = 1.0 if split == "train" else 20.0
        minima = jnp.full((1,), lower, dtype=jnp.float32)
        maxima = jnp.full((1,), upper, dtype=jnp.float32)
        outdoor = jnp.empty((0,), dtype=jnp.float32)
        return {
            "import_price_min": minima,
            "import_price_max": maxima,
            "export_price_min": minima,
            "export_price_max": maxima,
            "net_demand_min": minima,
            "net_demand_max": maxima,
            "outdoor_temp_min": outdoor,
            "outdoor_temp_max": outdoor,
        }


def _provider(
    num_agents: int,
    num_devices: int,
    episode_length: int = 24,
    num_parallel_envs: int = 1,
    device_types: tuple[str, ...] | None = None,
    split_episode_count: int = 3,
) -> BaseEpisodeProvider:
    return _ArrayEpisodeProvider(
        num_agents=num_agents,
        num_devices=num_devices,
        episode_length=episode_length,
        num_parallel_envs=num_parallel_envs,
        device_types=device_types,
        split_episode_count=split_episode_count,
    )


def _provider_for(
    agent_configs: list[dict],
    episode_length: int = 24,
    num_parallel_envs: int = 1,
    split_episode_count: int = 3,
    network_requirements: tuple[
        ProfileRequirement, ...
    ] = DEFAULT_NETWORK_REQUIREMENTS,
) -> BaseEpisodeProvider:
    flat_devices = [
        (str(agent["agent_name"]), device)
        for agent in agent_configs
        for device in agent["devices"]
    ]
    provider = _provider(
        num_agents=len(agent_configs),
        num_devices=len(flat_devices),
        episode_length=episode_length,
        num_parallel_envs=num_parallel_envs,
        device_types=tuple(str(device["type"]) for _, device in flat_devices),
        split_episode_count=split_episode_count,
    )
    provider.agent_signature = tuple(
        str(agent["agent_name"]) for agent in agent_configs
    )
    provider.device_signature = tuple(
        (
            agent_name,
            str(device["device_name"]),
            str(device["type"]),
            float(device.get("peak_power_kW", 1.0)),
        )
        for agent_name, device in flat_devices
    )
    for device_type, layout in provider.device_layouts.items():
        layout["profile_scales"] = np.asarray(
            [
                float(device.get("peak_power_kW", 1.0))
                for _, device in flat_devices
                if device["type"] == device_type
            ],
            dtype=np.float32,
        )
    requirements = (
        *build_profile_requirements(agent_configs),
        *network_requirements,
    )
    source_ids = {"agent": provider.agent_layout["source_ids"]}
    source_ids.update(
        {
            group_name: layout["source_ids"]
            for group_name, layout in provider.device_layouts.items()
        }
    )
    for requirement in network_requirements:
        group_name = requirement.schema.group
        num_sources = len(requirement.targets)
        source_ids[group_name] = tuple(
            f"{group_name}_{index}" for index in range(num_sources)
        )
        provider._batch[group_name] = {
            signal.name: jnp.ones(
                (num_parallel_envs, num_sources, episode_length),
                dtype=jnp.float32,
            )
            for signal in requirement.schema.signals
        }
    provider.profile_plan = resolve_profile_plan(
        requirements,
        source_ids_by_group=source_ids,
        assignment_by_group={
            requirement.schema.group: "unique" for requirement in requirements
        },
        assignment_seed=0,
    )
    return provider


def _params(capacity_scale: float = 1.0) -> EnvironmentParameters:
    return EnvironmentParameters(capacity_scale=capacity_scale)


def _episode_step(
    provider: _ArrayEpisodeProvider,
    time_index: int,
    batch_index: int = 0,
) -> dict[str, dict[str, jax.Array]]:
    """Select one compact float32 ``(P_type,)`` step from the fake batch."""
    return {
        device_type: {
            signal_name: values[batch_index, :, time_index]
            for signal_name, values in type_batch.items()
        }
        for device_type, type_batch in provider._batch.items()
    }


def _reset_env(
    env: DistNetEnv,
    key: jax.Array,
) -> tuple[object, TimeStep]:
    return env.reset(key, _episode_step(env.episode_provider, 0))


def _step(
    env: DistNetEnv,
    key: jax.Array,
    state,
    actions: dict[str, jax.Array],
):
    # The terminal transition repeats the last valid data step explicitly.
    next_time_index = min(int(state.t) + 1, env.episode_length - 1)
    return env.step(
        key,
        state,
        actions,
        _episode_step(env.episode_provider, next_time_index),
    )


def _replace_profile_values(state, **group_updates):
    """Replace exact-size profile leaves without rebuilding the frozen tree."""
    profile_values = state.profile_values
    for group_name, signal_updates in group_updates.items():
        profile_values = profile_values.copy(
            {
                group_name: profile_values[group_name].copy(
                    {
                        signal_name: jnp.asarray(values, dtype=jnp.float32)
                        for signal_name, values in signal_updates.items()
                    }
                )
            }
        )
    return state.replace(profile_values=profile_values)


def _battery_cfg(
    capacity: float = 10.0,
    end_soc_target: float = 5.0,
    max_power: float = 5.0,
    device_name: str = "battery_main",
) -> dict:
    return {
        "type": "battery",
        "device_name": device_name,
        "capacity": capacity,
        "end_soc_target": end_soc_target,
        "max_power": max_power,
    }


def _hp_cfg(theta_r: float = 21.0, p_rated: float = 4.0) -> dict:
    return {
        "type": "heat_pump",
        "device_name": "heat_pump_main",
        "theta_r": theta_r,
        "p_rated": p_rated,
    }


def _demand_cfg(
    device_name: str = "demand_main",
    peak_power_kW: float = 4.0,
) -> dict:
    return {
        "type": "demand",
        "device_name": device_name,
        "peak_power_kW": peak_power_kW,
    }


def _solar_cfg(
    device_name: str = "solar_main",
    peak_power_kW: float = 3.0,
) -> dict:
    return {
        "type": "solar",
        "device_name": device_name,
        "peak_power_kW": peak_power_kW,
    }


def _single_agent_env(n_batteries: int = 1, **kwargs) -> DistNetEnv:
    """Minimal single-agent env with n_batteries batteries."""
    configs = [
        {
            "agent_name": "home_0",
            "devices": [
                _battery_cfg(device_name=f"battery_{index}")
                for index in range(n_batteries)
            ],
        }
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(
            configs,
            network_requirements=getattr(
                kwargs.get("network"),
                "profile_requirements",
                DEFAULT_NETWORK_REQUIREMENTS,
            ),
        ),
        **kwargs,
    )
    return env


def _two_agent_battery_env() -> DistNetEnv:
    configs = [
        {"agent_name": "home_0", "devices": [_battery_cfg(capacity=10.0)]},
        {"agent_name": "home_1", "devices": [_battery_cfg(capacity=8.0)]},
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    return env


def _sum_agent_raw_cost(time_step: TimeStep) -> float:
    return float(np.sum(np.asarray(time_step.costs.raw_agent)))


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------


def test_missing_agent_configs_raises():
    """DistNetEnv must receive explicit agent_configs."""
    with pytest.raises(ValueError, match="agent_configs"):
        DistNetEnv(
            agent_configs=None,
            dt=1.0,
            environment_parameters=_params(),
            episode_provider=_provider(num_agents=1, num_devices=1),
        )


def test_missing_devices_key_raises():
    """Each agent config must have a 'devices' key."""
    with pytest.raises(ValueError, match="devices"):
        DistNetEnv(
            agent_configs=[{"agent_name": "home_0", "battery": _battery_cfg()}],
            dt=1.0,
            environment_parameters=_params(),
            episode_provider=_provider(num_agents=1, num_devices=1),
        )


def test_empty_devices_list_raises():
    """An agent config with an empty devices list must be rejected."""
    with pytest.raises(ValueError, match="non-empty list"):
        DistNetEnv(
            agent_configs=[{"agent_name": "home_0", "devices": []}],
            dt=1.0,
            environment_parameters=_params(),
            episode_provider=_provider(num_agents=1, num_devices=1),
        )


def test_unsupported_device_type_raises():
    """An unknown device type must be rejected."""
    with pytest.raises(ValueError, match="unsupported"):
        DistNetEnv(
            agent_configs=[
                {"agent_name": "home_0", "devices": [{"type": "dishwasher"}]}
            ],
            dt=1.0,
            environment_parameters=_params(),
            episode_provider=_provider(num_agents=1, num_devices=1),
        )


def test_duplicate_agent_name_raises():
    """Duplicate agent names in agent_configs must be rejected."""
    configs = [
        {"agent_name": "home_0", "devices": [_battery_cfg()]},
        {"agent_name": "home_0", "devices": [_battery_cfg()]},
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        DistNetEnv(
            agent_configs=configs,
            dt=1.0,
            environment_parameters=_params(),
            episode_provider=_provider(num_agents=2, num_devices=2),
        )


@pytest.mark.parametrize(
    ("signature_name", "expected_message"),
    [
        ("agent", "agent structure"),
        ("device", "device structure"),
    ],
)
def test_provider_structure_must_match_agent_configs(
    signature_name: str,
    expected_message: str,
):
    configs = [
        {
            "agent_name": "home_0",
            "devices": [_battery_cfg(), _demand_cfg()],
        }
    ]
    provider = _provider_for(configs)
    if signature_name == "agent":
        provider.agent_signature = ("other_home",)
    else:
        provider.device_signature = (
            ("home_0", "demand_main", "demand", 4.0),
            ("home_0", "battery_main", "battery", 1.0),
        )

    with pytest.raises(ValueError, match=expected_message):
        DistNetEnv(
            agent_configs=configs,
            dt=1.0,
            environment_parameters=_params(),
            episode_provider=provider,
        )


def test_provider_passive_peak_must_match_agent_configs():
    """Provider normalization and environment scaling must use the same peak."""
    configs = [
        {
            "agent_name": "home_0",
            "devices": [_battery_cfg(), _demand_cfg(peak_power_kW=4.0)],
        }
    ]
    provider = _provider_for(configs)
    provider.device_signature = (
        ("home_0", "battery_main", "battery", 1.0),
        ("home_0", "demand_main", "demand", 5.0),
    )

    with pytest.raises(ValueError, match="device structure"):
        DistNetEnv(
            agent_configs=configs,
            dt=1.0,
            environment_parameters=_params(),
            episode_provider=provider,
        )


# ---------------------------------------------------------------------------
# resolve_capacity_scale
# ---------------------------------------------------------------------------


def test_explicit_capacity_scale_unchanged():
    """An explicit feeder scale must remain unchanged."""
    params = EnvironmentParameters(capacity_scale=42.0)
    resolved = resolve_capacity_scale(params, "ieee13", 10)
    assert float(resolved.capacity_scale) == pytest.approx(42.0)


def test_auto_capacity_scale_resolved_for_ieee13():
    """Automatic feeder scaling is resolved before device construction."""
    params = EnvironmentParameters(capacity_scale=None)
    configs = [
        {"agent_name": "home_0", "devices": [_battery_cfg()]},
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=params,
        episode_provider=_provider_for(configs),
    )
    resolved = env.environment_parameters
    expected = AUTO_CAPACITY_SCALERS[
        ("ieee13", round(float(params.v_min), 2), "default")
    ]
    assert float(resolved.capacity_scale) == pytest.approx(float(expected))


def test_unknown_network_raises():
    """An unrecognised network name with capacity_scale=None must raise."""
    params = EnvironmentParameters(capacity_scale=None)
    with pytest.raises(ValueError, match="capacity_scale"):
        resolve_capacity_scale(params, "nonexistent_net", 5)


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------


def test_agent_and_device_counts_single_agent():
    """Single-agent env should expose one agent and one device."""
    env = _single_agent_env()
    assert env.num_agents == 1
    assert env.num_devices == 1
    assert env.agents == ["home_0"]


def test_two_agent_env_counts():
    """Two-agent env should correctly reflect both agents and devices."""
    env = _two_agent_battery_env()
    assert env.num_agents == 2
    assert env.num_devices == 2
    assert set(env.agents) == {"home_0", "home_1"}


@pytest.mark.parametrize("feeder_base_load_scale", [0.2, 10.0])
def test_distnet_valid_rollout_plot_and_animation_use_network(
    tmp_path,
    monkeypatch,
    feeder_base_load_scale,
):
    """All views distinguish converged physics from failed solver iterates."""
    configs = [
        {
            "agent_name": "home_0",
            "devices": [_battery_cfg(device_name="battery_main")],
        }
    ]
    env = DistNetEnv(
        agent_configs=configs,
        hours=2,
        dt=1.0,
        environment_parameters=EnvironmentParameters(
            capacity_scale=1.0, feeder_base_load_scale=feeder_base_load_scale,
        ),
        episode_provider=_provider_for(configs, episode_length=2),
    )

    def zero_action(time_step, state, key):
        del time_step, state
        return {"home_0": jnp.zeros((1,), dtype=jnp.float32)}, key

    rollout = collect_rollout(
        env,
        zero_action,
        jax.random.PRNGKey(0),
        episode_index=0,
        include_grid_telemetry=True,
    )
    converged = feeder_base_load_scale == 0.2
    assert np.all(rollout.telemetry["network_solver_converged"] == converged)
    trace = build_network_trace(env, rollout)
    if converged:
        # Opposing phase deviations must not cancel in a bus's display colour.
        feeder = env.network.feeder
        phase_indices = np.asarray(feeder.energised_phase_indices)
        phase_start = next(
            start for start in range(0, len(feeder.base_sl), 3)
            if all(index in phase_indices for index in range(start, start + 3))
        )
        voltages = rollout.telemetry["distribution_bus_voltage_pu"].copy()
        voltages[0, phase_start:phase_start + 3] = [
            feeder.v_min - 0.03, 1.0, feeder.v_max + 0.01,
        ]
        voltages[1, phase_start:phase_start + 3] = [1.01, 1.02, 0.97]
        display_rollout = replace(rollout, telemetry={
            **rollout.telemetry, "distribution_bus_voltage_pu": voltages,
        })
        display_trace = build_network_trace(env, display_rollout)
        np.testing.assert_allclose(
            display_trace.bus_voltages[:, phase_start // 3 + 1],
            [feeder.v_min - 0.03, 0.97],
        )
    if not converged:
        assert np.isfinite(rollout.telemetry["distribution_bus_voltage_pu"]).all()
        assert np.isnan(trace.bus_voltages).all()
        assert np.isnan(trace.line_currents).all()
    output_path = tmp_path / "distnet-rollout.png"
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    plot_rollout(env, rollout, save_path=output_path)
    figure = plt.gcf()
    if not converged:
        assert any("did not converge" in text.get_text() for text in figure.texts)
        phase_axes = [axis for axis in figure.axes if axis.get_ylabel().startswith("Phase")]
        assert len(phase_axes) == 3
        for axis in phase_axes:
            voltage_range = next(line for line in axis.lines if line.get_marker() == "o")
            assert np.isnan(voltage_range.get_ydata()).all()
    plt.close(figure)

    recorded_power = rollout.telemetry["substation_power_kW"].copy()
    with patch("sageflex.viz.dispatch.plt.close", wraps=plt.close) as close:
        plot_dispatch(
            env, rollout, save_path=tmp_path / "dispatch.png", title="IEEE13 dispatch",
        )
    dispatch_figure = close.call_args.args[0]
    power_curves = {
        curve.get_label(): curve.get_data().values
        for curve in dispatch_figure.axes[0].patches
    }
    for label in ("grid import", "network demand and losses"):
        assert np.all(np.isfinite(power_curves[label]) == converged)
    for curve in dispatch_figure.axes[0].patches:
        # A missing measurement or episode boundary must not look like a
        # physical jump down to zero caused by a histogram's closing baseline.
        assert curve.get_data().baseline is None
    np.testing.assert_array_equal(rollout.telemetry["substation_power_kW"], recorded_power)
    if not converged:
        assert any("did not converge" in text.get_text() for text in dispatch_figure.texts)
    voltage_axis = next(
        axis for axis in dispatch_figure.axes
        if axis.get_title() == "Distribution voltage (all phases)"
    )
    # A surviving point next to a failed solve must not disappear as a line
    # segment of length zero, even when the full episode has multiple steps.
    for line in voltage_axis.lines[:2]:
        assert line.get_marker() == "o"

    animation = animate_rollout_grid(
        env,
        rollout,
        save_path=tmp_path / "distnet-rollout.gif",
        show=False,
    )
    animation._func(0)
    if not converged:
        assert any("did not converge" in text.get_text() for text in animation._fig.texts)
    animation._draw_was_started = True
    plt.close(animation._fig)

    assert output_path.is_file()
    assert output_path.stat().st_size > 0


def test_grid_telemetry_is_explicit_for_custom_transition_contexts():
    """Ordinary rollouts support opaque context; grid capture fails clearly."""

    class CustomTelemetryDistNet(DistNetEnv):
        def step_env(self, key, state, actions, next_episode_step, **kwargs):
            standard = super().step_env(
                key, state, actions, next_episode_step, **kwargs
            )
            return standard._replace(
                telemetry_context={"step": standard.next_state.t}
            )

        def telemetry_schema(self):
            return (TelemetryField("custom_step", (), "step"),)

        def telemetry(self, transition_output):
            return {
                "custom_step": jnp.asarray(
                    transition_output.telemetry_context["step"],
                    dtype=jnp.float32,
                )
            }
    configs = [
        {
            "agent_name": "home_0",
            "devices": [_battery_cfg(device_name="battery_main")],
        }
    ]
    env = CustomTelemetryDistNet(
        agent_configs=configs,
        hours=2,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs, episode_length=2),
    )

    def zero_action(_time_step, _state, key):
        return {"home_0": jnp.zeros((1,), dtype=jnp.float32)}, key

    rollout = collect_rollout(
        env,
        zero_action,
        jax.random.PRNGKey(0),
        num_steps=1,
        jit=False,
    )
    np.testing.assert_array_equal(rollout.telemetry["custom_step"], [1.0])

    with pytest.raises(TypeError, match="standard transition context"):
        collect_rollout(
            env,
            zero_action,
            jax.random.PRNGKey(0),
            num_steps=1,
            jit=False,
            include_grid_telemetry=True,
        )


def test_action_space_scalar_for_single_device_agent():
    """An agent owning one device gets a 1-D action space."""
    env = _two_agent_battery_env()
    for agent in env.agents:
        assert env.action_space(agent).shape == (1,)


def test_action_space_matches_device_count_for_multi_device_agent():
    """An agent owning two devices gets a 2-D action space."""
    configs = [
        {
            "agent_name": "prosumer",
            "devices": [
                _battery_cfg(),
                _battery_cfg(capacity=6.0, device_name="battery_aux"),
            ],
        },
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    assert env.num_agents == 1
    assert env.num_devices == 2
    assert env.action_space("prosumer").shape == (2,)


def test_passive_blocks_do_not_expand_policy_spaces():
    """Demand and solar occupy physical rows but not policy rows."""
    configs = [
        {
            "agent_name": "prosumer",
            "devices": [_battery_cfg(), _demand_cfg(), _solar_cfg()],
        }
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )

    state, time_step = _reset_env(env, jax.random.PRNGKey(0))
    action_components = device_execution.agent_actions_to_control_components(env,
        {"prosumer": jnp.asarray([0.75], dtype=jnp.float32)}
    )

    assert env.action_space("prosumer").shape == (1,)
    assert time_step.observations["prosumer"].shape == (OBS_DIM_PER_DEVICE,)
    assert state.profile_values["demand"]["demand"].shape == (1,)
    assert state.profile_values["solar"]["solar"].shape == (1,)
    assert state.profile_values["agent"]["import_price"].shape == (1,)
    assert state.profile_values["agent"]["export_price"].shape == (1,)
    np.testing.assert_array_equal(
        np.asarray(action_components),
        np.asarray([0.75], dtype=np.float32),
    )


def test_non_controllable_step_initializes_passive_device_buffer():
    """Passive power is explicit before controllable batches update the buffer."""
    configs = [
        {
            "agent_name": "prosumer",
            "devices": [_battery_cfg(), _demand_cfg(), _solar_cfg()],
        }
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = _replace_profile_values(
        state,
        demand={"demand": [2.0]},
        solar={"solar": [1.0]},
    )

    passive_buffers = device_execution.run_non_controllable_blocks(env, state)
    np.testing.assert_array_equal(
        np.asarray(passive_buffers.net_load_contributions),
        np.asarray([0.0, 2.0, -1.0], dtype=np.float32),
    )

    action_components = device_execution.agent_actions_to_control_components(env,
        {"prosumer": jnp.asarray([0.0], dtype=jnp.float32)}
    )
    device_step = device_execution.run_controllable_blocks(env,
        state,
        action_components,
        passive_buffers,
    )
    np.testing.assert_array_equal(
        np.asarray(device_step.buffers.net_load_contributions),
        np.asarray([0.0, 2.0, -1.0], dtype=np.float32),
    )


def test_mixed_device_types_counted_correctly():
    """Battery + heat-pump config should give correct device counts and action dims."""
    configs = [
        {
            "agent_name": "home_0",
            "devices": [
                _battery_cfg(),
                _battery_cfg(capacity=6.0, device_name="battery_aux"),
            ],
        },
        {"agent_name": "home_1", "devices": [_hp_cfg()]},
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    assert env.num_agents == 2
    assert env.num_devices == 3
    assert env.action_space("home_0").shape == (2,)
    assert env.action_space("home_1").shape == (1,)


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


def test_reset_obs_keys_match_agents():
    """reset() must return observations keyed by agent names."""
    env = _two_agent_battery_env()
    _, time_step = _reset_env(env, jax.random.PRNGKey(0))
    assert set(time_step.observations) == set(env.agents)


def test_reset_requires_explicit_episode_step():
    configs = [{"agent_name": "home_0", "devices": [_battery_cfg()]}]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    with pytest.raises(TypeError, match="episode_step"):
        env.reset(jax.random.PRNGKey(0))


def test_reset_obs_shape_single_device_agent():
    """Each agent observation should be OBS_DIM_PER_DEVICE wide for a single-device agent."""
    env = _two_agent_battery_env()
    _, time_step = _reset_env(env, jax.random.PRNGKey(0))
    for agent in env.agents:
        assert time_step.observations[agent].shape == (
            OBS_DIM_PER_DEVICE,
        ), f"shape mismatch for {agent}"


def test_reset_obs_shape_multi_device_agent():
    """A two-device agent should get an observation of length 2 * OBS_DIM_PER_DEVICE."""
    configs = [
        {
            "agent_name": "prosumer",
            "devices": [
                _battery_cfg(),
                _battery_cfg(capacity=6.0, device_name="battery_aux"),
            ],
        },
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    _, time_step = _reset_env(env, jax.random.PRNGKey(0))
    assert time_step.observations["prosumer"].shape == (
        2 * OBS_DIM_PER_DEVICE,
    )


def test_reset_state_shapes():
    """State arrays should have length equal to num_devices."""
    env = _two_agent_battery_env()
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    assert state.soc.shape == (env.num_devices,)
    assert state.indoor_temp.shape == (env.num_devices,)
    assert int(state.t) == 0
    assert env.split_episode_count == env.episode_provider.split_episode_count

    state_fields = set(state.__dataclass_fields__)
    assert "episode_batch_idx" not in state_fields
    assert not any(field_name.endswith("_ts") for field_name in state_fields)
    assert "step_count" not in state_fields
    assert "episode_length" not in state_fields
    assert "voltage_penalty_coeff" not in state_fields


def test_test_environment_uses_training_normalization_stats():
    """Held-out episodes must use the transform fitted on the training split."""
    provider = _TrackingNormalizationProvider()
    env = DistNetEnv(
        agent_configs=[{"agent_name": "home_0", "devices": [_battery_cfg()]}],
        dt=1.0,
        data_split="test",
        environment_parameters=_params(),
        episode_provider=provider,
    )

    assert provider.normalization_splits == ["train"]
    np.testing.assert_array_equal(
        np.asarray(env.import_price_min),
        np.asarray([0.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(env.import_price_max),
        np.asarray([1.0], dtype=np.float32),
    )


def test_compact_steps_map_interleaved_profiles_to_current_state():
    """Static layouts gather compact sources into sparse device-order state."""
    configs = [
        {
            "agent_name": "hp_home_0",
            "devices": [_hp_cfg(), _demand_cfg()],
        },
        {
            "agent_name": "battery_home",
            "devices": [_battery_cfg(), _solar_cfg()],
        },
        {
            "agent_name": "hp_home_1",
            "devices": [
                {**_hp_cfg(), "device_name": "heat_pump_aux"},
                _demand_cfg(peak_power_kW=5.0),
            ],
        },
        {
            "agent_name": "gen_home",
            "devices": [
                {
                    "type": "gen",
                    "device_name": "gen_main",
                    "p_min": 0.0,
                    "p_max": 4.0,
                },
                _solar_cfg(peak_power_kW=2.0),
            ],
        },
    ]
    provider = _provider_for(configs)
    provider.device_layouts["heat_pump"]["source_indices"] = np.asarray(
        [1, 0], dtype=np.int32
    )
    provider.device_layouts["demand"]["source_indices"] = np.asarray(
        [1, 0], dtype=np.int32
    )
    provider.device_layouts["solar"]["source_indices"] = np.asarray(
        [1, 0], dtype=np.int32
    )
    provider.agent_layout["source_indices"] = np.asarray(
        [3, 2, 1, 0], dtype=np.int32
    )
    provider.profile_plan = replace(
        provider.profile_plan,
        groups=tuple(
            replace(
                group,
                source_rows=np.arange(
                    len(group.requirement.targets) - 1,
                    -1,
                    -1,
                    dtype=np.int32,
                ),
            )
            for group in provider.profile_plan.groups
        ),
    )
    provider._batch["agent"]["import_price"] = provider._batch["agent"][
        "import_price"
    ].at[0, :, 0].set(jnp.asarray([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32))
    provider._batch["agent"]["import_price"] = provider._batch["agent"][
        "import_price"
    ].at[0, :, 1].set(jnp.asarray([0.5, 0.6, 0.7, 0.8], dtype=jnp.float32))
    provider._batch["demand"]["demand"] = provider._batch["demand"][
        "demand"
    ].at[0, :, 0].set(jnp.asarray([0.1, 0.2], dtype=jnp.float32))
    provider._batch["demand"]["demand"] = provider._batch["demand"][
        "demand"
    ].at[0, :, 1].set(jnp.asarray([0.11, 0.21], dtype=jnp.float32))
    provider._batch["solar"]["solar"] = provider._batch["solar"]["solar"].at[
        0, :, 0
    ].set(jnp.asarray([0.3, 0.4], dtype=jnp.float32))
    provider._batch["solar"]["solar"] = provider._batch["solar"]["solar"].at[
        0, :, 1
    ].set(jnp.asarray([0.5, 0.6], dtype=jnp.float32))
    provider._batch["heat_pump"]["outdoor_temp"] = provider._batch["heat_pump"][
        "outdoor_temp"
    ].at[0, :, 0].set(jnp.asarray([6.0, 16.0], dtype=jnp.float32))
    provider._batch["heat_pump"]["outdoor_temp"] = provider._batch["heat_pump"][
        "outdoor_temp"
    ].at[0, :, 1].set(jnp.asarray([7.0, 17.0], dtype=jnp.float32))
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=provider,
    )
    state, _ = env.reset(jax.random.PRNGKey(0), _episode_step(provider, 0))
    np.testing.assert_allclose(
        np.asarray(state.profile_values["demand"]["demand"]),
        np.asarray([0.8, 0.5], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(state.profile_values["solar"]["solar"]),
        np.asarray([1.2, 0.6], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(state.profile_values["heat_pump"]["outdoor_temp"]),
        np.asarray([16.0, 6.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(state.profile_values["agent"]["import_price"]),
        np.asarray([0.4, 0.3, 0.2, 0.1], dtype=np.float32),
    )

    actions = {
        agent_name: jnp.zeros(env.action_space(agent_name).shape, dtype=jnp.float32)
        for agent_name in env.agents
    }
    next_state, _ = env.step(
        jax.random.PRNGKey(1),
        state,
        actions,
        _episode_step(provider, 1),
    )
    np.testing.assert_allclose(
        np.asarray(next_state.profile_values["demand"]["demand"]),
        np.asarray([0.84, 0.55], dtype=np.float32),
    )
    np.testing.assert_allclose(
        np.asarray(next_state.profile_values["solar"]["solar"]),
        np.asarray([1.8, 1.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(next_state.profile_values["heat_pump"]["outdoor_temp"]),
        np.asarray([17.0, 7.0], dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(next_state.profile_values["agent"]["import_price"]),
        np.asarray([0.8, 0.7, 0.6, 0.5], dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Step
# ---------------------------------------------------------------------------


def test_step_increments_time():
    """step must increment state.t by 1."""
    env = _two_agent_battery_env()
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(0)) for a in env.agents}
    next_state, _ = _step(
        env, jax.random.PRNGKey(0), state, actions
    )
    assert int(next_state.t) == 1


def test_step_done_at_episode_end():
    """Done flag should become True exactly when t reaches episode_length."""
    configs = [{"agent_name": "home_0", "devices": [_battery_cfg()]}]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(0)) for a in env.agents}

    for _ in range(env.episode_length - 1):
        state, time_step = _step(
            env, jax.random.PRNGKey(0), state, actions
        )
    assert not bool(time_step.truncated)

    _, time_step = _step(env, jax.random.PRNGKey(0), state, actions)
    assert bool(time_step.truncated)
    assert not bool(time_step.terminated)
    assert float(time_step.discount) == 0.0


def test_step_returns_finite_typed_metrics():
    """step returns finite costs and constraint values with fixed names."""
    env = _two_agent_battery_env()
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(7)) for a in env.agents}
    _, time_step = _step(env, jax.random.PRNGKey(0), state, actions)
    assert np.isfinite(np.asarray(time_step.costs.normalised_agent)).all()
    assert np.isfinite(np.asarray(time_step.costs.raw_agent)).all()
    assert set(time_step.constraints.normalised_global_violations) == {
        "voltage",
    }


def test_distribution_voltage_outputs_preserve_pre_margin_equations():
    """Signed margins leave the established feeder outputs unchanged."""
    env = _two_agent_battery_env()
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {
        agent: jnp.ones(env.action_space(agent).shape, dtype=jnp.float32)
        for agent in env.agents
    }
    device_step = env.device_step(state, actions)
    device_power_kW = device_step.buffers.net_load_contributions
    meter_p_kW = env.mapping.sum_device_values_to_agents(device_power_kW)
    meter_q_kVAr = env.mapping.sum_device_values_to_agents(
        env.device_q_over_p * device_power_kW
    )
    result = env.network.step(
        state.network_state, meter_p_kW, meter_q_kVAr
    )
    metrics = aggregate_agent_metrics(env, state, device_step.buffers)
    output = env.constraints(state, actions, device_step, metrics, result, state)
    network = env.network.feeder
    voltage = result.measurements.bus_voltage_pu[
        network.energised_phase_indices
    ]
    legacy_raw = (
        jnp.max(jax.nn.relu(network.v_min - voltage))
        + jnp.max(jax.nn.relu(voltage - network.v_max))
    ).astype(jnp.float32)
    legacy_normalised = (
        legacy_raw
        / ((network.v_max - network.v_min) / 2 * network.episode_length)
    ).astype(jnp.float32)
    np.testing.assert_allclose(output.raw_global_violations["voltage_pu"], legacy_raw)
    np.testing.assert_allclose(
        output.normalised_global_violations["voltage"], legacy_normalised
    )
    np.testing.assert_allclose(
        jax.nn.relu(output.raw_global_margins["voltage_pu"]), legacy_raw
    )
    np.testing.assert_allclose(
        jax.nn.relu(output.normalised_global_margins["voltage"]),
        legacy_normalised,
    )

    next_state, time_step = _step(
        env,
        jax.random.PRNGKey(1),
        state,
        actions,
    )
    np.testing.assert_allclose(
        time_step.constraints.raw_global_violations["voltage_pu"],
        legacy_raw,
    )
    np.testing.assert_allclose(
        time_step.constraints.normalised_global_violations["voltage"],
        legacy_normalised,
    )
    np.testing.assert_allclose(
        next_state.substation_power, result.substation_p_kW
    )


def test_step_rewards_are_authoritative_normalised_cost_objective():
    """Each agent receives the default negative normalised-cost reward."""
    env = _two_agent_battery_env()
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(0)) for a in env.agents}
    _, time_step = _step(
        env, jax.random.PRNGKey(0), state, actions
    )

    assert set(time_step.rewards) == set(env.agents)
    normalised_costs = time_step.costs.normalised_agent
    for agent_index, agent in enumerate(env.agents):
        reward = time_step.rewards[agent]
        assert reward.shape == ()
        assert reward.dtype == jnp.float32
        np.testing.assert_allclose(
            reward,
            -normalised_costs[agent_index] / 1000.0,
            rtol=1e-6,
        )


def test_step_obs_keys_match_agents():
    """Observations returned by step should be keyed by agent names."""
    env = _two_agent_battery_env()
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    actions = {a: env.action_space(a).sample(jax.random.PRNGKey(0)) for a in env.agents}
    _, time_step = _step(env, jax.random.PRNGKey(0), state, actions)
    assert set(time_step.observations) == set(env.agents)


# ---------------------------------------------------------------------------
# Environment evolution under actions (physics tests)
#
# Env layout (module-scoped to avoid repeated JAX compilation):
#   home_0: battery (0), heat pump (1), demand (2), solar (3) → action shape (2,)
#   home_1: battery (4), demand (5), solar (6)                 → action shape (1,)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mixed_home_env() -> DistNetEnv:
    """Two-agent env with mixed devices, created once per module to share JIT cache."""
    configs = [
        {
            "agent_name": "home_0",
            "devices": [
                _battery_cfg(capacity=10.0, max_power=5.0),
                _hp_cfg(theta_r=21.0, p_rated=4.0),
                _demand_cfg(),
                _solar_cfg(),
            ],
        },
        {
            "agent_name": "home_1",
            "devices": [
                _battery_cfg(capacity=8.0, max_power=4.0),
                _demand_cfg(),
                _solar_cfg(),
            ],
        },
    ]
    env = DistNetEnv(
        agent_configs=configs,
        dt=1.0,
        environment_parameters=_params(),
        episode_provider=_provider_for(configs),
    )
    return env


def _idle_actions(env: DistNetEnv) -> dict:
    return {
        "home_0": jnp.zeros(
            env.action_space("home_0").shape, dtype=jnp.float32
        ),
        "home_1": jnp.zeros(
            env.action_space("home_1").shape, dtype=jnp.float32
        ),
    }


# --- Battery SoC ---


def test_battery_soc_increases_when_charging(mixed_home_env):
    """Full positive action on home_0's battery should increase its SoC."""
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    soc_before = float(state.soc[0])

    actions = {
        "home_0": jnp.array([1.0, 0.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    next_state, _ = _step(
        env, jax.random.PRNGKey(0), state, actions
    )

    assert float(next_state.soc[0]) > soc_before


def test_battery_soc_decreases_when_discharging(mixed_home_env):
    """Full negative action on home_0's battery should decrease its SoC."""
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = state.replace(soc=state.soc.at[0].set(9.0))  # ensure sufficient charge

    actions = {
        "home_0": jnp.array([-1.0, 0.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    next_state, _ = _step(
        env, jax.random.PRNGKey(0), state, actions
    )

    assert float(next_state.soc[0]) < 9.0


def test_idle_battery_soc_unchanged(mixed_home_env):
    """Zero action should leave battery SoC unchanged."""
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    soc_before = float(state.soc[0])

    next_state, _ = _step(
        env, jax.random.PRNGKey(0), state, _idle_actions(env)
    )

    np.testing.assert_allclose(float(next_state.soc[0]), soc_before, atol=1e-4)


# --- Heat pump temperature ---


def test_heat_pump_raises_indoor_temp_when_below_setpoint(mixed_home_env):
    """Full heating action should raise indoor temperature from below the setpoint."""
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = state.replace(
        indoor_temp=state.indoor_temp.at[1].set(15.0)
    )  # well below setpoint

    actions = {
        "home_0": jnp.array([0.0, 1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    next_state, _ = _step(
        env, jax.random.PRNGKey(0), state, actions
    )

    assert float(next_state.indoor_temp[1]) > 15.0


def test_idle_heat_pump_cools_toward_outdoor_temp(mixed_home_env):
    """
    With no heating and a cold outdoor temperature, indoor temperature should
    drift downward from well above the setpoint.
    """
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    # Start very warm indoors; outdoor is cold (as stored in the loaded profile)
    state = _replace_profile_values(
        state.replace(indoor_temp=state.indoor_temp.at[1].set(30.0)),
        heat_pump={"outdoor_temp": [0.0]},
    )

    next_state, _ = _step(
        env, jax.random.PRNGKey(0), state, _idle_actions(env)
    )

    assert float(next_state.indoor_temp[1]) < 30.0


# --- Mixed home: battery + heat pump co-evolution ---


def test_mixed_home_battery_and_hp_evolve_simultaneously(mixed_home_env):
    """
    Simultaneous charging and full heating should independently change
    both SoC and indoor temperature in a single step.
    """
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = state.replace(indoor_temp=state.indoor_temp.at[1].set(15.0))

    actions = {
        "home_0": jnp.array([1.0, 1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    next_state, _ = _step(
        env, jax.random.PRNGKey(0), state, actions
    )

    assert float(next_state.soc[0]) > float(state.soc[0]), "SoC should increase"
    assert float(next_state.indoor_temp[1]) > 15.0, "indoor temp should increase"


def test_mixed_home_battery_and_hp_independent(mixed_home_env):
    """
    Battery and heat-pump actions must not change the other device's state.

    Strategy: fix one device's action and vary the other.  The fixed device's
    state should be identical across both step calls in this fixture.
    """
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = state.replace(indoor_temp=state.indoor_temp.at[1].set(15.0))
    soc_before = float(state.soc[0])

    # --- Vary battery action, fix HP at max heat ---
    # HP temp after one step must be the same regardless of what the battery does.
    actions_bat_idle_hp_heat = {
        "home_0": jnp.array([0.0, 1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    actions_bat_charge_hp_heat = {
        "home_0": jnp.array([1.0, 1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    state_a, _ = _step(
        env, jax.random.PRNGKey(0), state, actions_bat_idle_hp_heat
    )
    state_b, _ = _step(
        env, jax.random.PRNGKey(0), state, actions_bat_charge_hp_heat
    )
    np.testing.assert_allclose(
        float(state_a.indoor_temp[1]),
        float(state_b.indoor_temp[1]),
        atol=1e-4,
        err_msg="battery action must not affect HP indoor temperature",
    )

    # --- Fix battery idle, vary HP action ---
    # Battery SoC must remain at soc_before regardless of what the HP does.
    actions_bat_idle_hp_max = {
        "home_0": jnp.array([0.0, 1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    actions_bat_idle_hp_off = {
        "home_0": jnp.array([0.0, -1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    state_c, _ = _step(
        env, jax.random.PRNGKey(0), state, actions_bat_idle_hp_max
    )
    state_d, _ = _step(
        env, jax.random.PRNGKey(0), state, actions_bat_idle_hp_off
    )
    np.testing.assert_allclose(
        float(state_c.soc[0]),
        soc_before,
        atol=1e-4,
        err_msg="HP action must not affect battery SoC",
    )
    np.testing.assert_allclose(
        float(state_d.soc[0]),
        soc_before,
        atol=1e-4,
        err_msg="HP action must not affect battery SoC",
    )


# --- Import / export ---


def test_agent_meter_nets_power_before_applying_tariff(mixed_home_env):
    """Demand and solar are netted once before the agent tariff is applied."""
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = _replace_profile_values(
        state.replace(indoor_temp=jnp.full((7,), 21.0, dtype=jnp.float32)),
        demand={"demand": [10.0, 0.0]},
        solar={"solar": [8.0, 0.0]},
        agent={
            "import_price": [0.5, 0.0],
            "export_price": [0.25, 0.0],
        },
        heat_pump={"outdoor_temp": [21.0]},
    )
    actions = {
        "home_0": jnp.asarray([0.0, -1.0], dtype=jnp.float32),
        "home_1": jnp.asarray([0.0], dtype=jnp.float32),
    }

    _, time_step = _step(
        env,
        jax.random.PRNGKey(0),
        state,
        actions,
    )

    agent_costs = np.asarray(
        time_step.costs.raw_agent,
        dtype=np.float32,
    )
    assert agent_costs[0] == pytest.approx((10.0 - 8.0) * 0.5)
    assert agent_costs[1] == pytest.approx(0.0)


def test_discharging_reduces_grid_import_cost(mixed_home_env):
    """
    Discharging the battery offsets grid imports.
    Total raw agent cost should be lower (or equal) than the idle case.

    Use a high import price (£1/kWh) so that the energy saving from 5 kW
    discharge far exceeds the battery degradation cost.
    """
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = _replace_profile_values(
        state.replace(soc=state.soc.at[0].set(9.0)),
        agent={
            "import_price": [1.0, 1.0],
            "export_price": [0.5, 0.5],
        },
    )

    _, idle_time_step = _step(
        env, jax.random.PRNGKey(0), state, _idle_actions(env)
    )
    actions_discharge = {
        "home_0": jnp.array([-1.0, 0.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    _, discharge_time_step = _step(
        env, jax.random.PRNGKey(0), state, actions_discharge
    )

    assert _sum_agent_raw_cost(discharge_time_step) <= _sum_agent_raw_cost(
        idle_time_step
    )


def test_charging_increases_grid_import_cost(mixed_home_env):
    """
    Charging the battery draws additional power from the grid.
    Total raw agent cost should be higher (or equal) than the idle case.
    """
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = state.replace(soc=state.soc.at[0].set(0.0))  # empty: draws purely from grid

    _, idle_time_step = _step(
        env, jax.random.PRNGKey(0), state, _idle_actions(env)
    )
    actions_charge = {
        "home_0": jnp.array([1.0, 0.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    _, charge_time_step = _step(
        env, jax.random.PRNGKey(0), state, actions_charge
    )

    assert _sum_agent_raw_cost(charge_time_step) >= _sum_agent_raw_cost(
        idle_time_step
    )


def test_solar_generation_reduces_grid_import_cost(mixed_home_env):
    """
    Solar generation offsetting household demand should reduce grid imports
    and therefore lower total raw agent cost relative to a no-solar baseline.

    Solar is a profile signal; we isolate its effect by replacing the exact
    solar leaf with zeros versus the exact demand leaf (full demand coverage).
    """
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))

    demand = state.profile_values["demand"]["demand"]
    state_no_solar = _replace_profile_values(
        state,
        solar={"solar": jnp.zeros_like(demand)},
    )
    state_full_solar = _replace_profile_values(
        state,
        solar={"solar": demand},
    )

    actions = _idle_actions(env)
    _, no_solar_time_step = _step(
        env, jax.random.PRNGKey(0), state_no_solar, actions
    )
    _, full_solar_time_step = _step(
        env, jax.random.PRNGKey(0), state_full_solar, actions
    )

    assert _sum_agent_raw_cost(full_solar_time_step) <= _sum_agent_raw_cost(
        no_solar_time_step
    )


def test_discharge_into_zero_demand_creates_export_revenue(mixed_home_env):
    """
    When household demand and solar are zero, discharging the battery sends
    power to the grid (export).  Export revenue should make total raw agent cost lower
    than the idle baseline.

    Use a high export price (£1/kWh) so that the 5 kW export revenue clearly
    exceeds battery degradation cost.  Both scenarios use the same HP action
    (action=-1 → zero power) so HP costs cancel in the comparison.
    """
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    # Force zero demand/solar → any discharge is pure grid export
    state = _replace_profile_values(
        state.replace(soc=state.soc.at[0].set(9.0)),
        demand={"demand": [0.0, 0.0]},
        solar={"solar": [0.0, 0.0]},
        agent={
            "import_price": [0.5, 0.5],
            "export_price": [1.0, 1.0],
        },
    )

    # HP action=-1 → zero power consumption; both scenarios are identical for HP
    actions_idle = {
        "home_0": jnp.array([0.0, -1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    actions_export = {
        "home_0": jnp.array([-1.0, -1.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }
    _, idle_time_step = _step(
        env, jax.random.PRNGKey(0), state, actions_idle
    )
    _, export_time_step = _step(
        env, jax.random.PRNGKey(0), state, actions_export
    )

    # Export revenue (power * dt * tariff) exceeds degradation cost in this case.
    assert _sum_agent_raw_cost(export_time_step) < _sum_agent_raw_cost(
        idle_time_step
    )


def test_solar_surplus_with_discharge_compounds_export(mixed_home_env):
    """
    Solar covering all demand plus battery discharging should push more power
    to the grid than battery discharge alone, yielding an even lower total raw agent cost.
    """
    env = mixed_home_env
    state, _ = _reset_env(env, jax.random.PRNGKey(0))
    state = state.replace(soc=state.soc.at[0].set(9.0))

    actions_discharge = {
        "home_0": jnp.array([-1.0, 0.0], dtype=jnp.float32),
        "home_1": jnp.array([0.0], dtype=jnp.float32),
    }

    # Discharge with no solar
    demand = state.profile_values["demand"]["demand"]
    state_no_solar = _replace_profile_values(
        state,
        solar={"solar": jnp.zeros_like(demand)},
    )
    _, no_solar_time_step = _step(
        env, jax.random.PRNGKey(0), state_no_solar, actions_discharge
    )

    # Discharge with solar covering all demand (extra solar also goes to grid)
    state_with_solar = _replace_profile_values(
        state,
        solar={"solar": demand},
    )
    _, with_solar_time_step = _step(
        env, jax.random.PRNGKey(0), state_with_solar, actions_discharge
    )

    assert _sum_agent_raw_cost(with_solar_time_step) <= _sum_agent_raw_cost(
        no_solar_time_step
    )
