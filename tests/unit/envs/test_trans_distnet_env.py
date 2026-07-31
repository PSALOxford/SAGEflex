import numpy as np
import pytest
import jax
import jax.numpy as jnp

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.envs.env_blocks import BlockTransmissionNetwork
from sageflex.envs import make_env
from sageflex.envs.trans_distnet_env import EnvParams, TransDistNetEnv
from sageflex.viz.rollout_viz_tools import collect_rollout


def _battery_cfg():
    return {
        "type": "battery",
        "device_name": "battery_main",
        "capacity": 10.0,
        "end_soc_target": 5.0,
        "max_power": 5.0,
    }


def _home_devices():
    return [
        _battery_cfg(),
        {"type": "demand", "device_name": "demand_main", "peak_power_kW": 4.0},
        {"type": "solar", "device_name": "solar_main", "peak_power_kW": 3.0},
    ]


class _DummyEpisodeProvider(BaseEpisodeProvider):
    def __init__(self):
        super().__init__()
        self.episodes_per_batch = 1
        self.num_agents = 1
        self.num_devices = 3
        self.episode_length = 1
        self.agent_signature = ("home_0",)
        self.device_signature = (
            ("home_0", "battery_main", "battery", 1.0),
            ("home_0", "demand_main", "demand", 4.0),
            ("home_0", "solar_main", "solar", 3.0),
        )
        self.agent_layout = {
            "source_indices": np.asarray([0], dtype=np.int32),
            "source_ids": ("home_0",),
        }
        self.device_layouts = {
            "demand": {
                "device_indices": np.asarray([1], dtype=np.int32),
                "source_indices": np.asarray([0], dtype=np.int32),
                "profile_scales": np.asarray([4.0], dtype=np.float32),
                "source_ids": ("demand_0",),
            },
            "solar": {
                "device_indices": np.asarray([2], dtype=np.int32),
                "source_indices": np.asarray([0], dtype=np.int32),
                "profile_scales": np.asarray([3.0], dtype=np.float32),
                "source_ids": ("solar_0",),
            },
        }
        # Batch leaves are float32 (B, P_type, T).
        self._batch = {
            "agent": {
                "import_price": jnp.array([[[0.5]]], dtype=jnp.float32),
                "export_price": jnp.array([[[0.25]]], dtype=jnp.float32),
            },
            "demand": {
                "demand": jnp.array([[[1.0]]], dtype=jnp.float32),
            },
            "solar": {
                "solar": jnp.array([[[0.0]]], dtype=jnp.float32),
            },
        }

    def __iter__(self):
        return self

    def __next__(self):
        return self._batch

    def get_split_episode_count(self, split: str = "train") -> int:
        self._validate_split(split)
        return 1

    def get_normalization_stats(self, split: str | None = None):
        del split
        agent_zeros = jnp.zeros((1,), dtype=jnp.float32)
        agent_ones = jnp.ones((1,), dtype=jnp.float32)
        device_zeros = jnp.zeros((3,), dtype=jnp.float32)
        device_ones = jnp.ones((3,), dtype=jnp.float32)
        return {
            "import_price_min": agent_zeros,
            "import_price_max": agent_ones,
            "export_price_min": agent_zeros,
            "export_price_max": agent_ones,
            "net_demand_min": agent_zeros,
            "net_demand_max": agent_ones,
            "outdoor_temp_min": device_zeros,
            "outdoor_temp_max": device_ones,
        }

    def get_episode(self, split_index: int, split: str = "test"):
        self._validate_split(split)
        if split_index != 0:
            raise IndexError(split_index)
        return {
            device_type: {
                signal_name: values[0]
                for signal_name, values in type_batch.items()
            }
            for device_type, type_batch in self._batch.items()
        }

    def episode_step(self) -> dict[str, dict[str, jax.Array]]:
        return {
            device_type: {
                signal_name: values[0, :, 0]
                for signal_name, values in type_batch.items()
            }
            for device_type, type_batch in self._batch.items()
        }


def _env():
    return TransDistNetEnv(
        agent_configs=[{"agent_name": "home_0", "devices": _home_devices()}],
        hours=1,
        dt=1.0,
        mode="test",
        env_params=EnvParams(capacity_scaler=1.0),
        episode_provider=_DummyEpisodeProvider(),
    )


def test_trans_distnet_env_step_exposes_hierarchical_constraint_keys():
    env = _env()
    episode_step = env.episode_provider.episode_step()
    state, reset_time_step = env.reset(jax.random.PRNGKey(0), episode_step)
    actions = {"home_0": jnp.zeros(env.action_space("home_0").shape, dtype=jnp.float32)}
    state, time_step, telemetry = env.step_with_telemetry(
        jax.random.PRNGKey(1),
        state,
        actions,
        episode_step,
    )

    assert set(reset_time_step.observations) == {"home_0"}
    assert set(time_step.observations) == {"home_0"}
    assert state.demand.shape == (3,)
    assert state.demand.dtype == jnp.float32
    state_fields = set(state.__dataclass_fields__)
    assert "episode_batch_idx" not in state_fields
    assert not any(field_name.endswith("_ts") for field_name in state_fields)
    assert set(time_step.rewards) == {"home_0"}
    assert time_step.rewards["home_0"].shape == ()
    assert time_step.rewards["home_0"].dtype == jnp.float32
    np.testing.assert_allclose(
        time_step.rewards["home_0"],
        -time_step.costs.normalised_agent[0] / 1000.0,
        rtol=1e-6,
    )
    assert bool(time_step.truncated)
    assert set(time_step.constraints.normalised_global_violations) == {
        "distribution_voltage",
        "transmission_voltage",
        "transmission_lineflow",
    }
    assert env.global_constraint_original_names == {
        "distribution_voltage": "distribution_voltage_pu",
        "transmission_voltage": "transmission_voltage_pu",
        "transmission_lineflow": "transmission_lineflow_mva",
    }
    original_global = time_step.constraints.raw_global_violations
    assert "distribution_voltage_pu" in original_global
    assert "transmission_voltage_pu" in original_global
    assert "transmission_lineflow_mva" in original_global
    assert float(original_global["transmission_lineflow_mva"]) == pytest.approx(0.0)
    assert set(original_global) == set(env.global_constraint_original_names.values())
    assert float(telemetry["transmission_lineflow_actual_MVA"]) > 0.0
    assert telemetry["distribution_slack_p_kW"].shape == ()
    assert telemetry["transmission_constraint_voltage_min_pu"].shape == ()
    assert telemetry["transmission_constraint_voltage_max_pu"].shape == ()
    np.testing.assert_allclose(
        np.asarray(time_step.costs.original_agent),
        np.asarray([2.0], dtype=np.float32),
    )


def test_rollout_network_outputs_match_the_completed_transition():
    env = _env()
    episode_step = env.episode_provider.episode_step()
    state, _ = env.reset(jax.random.PRNGKey(0), episode_step)
    actions = {"home_0": jnp.zeros((1,), dtype=jnp.float32)}
    expected_state, _ = env.step(
        jax.random.PRNGKey(1),
        state,
        actions,
        episode_step,
    )

    def action_fn(_time_step, _state, key):
        return actions, key

    rollout = collect_rollout(
        env,
        action_fn,
        jax.random.PRNGKey(0),
        data_idx=0,
    )

    assert rollout["substation_power_hist"][0] == pytest.approx(
        float(expected_state.substation_power)
    )
    assert rollout["v_min_A_hist"][0] == pytest.approx(float(expected_state.v_min_A))
    assert rollout["v_max_A_hist"][0] == pytest.approx(float(expected_state.v_max_A))
    assert rollout["substation_power_hist"][0] != pytest.approx(
        float(state.substation_power)
    )


def test_transmission_connection_bus_must_have_existing_load():
    with pytest.raises(ValueError, match="no fixed load"):
        BlockTransmissionNetwork.create(
            case_name="case14",
            connection_bus=7,
            distribution_base_p_mw=1.0,
        )


def test_transmission_connection_bus_id_is_converted_from_pq_to_pv():
    distribution_base_p_mw = 0.6588236165889044
    block = BlockTransmissionNetwork.create(
        case_name="case14",
        connection_bus=10,
        distribution_base_p_mw=distribution_base_p_mw,
        line_mva_limit=1.0,
    )

    assert block.connection_bus == 10
    assert block.connection_bus_idx == 9
    assert 9 in set(np.asarray(block.pv_idx))
    assert 9 not in set(np.asarray(block.pq_idx))
    assert 9 not in set(np.asarray(block.voltage_constraint_idx))
    assert set(np.asarray(block.voltage_constraint_idx)) == set(np.asarray(block.pq_idx))
    assert block.fixed_load_mw == pytest.approx(9.0)
    assert block.distribution_power_scale == pytest.approx(9.0 / distribution_base_p_mw)

    result = block.step(distribution_base_p_mw * 1000.0)
    voltage, _, branch_mva = result.next_phys_state
    constrained_voltage = voltage[block.voltage_constraint_idx]
    legacy_voltage_vio = (
        jnp.max(jax.nn.relu(block.v_min - constrained_voltage))
        + jnp.max(jax.nn.relu(constrained_voltage - block.v_max))
    ).astype(jnp.float32)
    voltage_denominator = jnp.asarray(
        (block.v_max - block.v_min) / 2 * block.episode_length,
        dtype=jnp.float32,
    )
    legacy_line_vio = jax.nn.relu(
        jnp.max(branch_mva) - block.line_mva_limit
    ).astype(jnp.float32)
    line_denominator = jnp.asarray(
        block.line_mva_limit * block.episode_length,
        dtype=jnp.float32,
    )

    np.testing.assert_allclose(
        result.raw_voltage_vio,
        legacy_voltage_vio,
        rtol=1e-5,
        atol=2e-8,
    )
    np.testing.assert_allclose(
        result.normalised_voltage_vio,
        legacy_voltage_vio / voltage_denominator,
        rtol=1e-5,
        atol=2e-8,
    )
    np.testing.assert_allclose(
        jax.nn.relu(result.raw_voltage_margin),
        legacy_voltage_vio,
        rtol=1e-5,
        atol=2e-8,
    )
    np.testing.assert_allclose(
        jax.nn.relu(result.normalised_voltage_margin),
        legacy_voltage_vio / voltage_denominator,
        rtol=1e-5,
        atol=2e-8,
    )
    np.testing.assert_allclose(result.raw_substation_power_vio, legacy_line_vio)
    np.testing.assert_allclose(
        result.normalised_substation_power_vio,
        legacy_line_vio / line_denominator,
    )
    np.testing.assert_allclose(
        jax.nn.relu(result.raw_substation_power_margin),
        legacy_line_vio,
    )
    np.testing.assert_allclose(
        jax.nn.relu(result.normalised_substation_power_margin),
        legacy_line_vio / line_denominator,
    )
    assert float(result.normalised_voltage_vio) < 0.01


def test_make_env_can_select_trans_distnet_without_renaming_feeder():
    class Config:
        env_name = "trans_distnet"
        network_name = "ieee13"
        agent_configs = [{"agent_name": "home_0", "devices": _home_devices()}]
        action_type = "continuous"
        action_nbins = 5
        episode_length = 1
        episode_provider = _DummyEpisodeProvider()
        env_kwargs = {"hours": 1, "dt": 1.0}

    env = make_env(Config(), mode="test")

    assert isinstance(env, TransDistNetEnv)
    assert env.network_name == "ieee13"
    assert env.transmission_case == "case14"
