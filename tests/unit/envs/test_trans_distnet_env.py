import numpy as np
import pytest
import jax
import jax.numpy as jnp
from pathlib import Path

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.envs.env_blocks import BlockTransmissionNetwork
from sageflex.envs import make_training_env
from sageflex.envs.trans_distnet_env import EnvParams, TransDistNetEnv
from sageflex.utils.evaluate_consecutive_days import run_consecutive_evaluation


def _battery_cfg():
    return {
        "type": "battery",
        "capacity": 10.0,
        "end_soc_target": 5.0,
        "max_power": 5.0,
    }


class _DummyEpisodeProvider(BaseEpisodeProvider):
    def __init__(self):
        super().__init__()
        self.episodes_per_batch = 1
        self.num_devices = 1
        self._batch = {
            "import_price": jnp.array([[[0.5]]], dtype=jnp.float32),
            "export_price": jnp.array([[[0.25]]], dtype=jnp.float32),
            "demand": jnp.array([[[1.0]]], dtype=jnp.float32),
            "solar": jnp.array([[[0.0]]], dtype=jnp.float32),
            "temperature": jnp.array([[[15.0]]], dtype=jnp.float32),
        }

    def __iter__(self):
        return self

    def __next__(self):
        return self._batch

    def get_normalization_stats(self, split: str | None = None):
        del split
        zeros = jnp.array([0.0], dtype=jnp.float32)
        ones = jnp.array([1.0], dtype=jnp.float32)
        return {
            "import_price_min": zeros,
            "import_price_max": ones,
            "export_price_min": zeros,
            "export_price_max": ones,
            "net_demand_min": zeros,
            "net_demand_max": ones,
            "outdoor_temp_min": zeros,
            "outdoor_temp_max": ones,
        }


def _env():
    return TransDistNetEnv(
        agent_configs=[{"agent_name": "home_0", "devices": [_battery_cfg()]}],
        hours=1,
        dt=1.0,
        data_size=2,
        mode="test",
        env_params=EnvParams(capacity_scaler=1.0),
        episode_provider=_DummyEpisodeProvider(),
    )


def test_trans_distnet_env_step_exposes_hierarchical_constraint_keys():
    env = _env()
    env.set_active_episode_batch(next(iter(env.episode_provider)))
    obs, state = env.reset(jax.random.PRNGKey(0), episode_batch_idx=0)
    actions = {"home_0": jnp.zeros(env.action_space("home_0").shape, dtype=jnp.float32)}
    obs, state, rewards, dones, infos = env.step_env(jax.random.PRNGKey(1), state, actions)

    assert set(obs) == {"home_0"}
    assert rewards == {}
    assert bool(dones["__all__"])
    assert set(infos["normalised"]["global_constraints"]) == {
        "distribution_voltage",
        "transmission_voltage",
        "transmission_lineflow",
    }
    assert env.global_constraint_original_names == {
        "distribution_voltage": "distribution_voltage_pu",
        "transmission_voltage": "transmission_voltage_pu",
        "transmission_lineflow": "transmission_lineflow_mva",
    }
    original_global = infos["original"]["global_constraints"]
    assert "distribution_voltage_pu" in original_global
    assert "transmission_voltage_pu" in original_global
    assert "transmission_lineflow_mva" in original_global
    assert "transmission_lineflow_actual_mva" in original_global
    assert "transmission_constraint_voltage_min_pu" in original_global
    assert "transmission_constraint_voltage_max_pu" in original_global
    assert float(original_global["transmission_lineflow_mva"]) == pytest.approx(0.0)
    assert float(original_global["transmission_lineflow_actual_mva"]) > 0.0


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
    assert float(result.normalised_voltage_vio) < 0.01


def test_make_training_env_can_select_trans_distnet_without_renaming_feeder():
    class Config:
        env_name = "trans_distnet"
        network_name = "ieee13"
        agent_configs = [{"agent_name": "home_0", "devices": [_battery_cfg()]}]
        data_size = 2
        test_prop = 0.0
        action_type = "continuous"
        action_nbins = 5
        episode_provider = _DummyEpisodeProvider()
        env_kwargs = {"hours": 1, "dt": 1.0}

    env = make_training_env(Config(), mode="test")

    assert isinstance(env, TransDistNetEnv)
    assert env.network_name == "ieee13"
    assert env.transmission_case == "case14"
