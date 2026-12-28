"""Check the two EV sessions through the public environment interface."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sageflex
from sageflex import cli
from sageflex.algorithm_tools.rollout import slice_episode_step


def test_ev_availability_and_departure_shortfall(tmp_path):
    project = tmp_path / "charging"
    cli.main(["init", str(project), "--demo", "ev_charging"])
    config = sageflex.load_config(project / "conf/mappo.py")
    config = replace(config, num_parallel_envs=2)
    with sageflex.build_experiment(config, purpose="training") as runtime:
        env = runtime.environment
        profiles = runtime.episode_provider.get_episode_profiles(0, split="train")
        keys = jax.random.split(jax.random.key(42), 21)
        state, _ = env.reset(keys[0], slice_episode_step(profiles, 0))
        np.testing.assert_allclose(state.stored_energy_kWh[env.controllable_indices], [15, 21])

        # Request 1.8 kW throughout, including before arrival and after departure.
        actions = {site: jnp.array([-0.5]) for site in ("West", "East")}
        for hour in range(20):
            state, step, measurements = env.step_with_telemetry(
                keys[hour + 1], state, actions, slice_episode_step(profiles, hour + 1)
            )
            np.testing.assert_allclose(
                measurements["agent_action_power_kW"],
                [1.8 * (7 <= hour < 17), 1.8 * (9 <= hour < 19)],
            )
            np.testing.assert_array_equal(
                step.constraints.agent_applicability["departure_soc"], [hour == 16, hour == 18]
            )
            np.testing.assert_allclose(
                step.constraints.raw_agent_violations["departure_shortfall_kWh"],
                [18 * (hour == 16), 9 * (hour == 18)], atol=2e-5,
            )


def test_maddpg_replays_the_edited_config_with_project_modules(tmp_path):
    from sageflex.algorithm_tools.artifacts import RunBundle
    from sageflex.evaluation.runs import open_evaluation_runtime

    project = tmp_path / "charging"
    cli.main(["init", str(project), "--demo", "ev_charging"])
    constants = project / "devices/constants.py"
    constants.write_text("POWER_SCALE = 1.0\n")
    device = project / "devices/charger.py"
    device.write_text(device.read_text().replace(
        "        requested_kW = self.max_power",
        "        from devices.constants import POWER_SCALE\n"
        "        requested_kW = POWER_SCALE * self.max_power",
    ))
    policy_scale = project / "algorithms/policy_scale.py"
    policy_scale.write_text("SCALE = 1.0\n")
    algorithm = project / "algorithms/maddpg.py"
    algorithm.write_text(algorithm.read_text().replace(
        "        actions = jnp.moveaxis(agent_major_actions, 0, -2)",
        "        from algorithms.policy_scale import SCALE\n"
        "        actions = SCALE * jnp.moveaxis(agent_major_actions, 0, -2)",
    ))
    config = sageflex.load_config(project / "conf/maddpg.py")
    config.num_parallel_envs = 2
    config.total_updates = 2
    config.updates_per_chunk = 1
    config.replay_capacity = 128
    config.replay_batch_size = 32
    config.gradient_steps_per_update = 1
    config.uniform_warmup_updates = 1
    config.agent_configs[0]["devices"][0]["capacity"] = 80.0
    run = sageflex.train(config).run_directory
    (project / "conf/maddpg.py").unlink()
    assert not (run / "local_source").exists()
    saved = sageflex.load_config(run / "config.py")
    assert saved.algorithm.name == "tutorial_maddpg"
    assert saved.agent_configs[0]["devices"][0]["capacity"] == 80.0

    with open_evaluation_runtime(RunBundle.open(run), data_path=project / "data/charging/test") as runtime:
        env = runtime.environment
        assert type(env).__name__ == "ChargingEnv"
        assert runtime.config.algorithm_name == config.algorithm_name
        profiles = runtime.episode_provider.get_episode_profiles(0, split="test")
        state, _ = env.reset(jax.random.key(42), slice_episode_step(profiles, 0))
        np.testing.assert_allclose(state.stored_energy_kWh[env.controllable_indices], [20, 21])
    assert sageflex.evaluate(run, data_path=project / "data/charging/test").aggregate.episode_count > 0

    policy_scale.write_text("SCALE = 0.0\n")
    with pytest.raises(ValueError, match="algorithms/policy_scale.py"):
        sageflex.evaluate(run, data_path=project / "data/charging/test", strict_source=True)
    policy_scale.write_text("SCALE = 1.0\n")
    constants.write_text("POWER_SCALE = 2.0\n")
    with pytest.raises(ValueError, match="devices/constants.py"):
        sageflex.evaluate(run, data_path=project / "data/charging/test")
    constants.write_text("POWER_SCALE = 1.0\n")
    device.write_text(device.read_text() + "\nPOWER_SCALE = 2.0\n")
    with pytest.raises(ValueError, match="source_fingerprint"):
        sageflex.evaluate(run, data_path=project / "data/charging/test")
