"""Check the two EV sessions through the public environment interface."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np

import sageflex
from sageflex.algorithm_tools.rollout import slice_episode_step


def test_ev_availability_and_departure_shortfall(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root))
    from project_demo.dataset import prepare_profiles

    config = sageflex.load_config(root / "project_demo/config.py")
    (root / "data").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root / "data") as folder:
        config = replace(config, data_path=f"{Path(folder).name}/visits", num_parallel_envs=2)
        package = prepare_profiles(config)
        sageflex.verify_data(package, config=config, print_fn=lambda line: None)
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
