"""Battery arbitrage with real tariffs and equal initial/target energy."""

from dataclasses import replace
import os

from flax import struct
import jax.numpy as jnp

from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS
from sageflex.devices import DEVICE_SPECS
from sageflex.devices.battery import BlockBattery


@struct.dataclass
class FixedInitialBattery(BlockBattery):
    """Start at the configured target without random initial-energy offsets."""

    def initial_state_bounds(self):
        initial, lower, upper, _ = super().initial_state_bounds()
        return initial, lower, upper, jnp.asarray(0.0, dtype=jnp.float32)


class ArbitrageHEMS(HEMS):
    device_specs = tuple(
        replace(spec, block_class=FixedInitialBattery)
        if spec.type_name == "battery" else spec
        for spec in DEVICE_SPECS
    )


config = dict(
    data_path="hems",
    environment=ArbitrageHEMS,
    algorithm=IPPO,
    network_name="hems",
    action_type="continuous",
    seed=7,
    training_episode_order_seed=7,
    evaluation_seed=101,
    selection_strategy="validation",
    # Fixed initial energy and deterministic evaluation need only one seed.
    # Repeat training seeds when comparing hyperparameters.
    validation_seeds=(11,),
    hours=24,
    dt=0.25,
    profile_assignments=dict(
        assignment=dict(agents="shared", devices={"demand": "shared"}, network={}),
        assignment_seed=42,
    ),
    num_parallel_envs=500,
    steps_per_environment_per_update=96,
    training_updates=1000,
    learning_rate=3e-4,
    ppo_epochs=20,
    num_minibatches=1,
    hidden_dims=(64, 64),
    anneal_learning_rate=False,
    entropy_coefficient=0.002,
    updates_per_chunk=10,
    validation_interval_chunks=5,
    validation_fraction=0.25,
    test_fraction=0.25,
    constraint_penalties=dict(soc_step=2000.0, soc_end=500.0, substation=200.0),
    tracking_mode="disabled",
    agent_configs=[
        dict(
            agent_name=f"home_{index}",
            devices=[
                dict(type="battery", device_name="battery_main", capacity=capacity,
                     max_power=2.0, end_soc_target=capacity / 2),
                dict(type="demand", device_name="demand_main", peak_power_kW=3.0),
            ],
        )
        for index, capacity in enumerate((4.0, 5.0, 6.0))
    ],
)


TUTORIAL_MODE = os.environ.get("SAGEFLEX_TUTORIAL_MODE", "full")
TRACKING_MODE = os.environ.get("SAGEFLEX_TUTORIAL_TRACKING", "disabled")

if TUTORIAL_MODE == "ci":
    # Check execution only; these outputs do not measure policy quality.
    config.update(
        hours=2,
        steps_per_environment_per_update=8,
        num_parallel_envs=1,
        training_updates=1,
        ppo_epochs=1,
        updates_per_chunk=1,
        checkpoint_interval_chunks=1,
        validation_interval_chunks=1,
    )
elif TUTORIAL_MODE != "full":
    raise ValueError("SAGEFLEX_TUTORIAL_MODE must be exactly 'full' or 'ci'.")

if TRACKING_MODE not in {"disabled", "offline"}:
    raise ValueError("SAGEFLEX_TUTORIAL_TRACKING must be 'disabled' or 'offline'.")
config.update(
    tracking_mode=TRACKING_MODE,
    tracking_entity="local-tutorial" if TRACKING_MODE == "offline" else None,
    tracking_project="sageflex-tutorial",
)
