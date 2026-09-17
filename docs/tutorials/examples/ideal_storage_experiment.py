"""Four-step CPU authoring smoke, not a trained storage-control baseline."""

from ideal_storage import StorageHEMS
from sageflex.algorithms.ippo import IPPO_DEFINITION

config = dict(
    data_path="ideal-storage",
    algorithm=IPPO_DEFINITION,
    environment=StorageHEMS,
    network_name="hems",
    action_type="continuous",
    hours=1,
    dt=0.25,
    num_parallel_envs=2,
    steps_per_environment_per_update=4,
    training_updates=2,
    updates_per_chunk=1,
    ppo_epochs=1,
    num_minibatches=1,
    hidden_dim=16,
    selection_strategy="final",
    test_fraction=0.25,
    tracking_mode="disabled",
    profile_assignments={
        "assignment": {"agents": "shared", "devices": {}, "network": {}},
        "assignment_seed": 42,
    },
    agent_configs=[dict(
        agent_name="site_0",
        devices=[dict(type="ideal_storage", device_name="store", capacity=10.0, max_power=2.0)],
    )],
)
