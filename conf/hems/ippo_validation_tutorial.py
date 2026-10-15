"""Use the battery-arbitrage scenario for validation-selected IPPO tuning."""

import os

from ippo_arbitrage import config as arbitrage_config


TUTORIAL_MODE = os.environ.get("SAGEFLEX_TUTORIAL_MODE", "full")
TRACKING_MODE = os.environ.get("SAGEFLEX_TUTORIAL_TRACKING", "disabled")
config = dict(arbitrage_config)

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
