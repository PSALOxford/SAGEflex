from .train_callback import TrainCallback

import wandb
import logging

logger = logging.getLogger(__name__)


def setup_wandb(config: dict) -> None:
    """Initialize Weights & Biases logging.
    
    Args:
        config: Configuration dictionary
    """
    wandb_config = {
        "project": config.get("PROJECT", "sageflex-training"),
        "tags": config.get("TAGS", ["IPPO", "FF", "HEMS"]),
        "config": config,
        "mode": config.get("WANDB_MODE", "online"),
    }

    logger.info(f"Initializing WandB: {wandb_config['project']}")
    wandb.init(**wandb_config)


class WandbCallback(TrainCallback):
    """Callback for logging to Weights & Biases."""

    def __init__(self, config: dict):
        self.config = config
        setup_wandb(config)

    def on_training_start(self, algorithm_state):
        # wandb.watch(algorithm_state.train_state.params)
        pass

    def on_training_end(self, algorithm_state):
        wandb.finish()

    def on_iteration_start(self, algorithm_state):
        pass

    def on_iteration_end(self, algorithm_state, metrics):
        # wandb.log(metrics)
        pass
