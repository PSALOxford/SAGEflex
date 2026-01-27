from .train_callback import TrainCallback

import os
import logging
import wandb
import jax
from flax.training import checkpoints


def setup_wandb(config: dict) -> wandb.Run:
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

    return wandb.init(**wandb_config)


class WandbCallback(TrainCallback):
    """Callback for logging to Weights & Biases."""

    def __init__(self, config: dict):
        self.config = config
        self.wandb_run = setup_wandb(config)

    def on_training_start(self, algorithm_state):
        # wandb.watch(algorithm_state.train_state.params)
        pass

    def on_training_end(self, algorithm_state):
        wandb_run_dir = self.wandb_run.dir
        
        final_train_state = algorithm_state.optax_state
        relative_save_path = wandb_run_dir + "/model"
        absolute_save_path = os.path.abspath(relative_save_path)
        os.makedirs(absolute_save_path, exist_ok=True)
        
        checkpoints.save_checkpoint(
            ckpt_dir=absolute_save_path,
            target=final_train_state.params,
            step=int(self.config["TOTAL_TIMESTEPS"]),
            overwrite=True,
        )
        print(f"Model saved to: {absolute_save_path}")

        artifact = wandb.Artifact(name=f"model-{self.wandb_run.id}", type="model")
        artifact.add_dir(local_path=absolute_save_path)
        self.wandb_run.log_artifact(artifact)

        wandb.finish()

    def on_iteration_start(self, algorithm_state):
        pass

    def on_iteration_end(self, algorithm_state, metrics):
        jax.experimental.io_callback(
            wandb.log, None, metrics
        )
