#!/usr/bin/env python3
"""
Training runner script using Hydra for configuration management.

Usage:
    python src/train.py
    python src/train.py --config-name ippo_ff_hems_c
    python src/train.py SEED=123 WANDB_MODE=offline
    python src/train.py --multirun SEED=1,2,3 INDEPENDENT_PARAMS=True,False
"""

import logging
import time
from pprint import pprint

import hydra
import jax
from omegaconf import DictConfig, OmegaConf

import sageflex
from sageflex.algorithms.ippo import IPPO
from sageflex.algorithms.callback.wandb_cb import WandbCallback

logger = logging.getLogger(__name__)


def train(config: dict) -> None:
    """Execute training with given configuration.

    Args:
        config: Configuration dictionary (resolved from OmegaConf)
    """
    logger.info("Starting training...")
    logger.info("Configuration:\n%s", pprint(config))

    # TODO: handle dispatching to different algorithms based on config["ALGORITHM"]
    start_time = time.time()
    callbacks = [WandbCallback(config)]
    algorithm = IPPO(config, callbacks=callbacks)
    out, metrics = algorithm.train()
    logger.info("Training completed in %.2f seconds", time.time() - start_time)


@hydra.main(version_base=None, config_path="../conf", config_name="ippo_ff_hems_d")
def main(config: DictConfig) -> None:
    """Hydra entry point. Receives a fully-resolved DictConfig."""
    config_dict = OmegaConf.to_container(config, resolve=True)
    train(config_dict)


if __name__ == "__main__":
    main()
