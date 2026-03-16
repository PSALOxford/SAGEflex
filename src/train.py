#!/usr/bin/env python3
"""
Training runner script using OmegaConf for configuration management.

Usage:
    python runner.py --config-path conf/ippo_ff_hems_c.yaml
    python runner.py --config-path conf/ippo_ff_hems_d.yaml
    python runner.py --config-path conf/ippo_ff_hems_c.yaml algorithm=IPPO seed=123
"""

import argparse
import os
import sys
import time
import logging
from pathlib import Path
from pprint import pprint

import jax
import matplotlib.pyplot as plt
from flax.training import checkpoints
from omegaconf import OmegaConf

import sageflex
from sageflex.algorithms.ippo import IPPO
from sageflex.algorithms.callback.wandb_cb import WandbCallback

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file and return as dictionary.
    
    Args:
        config_path: Path to the configuration YAML file
        
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    print(f"Loading configuration from: {config_path}")
    config = OmegaConf.load(config_path)
    config_dict = OmegaConf.to_container(config, resolve=True)
    
    return config_dict


def validate_config(config: dict) -> None:
    """Validate that required configuration parameters are present.
    
    Args:
        config: Configuration dictionary
        
    Raises:
        ValueError: If required parameters are missing
    """
    required_keys = ["ALGORITHM", "ENV_NAME", "ENV_KWARGS", "TOTAL_TIMESTEPS"]
    missing_keys = [key for key in required_keys if key not in config]
    
    if missing_keys:
        raise ValueError(f"Missing required configuration keys: {missing_keys}")
    
    if config["ALGORITHM"] != "IPPO":
        raise ValueError(f"Unsupported algorithm: {config['ALGORITHM']}. Only IPPO is supported.")


def train(config: dict) -> None:
    """Execute training with given configuration.
    
    Args:
        config: Configuration dictionary
    """
    print("Starting training...")
    print("Configuration:")
    pprint(config)
    
    # Initialize random number generator
    rng = jax.random.PRNGKey(config.get("SEED", 42))
    rngs = jax.random.split(rng, config.get("NUM_SEEDS", 1))
    print(f"Using seed: {config.get('SEED', 42)}")

    # TODO: handle using different algorithms based on config
    # Create and train IPPO agent
    start_time = time.time()
    callbacks = [WandbCallback(config)]
    algorithm = IPPO(config, callbacks=callbacks)
    out, metrics = algorithm.train()
    elapsed_time = time.time() - start_time
    print(f"Training completed in {elapsed_time:.2f} seconds")


def main():
    """Main entry point for the training runner."""
    parser = argparse.ArgumentParser(
        description="Train RL agents using SAGEflex with OmegaConf configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python runner.py --config-path conf/ippo_ff_hems_d.yaml
  python runner.py --config-path conf/ippo_ff_hems_d.yaml seed=123 total_timesteps=1e6
  python runner.py --config-path conf/ippo_ff_hems_d.yaml wandb_mode=offline
        """
    )
    
    parser.add_argument(
        "--config-path",
        type=str,
        default="conf/ippo_ff_hems_d.yaml",
        help="Path to the configuration YAML file (default: conf/ippo_ff_hems_d.yaml)"
    )
    
    parser.add_argument(
        "--list-configs",
        action="store_true",
        help="List available configuration files and exit"
    )
    
    args, overrides = parser.parse_known_args()
    
    # Handle listing available configs
    if args.list_configs:
        conf_dir = Path("conf")
        if conf_dir.exists():
            configs = list(conf_dir.glob("*.yaml"))
            if configs:
                logger.info("Available configurations:")
                for config_file in sorted(configs):
                    logger.info(f"  - {config_file}")
            else:
                logger.warning("No configuration files found in conf/")
        else:
            logger.warning("conf/ directory not found")
        sys.exit(0)
    
    try:
        # Load configuration
        config = load_config(args.config_path)
        
        # Apply command-line overrides
        if overrides:
            logger.info(f"Applying {len(overrides)} command-line overrides")
            override_dict = {}
            for override in overrides:
                key, value = override.split("=", 1)
                # Try to parse numeric values
                try:
                    override_dict[key.upper()] = float(value) if "." in value else int(value)
                except ValueError:
                    override_dict[key.upper()] = value
            config.update(override_dict)
        
        # Validate configuration
        validate_config(config)
        
        # Run training
        train(config)
        
    except (FileNotFoundError, ValueError, KeyError) as e:
        logger.error(f"Configuration error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
