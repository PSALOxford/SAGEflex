"""Generic algorithm runner"""

import time
import jax
import os
from pathlib import Path
from pprint import pprint

import hydra
import wandb
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from flax.training import checkpoints

import sageflex
from sageflex.algorithms.ippo import IPPO


@hydra.main(version_base=None, config_path=str(Path.cwd()), config_name="config")
def main(config):
    algorithm = config["ALGORITHM"]
    if algorithm != "IPPO":
        raise ValueError("Only IPPO supported for now")
    config = OmegaConf.to_container(config)

    wandb.init(
        entity=config["ENTITY"],
        project=config["PROJECT"],
        tags=["IPPO", "FF", "HEMS"],  # add a new tag
        config=config,
        mode=config["WANDB_MODE"],
    )

    rng = jax.random.PRNGKey(config["SEED"])
    rngs = jax.random.split(rng, config["NUM_SEEDS"])

    start_time = time.time()

    # TODO: fix this
    out, metrics = IPPO(config).train()  # type: ignore
    print(
        f"Training completed in {time.time() - start_time:.2f} seconds, the number of env interaction steps is {config['TOTAL_TIMESTEPS']}."
    )
    print("RETURNS:")
    print(metrics["returned_episode_returns"])

    # # save the trained model
    # final_runner_state_seed0 = jax.tree_util.tree_map(
    #     lambda x: x[0], out.train_state
    # )
    final_train_state = out.train_state

    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 1. get the relative save path from the config
    relative_save_path = config.get("SAVE_PATH")

    # 2. convert the relative path to an absolute path
    absolute_save_path = os.path.abspath(relative_save_path)
    os.makedirs(absolute_save_path, exist_ok=True)  # make sure the directory exists

    # 3. save the model parameters
    checkpoints.save_checkpoint(
        ckpt_dir=absolute_save_path,
        target=final_train_state.params,
        step=int(config["TOTAL_TIMESTEPS"]),  # step should be an integer
        overwrite=True,
    )

    print(f"\nModel parameters from the first seed saved to: {absolute_save_path}")

    # plotting the results
    plt.figure(figsize=(8, 5))
    plt.plot(metrics["returned_episode_returns"])
    plt.savefig(f"ippo_ff_{config['ENV_NAME']}.png")
    plt.xlabel("Updates")
    plt.ylabel("Returns")
    plt.title(f"IPPO-FF on {config['ENV_NAME']}")
    print(f"Plot saved to ippo_ff_{config['ENV_NAME']}.png")
    # plt.show()


if __name__ == "__main__":
    main()
