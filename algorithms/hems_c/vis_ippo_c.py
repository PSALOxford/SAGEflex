import sys
import os
# The following lines change the current working directory to the script's directory.
script_dir = os.path.dirname(os.path.abspath(__file__))
# Change the current working directory to the script's directory.
os.chdir(script_dir)
# Optional but good practice: Add the project root to the Python path
# to make imports more reliable, especially if you have shared modules.
# This assumes your project root is one level above the 'algorithms' directory.
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

print(f"Working directory changed to: {os.getcwd()}")
print(f"Project root '{project_root}' added to path.")

import jax
import jax.numpy as jnp
import numpy as np  # onp is not used here, standard np is fine
import hydra
from omegaconf import OmegaConf
import jaxmarl
from flax.training import checkpoints

# --- make sure ActorCritic class is imported from your discrete version training script ---
# suppose that IPPO.py contains the original ActorCritic for discrete actions
from algorithms.hems_c.train_ippo_c import ActorCritic

@hydra.main(version_base=None, config_path=".", config_name="ippo_ff_hems_c")
def main(config):
    config = OmegaConf.to_container(config)

    # 1. initialize the environment
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])

    # 2. initialize the network and training state
    rng = jax.random.PRNGKey(config["SEED"])

    action_dim = env.action_space(env.agents[0]).shape[0]

    network = ActorCritic(action_dim, activation=config["ACTIVATION"])
    init_x = jnp.zeros(env.observation_space(env.agents[0]).shape)
    
    rng, _rng = jax.random.split(rng)
    init_params = network.init(_rng, init_x)
    
    # 3. load the model parameters
    relative_load_path = config.get("SAVE_PATH", "models/hems_ppo_c")
    absolute_load_path = os.path.abspath(relative_load_path)
    loaded_params = checkpoints.restore_checkpoint(absolute_load_path, target=None) # can set to init_params for contunuation training

    if loaded_params is None:
        raise FileNotFoundError(f"Could not load model checkpoint from: {absolute_load_path}. Please train the model first.")

    print(f"Model loaded successfully from {absolute_load_path}")

    # 4. run a rollout
    key = jax.random.PRNGKey(100)
    obs, state = env.reset(key)

    soc_hist, power_hist, reward_hist, solar_hist, demand_hist = [], [], [], [], []

    print("Running visualization rollout...")
    for _ in range(env.episode_length):
        soc_hist.append(state.soc[0])
        solar_hist.append(env.solar_profile[0, state.t])
        demand_hist.append(env.demand_profile[0, state.t])

        obs_batch = jnp.stack([obs[a] for a in env.agents])
        
        pi, _ = network.apply(loaded_params, obs_batch)

        # **key** for continuous actions: use mean of the distribution
        rng, _rng = jax.random.split(rng)
        # actions_continuous = pi.sample(seed=_rng)
        actions_continuous = pi.loc
        # clip to -1 to 1 range because the default actor network is unbounded
        actions_continuous = jnp.clip(actions_continuous, -1.0, 1.0)

        # record agent_0's action and convert it to power value for plotting
        commanded_power = actions_continuous[0][0] * env.max_power  # scale to power value
        power_hist.append(commanded_power)
        
        # convert actions to a dictionary format for the environment step
        actions = {agent: actions_continuous[i] for i, agent in enumerate(env.agents)}
        # --- CHANGE END ---

        # step the environment
        key, step_key = jax.random.split(key)
        obs, state, rewards, dones, _ = env.step_env(step_key, state, actions)
        
        reward_hist.append(rewards['agent_0'])

        if dones["__all__"]:
            # add the last soc
            soc_hist.append(state.soc[0])
            break

    print("Rollout finished. Generating plot...")
    
    # 5. call the plotting function
    env._plot_rollout(soc_hist[1:], power_hist, reward_hist, solar_hist, demand_hist, save_path="trained_policy_rollout.png")

if __name__ == "__main__":
    main()