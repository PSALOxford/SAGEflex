import sys
import os
import jax
import jax.numpy as jnp
import numpy as np
import hydra
from omegaconf import OmegaConf
import jaxmarl
from flax.training import checkpoints
import flax.linen as nn
from flax.linen.initializers import constant, orthogonal
import distrax
from typing import Sequence
import matplotlib.pyplot as plt

# The following lines change the current working directory to the script's directory.
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
# Add project root
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Import custom registration to ensure "SimpleHEMS-Network-v0" is found
try:
    import custom_registration
except ImportError:
    print("Warning: custom_registration not found. Ensure the environment is registered manually if needed.")

# Import the environment class directly if jaxmarl.make doesn't find it easily
# from algorithms.hems_c_network import SimpleHEMS_Network 

# --- Define ActorCritic exactly as in the training script ---
class ActorCritic(nn.Module):
    action_dim: Sequence[int]
    activation: str = "tanh"
    init_log_std: float = 0.0

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        actor_mean = nn.Dense(
            16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        
        # Continuous action distribution logic
        actor_logt_std = self.param('log_std', nn.initializers.constant(self.init_log_std), (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(loc=actor_mean, scale_diag=jnp.exp(actor_logt_std))

        critic = nn.Dense(
            16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1)

# --- Main Visualization Script ---

@hydra.main(version_base=None, config_path=".", config_name="ippo_ff_hems_c_network")
def main(config):
    config = OmegaConf.to_container(config)
    # set to test mode
    config["ENV_KWARGS"]["mode"] = "test"
    
    # Ensure float32 / Disable x64 if it causes issues (matches training script recommendations)
    # jax.config.update("jax_enable_x64", False) 

    # 1. Initialize the environment
    print(f"Initializing Env: {config['ENV_NAME']}")
    try:
        env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    except KeyError:
        # Fallback if custom_registration failed but file is local
        from hems_c_network import SimpleHEMS_Network
        env = SimpleHEMS_Network(**config["ENV_KWARGS"])

    # 2. Initialize the network
    rng = jax.random.PRNGKey(config["SEED"])
    
    # Check action dim (continuous -> usually 1 per agent)
    action_dim = env.action_space(env.agents[0]).shape[0]

    network = ActorCritic(action_dim, activation=config["ACTIVATION"], init_log_std=config["INIT_LOG_STD"])
    init_x = jnp.zeros(env.observation_space(env.agents[0]).shape)
    
    rng, _rng = jax.random.split(rng)
    init_params = network.init(_rng, init_x)
    
    # 3. Load model parameters
    relative_load_path = config.get("SAVE_PATH", "models/hems_network_ppo")
    absolute_load_path = os.path.abspath(relative_load_path)
    
    # Load specific step if needed, or the latest
    loaded_params = checkpoints.restore_checkpoint(absolute_load_path, target=None, step=int(config["TOTAL_TIMESTEPS"]))

    if loaded_params is None:
        # Just to help debugging, try loading standard params (if step wasn't found)
        loaded_params = checkpoints.restore_checkpoint(absolute_load_path, target=None)
        if loaded_params is None:
            raise FileNotFoundError(f"Could not load model checkpoint from: {absolute_load_path}. Please train the model first.")
        else:
             print(f"Warning: Specific step {int(config['TOTAL_TIMESTEPS'])} not found, loaded latest checkpoint instead.")
    else:
        print(f"Model loaded successfully from {absolute_load_path} at step {int(config['TOTAL_TIMESTEPS'])}")

    # 4. Run a rollout
    key = jax.random.PRNGKey(0) # Seed for rollout
    # Choose a specific data day for consistency
    obs, state = env.reset_withid(key, data_idx=2)

    # Initialize history lists (Including new Network/Voltage metrics)
    soc_hist = []
    power_hist = []
    reward_hist = []
    solar_hist = []
    demand_hist = []
    substation_power_hist = []
    v_min_hist = []
    v_max_hist = []

    print("Running visualization rollout...")
    for _ in range(env.episode_length):
        # 4.1 Record State BEFORE action
        soc_hist.append(state.soc)
        solar_hist.append(env.solar_profile[state.data_idx, ..., state.t])
        demand_hist.append(env.demand_profile[state.data_idx, ..., state.t])
        substation_power_hist.append(state.substation_power)
        
        # --- NEW: Record Voltage ---
        v_min_hist.append(state.min_voltage)
        v_max_hist.append(state.max_voltage)
        # ---------------------------

        # 4.2 Select Action (Deterministic / Mean for Eval)
        obs_batch = jnp.stack([obs[a] for a in env.agents])
        pi, _ = network.apply(loaded_params, obs_batch)

        # For Continuous PPO evaluation, we usually take the mean (loc) of the distribution
        actions_continuous = pi.loc
        
        # Clip to valid range (-1, 1) as environment expects
        actions_continuous = jnp.clip(actions_continuous, -1.0, 1.0)
        
        actions = {agent: actions_continuous[i] for i, agent in enumerate(env.agents)}

        # Record commanded power (Un-normalized kW) for plotting
        commanded_power = jnp.array([actions[agent][0] * env.max_power[i] for i, agent in enumerate(env.agents)])
        power_hist.append(commanded_power)

        # 4.3 Step Environment
        key, step_key = jax.random.split(key)
        obs, state, rewards, dones, _ = env.step_env(step_key, state, actions)
        
        reward_hist.append(jnp.array([rewards[agent] for agent in env.agents]))

        if dones["__all__"]:
            # If done, we don't append the *next* state, as plotting usually expects Length T.
            # But ensure lists align.
            break

    print("Rollout finished. Formatting data...")
    
    # 5. Format Data (Stacking)
    soc_hist = jnp.vstack(soc_hist).T
    power_hist = jnp.vstack(power_hist).T
    reward_hist = jnp.vstack(reward_hist).T
    solar_hist = jnp.vstack(solar_hist).T
    demand_hist = jnp.vstack(demand_hist).T
    substation_power_hist = jnp.array(substation_power_hist)
    
    # --- NEW: Stack Voltage Data ---
    v_min_hist = jnp.array(v_min_hist)
    v_max_hist = jnp.array(v_max_hist)

    print("Generating plot...")
    
    # 6. Call the environment's internal plotter
    save_path = "trained_network_policy_rollout.png"
    env._plot_rollout(
        soc_hist, 
        power_hist, 
        reward_hist, 
        solar_hist, 
        demand_hist, 
        substation_power_hist, 
        v_min_hist,     # <-- Pass new arg
        v_max_hist,     # <-- Pass new arg
        data_idx=state.data_idx, 
        save_path=save_path
    )
    print(f"Done! Saved to {save_path}")

if __name__ == "__main__":
    main()