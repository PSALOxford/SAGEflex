import jax
import jax.numpy as jnp
import jax.lax as lax
import numpy as np
from flax.training.train_state import TrainState
import optax
from flax import linen as nn
from flax.linen.initializers import orthogonal
import distrax
from typing import NamedTuple, Dict, Any, List, Tuple
from functools import partial

# Define the ActorCritic network
class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        act_fn = nn.tanh if self.activation == "tanh" else nn.relu
        latent_pi = act_fn(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)))(x))
        latent_pi = act_fn(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)))(latent_pi))

        mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01))(latent_pi)
        log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))

        latent_v = act_fn(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)))(x))
        latent_v = act_fn(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)))(latent_v))
        v = nn.Dense(1, kernel_init=orthogonal(1.0))(latent_v)
        return pi, jnp.squeeze(v, axis=-1)

# Rollout transition storage
class Transition(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    log_prob: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    value: jnp.ndarray

# GAE computation using lax.scan
def compute_gae(rewards, dones, values, last_value, gamma=0.99, lam=0.95):
    def scan_fn(carry, t):
        gae, next_value = carry
        t = rewards.shape[0] - t - 1  # Reverse index
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        return (gae, values[t]), gae

    _, advantages = lax.scan(
        scan_fn,
        (0.0, last_value),
        jnp.arange(rewards.shape[0])
    )
    
    # Reverse the advantages to get the correct order
    advantages = jnp.flip(advantages)
    returns = advantages + values
    return advantages, returns

# Multi-Agent PPO implementation
class IPPO:
    def __init__(
        self, 
        env, 
        obs_dim=4,
        act_dim=1,
        num_agents=1,
        num_updates=500, 
        num_steps=96, 
        gamma=0.99, 
        lam=0.95, 
        clip_eps=0.2, 
        vf_coef=0.5, 
        ent_coef=0, 
        lr=3e-4,
        batch_size=256,
        num_epochs=10,
    ):
        self.env = env
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.num_agents = num_agents
        self.num_updates = num_updates
        self.num_steps = num_steps
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.lr = lr
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        
        # Create model and optimizer for each agent
        self.agent_states = []
        key = jax.random.PRNGKey(0)
        
        # Initialize each agent with a different random key
        for i in range(num_agents):
            key, subkey = jax.random.split(key)
            model = ActorCritic(action_dim=act_dim)
            params = model.init(subkey, jnp.zeros((obs_dim,)))
            tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr))
            state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)
            self.agent_states.append(state)
            
        # JIT-compile update function
        self.update_agent = jax.jit(self._update_agent)

    def _compute_ppo_loss(self, params, traj, advs, returns, apply_fn):
        """Calculate PPO loss for a single agent (used within vmap)"""
        # Vectorize model predictions across all timesteps
        def batch_policy_value(obs):
            return jax.vmap(lambda o: apply_fn(params, o))(obs)
        
        pi_batch, value_batch = batch_policy_value(traj.obs)
        log_prob_batch = jax.vmap(lambda pi, a: pi.log_prob(a))(pi_batch, traj.action)
        
        # Actor loss
        ratio = jnp.exp(log_prob_batch - traj.log_prob)
        norm_advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        
        clipped_ratio = jnp.clip(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps)
        surr1 = ratio * norm_advs
        surr2 = clipped_ratio * norm_advs
        loss_actor = -jnp.mean(jnp.minimum(surr1, surr2))
        
        # Critic loss
        value_clipped = traj.value + jnp.clip(value_batch - traj.value, -self.clip_eps, self.clip_eps)
        vf_loss = 0.5 * jnp.mean(jnp.maximum(
            jnp.square(value_batch - returns),
            jnp.square(value_clipped - returns)
        ))
        
        # Entropy bonus
        entropy = jnp.mean(jax.vmap(lambda pi: pi.entropy())(pi_batch))
        
        # Total loss
        total_loss = loss_actor + self.vf_coef * vf_loss - self.ent_coef * entropy
        
        return total_loss, (loss_actor, vf_loss, entropy)

    def _update_agent(self, agent_state, traj, advs, returns):
        """Update a single agent's policy (to be vmapped across agents)"""
        loss_fn = lambda p: self._compute_ppo_loss(p, traj, advs, returns, agent_state.apply_fn)
        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (loss, aux), grads = grad_fn(agent_state.params)
        return agent_state.apply_gradients(grads=grads), loss, aux

    def collect_trajectories(self, key):
        """Collect trajectories for all agents"""
        obs, env_state = self.env.reset(key)
        
        # Initialize trajectory storage for each agent
        trajectories = {agent: [] for agent in self.env.agents}
        last_obs = {agent: obs[agent] for agent in self.env.agents}
        
        for t in range(self.num_steps):
            # Sample actions for all agents
            actions = {}
            key, subkey = jax.random.split(key)
            
            for i, agent in enumerate(self.env.agents):
                agent_state = self.agent_states[i]
                obs_vec = last_obs[agent]
                
                pi, value = agent_state.apply_fn(agent_state.params, obs_vec)
                key, act_key = jax.random.split(key)
                action = pi.sample(seed=act_key)
                log_prob = pi.log_prob(action)
                
                actions[agent] = action
                trajectories[agent].append(Transition(
                    obs_vec, action, log_prob, 0.0, 0.0, value
                ))
            
            # Step environment
            next_obs, env_state, rewards, dones, _ = self.env.step(key, env_state, actions)
            
            # Update trajectories with rewards and dones
            for i, agent in enumerate(self.env.agents):
                # Get the last transition for this agent and update reward and done
                last_trans = trajectories[agent][-1]
                updated_trans = Transition(
                    last_trans.obs,
                    last_trans.action,
                    last_trans.log_prob,
                    rewards[agent],
                    dones[agent],
                    last_trans.value
                )
                trajectories[agent][-1] = updated_trans
            
            # Update observations
            last_obs = next_obs
            
            # Check for episode termination
            if dones["__all__"]:
                break
                
        # Get last values for all agents
        last_values = {}
        for i, agent in enumerate(self.env.agents):
            agent_state = self.agent_states[i]
            _, last_values[agent] = agent_state.apply_fn(agent_state.params, last_obs[agent])
            
        # Stack trajectories for each agent
        stacked_trajectories = {}
        for agent in self.env.agents:
            if trajectories[agent]:  # Check if trajectory is non-empty
                stacked_trajectories[agent] = Transition(
                    *map(lambda x: jnp.stack(x), zip(*trajectories[agent]))
                )
            
        return stacked_trajectories, last_values, last_obs

    def train(self):
        """Train all agents independently"""
        key = jax.random.PRNGKey(0)
        
        for update in range(self.num_updates):
            key, rollout_key = jax.random.split(key)
            
            # Collect trajectories
            trajectories, last_values, last_obs = self.collect_trajectories(rollout_key)
            
            # Process and update each agent
            for i, agent in enumerate(self.env.agents):
                if agent not in trajectories:
                    continue  # Skip if no data for this agent
                    
                traj = trajectories[agent]
                last_value = last_values[agent]
                
                # Compute GAE
                advs, returns = compute_gae(
                    traj.reward, traj.done, traj.value, last_value, 
                    self.gamma, self.lam
                )
                
                # Update agent
                # self.agent_states[i], loss, (actor_loss, critic_loss, entropy) = self.update_agent(
                #     self.agent_states[i], traj, advs, returns
                # )
                N = traj.obs.shape[0]
                for epoch in range(self.num_epochs):
                    key, perm_key = jax.random.split(key)
                    perm = jax.random.permutation(perm_key, N)
                    for start in range(0, N, self.batch_size):
                        mb_idx = perm[start:start+self.batch_size]
                        mb_traj = jax.tree_util.tree_map(lambda x: x[mb_idx], traj)
                        mb_advs = advs[mb_idx]
                        mb_returns = returns[mb_idx]
                        self.agent_states[i], loss, _ = self.update_agent(
                            self.agent_states[i], mb_traj, mb_advs, mb_returns
                        )
            
            # Logging
            if update % 10 == 0:
                returns = {agent: trajectories[agent].reward.sum() for agent in trajectories}
                avg_return = sum(returns.values()) / len(returns)
                print(f"Update {update}, average return: {avg_return:.2f}")
                
        print("Training done.")
        
        return self.agent_states

# Usage
if __name__ == "__main__":
    from home_battery_env import HomeBatteryEnv
    
    # Create environment with multiple agents
    num_agents = 1
    hours = 24
    dt = 1  # 1 hour interval

    env = HomeBatteryEnv(num_agents=num_agents, dt=dt, hours=hours)
    
    # Create and train IPPO
    ippo = IPPO(env, 
                num_agents=num_agents, 
                num_updates=1000,
                num_steps=256,
                batch_size=64,
                num_epochs=10,
                gamma=0.99999)
    trained_states = ippo.train()
    
    # Test trained policies
    key = jax.random.PRNGKey(42)
    obs, state = env.reset(key)
    
    # Rollout with trained policy for visualization
    soc_hist = []
    power_hist = []
    reward_hist = []
    solar_hist = []
    demand_hist = []
    
    for t in range(env.episode_length):
        actions = {}
        for i, agent in enumerate(env.agents):
            pi, _ = trained_states[i].apply_fn(trained_states[i].params, obs[agent])
            key, subkey = jax.random.split(key)
            actions[agent] = pi.mean()  # Use mean for deterministic policy in testing
        
        obs, state, rewards, dones, _ = env.step(key, state, actions)
        
        # Track agent 0 for visualization
        soc_hist.append(state["soc"][0])
        power_hist.append(actions["agent_0"][0] * env.max_power)
        reward_hist.append(rewards["agent_0"])
        solar_hist.append(env.solar_profile[0, t])
        demand_hist.append(env.demand_profile[0, t])
        
        if dones["__all__"]:
            break
    
    # Plot results
    save_path = "ippo_rollout_plot.png"
    env._plot_rollout(soc_hist, power_hist, reward_hist, solar_hist, demand_hist, save_path=save_path)
    print(np.array(soc_hist))
    print(np.array(power_hist))