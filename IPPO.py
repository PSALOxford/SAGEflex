import jax
import jax.numpy as jnp
import numpy as np
from flax.training.train_state import TrainState
import optax
from flax import linen as nn
from flax.linen.initializers import orthogonal, constant
import distrax
from typing import NamedTuple, Sequence, Tuple
from functools import partial

# Define the ActorCritic network
class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        act_fn = nn.tanh if self.activation == "tanh" else nn.relu
        x = act_fn(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)))(x))
        x = act_fn(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)))(x))

        mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01))(x)
        log_std = self.param("log_std", nn.initializers.zeros, (self.action_dim,))
        pi = distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))

        v = act_fn(nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)))(x))
        v = nn.Dense(1, kernel_init=orthogonal(1.0))(v)
        return pi, jnp.squeeze(v, axis=-1)

# Rollout transition storage
class Transition(NamedTuple):
    obs: jnp.ndarray
    action: jnp.ndarray
    log_prob: jnp.ndarray
    reward: jnp.ndarray
    done: jnp.ndarray
    value: jnp.ndarray

# GAE computation
def compute_gae(rewards, dones, values, last_value, gamma=0.99, lam=0.95):
    T = rewards.shape[0]
    advantages = jnp.zeros_like(rewards)
    gae = 0.0
    for t in reversed(range(T)):
        next_value = last_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        gae = delta + gamma * lam * (1 - dones[t]) * gae
        advantages = advantages.at[t].set(gae)
    returns = advantages + values
    return advantages, returns

# PPO Training Loop
def train(env, num_updates=500, num_steps=96, gamma=0.99, lam=0.95, clip_eps=0.2, vf_coef=0.5, ent_coef=0.01, lr=3e-4):
    obs_dim = 4
    act_dim = 1
    key = jax.random.PRNGKey(0)

    model = ActorCritic(action_dim=act_dim)
    params = model.init(key, jnp.zeros((obs_dim,)))
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr))
    state = TrainState.create(apply_fn=model.apply, params=params, tx=tx)

    for update in range(num_updates):
        key, rollout_key = jax.random.split(key)
        obs, env_state = env.reset(rollout_key)

        traj = []
        for t in range(num_steps):
            obs_vec = obs["agent_0"]
            pi, value = model.apply(state.params, obs_vec)
            key, subkey = jax.random.split(key)
            action = pi.sample(seed=subkey)
            log_prob = pi.log_prob(action)
            act_dict = {"agent_0": action}
            obs_next, env_state, rewards, dones, _ = env.step(key, env_state, act_dict)

            traj.append(Transition(obs_vec, action, log_prob, rewards["agent_0"], dones["agent_0"], value))
            obs = obs_next
            if dones["__all__"]:
                break

        # Stack and compute GAE
        traj = Transition(*map(lambda x: jnp.stack(x), zip(*traj)))
        _, last_value = model.apply(state.params, obs["agent_0"])
        advs, returns = compute_gae(traj.reward, traj.done, traj.value, last_value, gamma, lam)

        # PPO Loss + Backprop
        def loss_fn(params):
            pi, value = model.apply(params, traj.obs)
            log_prob = pi.log_prob(traj.action)
            ratio = jnp.exp(log_prob - traj.log_prob)
            norm_adv = (advs - advs.mean()) / (advs.std() + 1e-8)

            # Actor loss
            unclipped = ratio * norm_adv
            clipped = jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps) * norm_adv
            loss_actor = -jnp.mean(jnp.minimum(unclipped, clipped))

            # Critic loss
            value_clipped = traj.value + (value - traj.value).clip(-clip_eps, clip_eps)
            vf_loss = 0.5 * jnp.mean(jnp.maximum(
                (value - returns) ** 2,
                (value_clipped - returns) ** 2
            ))

            # Entropy bonus
            entropy = pi.entropy().mean()
            total_loss = loss_actor + vf_coef * vf_loss - ent_coef * entropy
            return total_loss

        grads = jax.grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)

        if update % 10 == 0:
            print(f"Update {update}, return: {traj.reward.sum():.2f}")

    print("Training done.")

# Usage
if __name__ == "__main__":
    from home_battery_env import HomeBatteryEnv  # Replace with your actual path
    env = HomeBatteryEnv(num_agents=1, dt=0.5, episode_length=96)
    train(env)
