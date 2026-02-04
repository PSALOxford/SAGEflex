import sys
import os

# os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={112}"
# os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=112"
# os.environ["JAX_PLATFORM_NAME"] = "cpu" # force using CPU for better memory capacity, can be changed to "gpu" if GPU is available and has enough memory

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

import custom_registration # Ensure custom environments are registered before importing jaxmarl
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, NamedTuple, Any
from flax.training.train_state import TrainState
import distrax
import jaxmarl
# We need to make sure jaxmarl knows about it. Assuming you've set it up as discussed earlier.
from jaxmarl.wrappers.baselines import LogWrapper # use the LogWrapper from jaxmarl
import matplotlib.pyplot as plt
import hydra
from omegaconf import OmegaConf
import wandb
from flax.training import checkpoints
import time


print(f"JAX Backend: {jax.lib.xla_bridge.get_backend().platform}")
print(f"Devices: {jax.devices()}")


# --- CHANGE START ---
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
            16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), dtype=jnp.float32, param_dtype=jnp.float32
        )(x)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0), dtype=jnp.float32, param_dtype=jnp.float32
        )(actor_mean)
        actor_logt_std = self.param('log_std', nn.initializers.constant(self.init_log_std), (self.action_dim,), jnp.float32)
        pi = distrax.MultivariateNormalDiag(loc=actor_mean, scale_diag=jnp.exp(actor_logt_std))

        critic = nn.Dense(
            16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0), dtype=jnp.float32, param_dtype=jnp.float32
        )(x)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0), dtype=jnp.float32, param_dtype=jnp.float32)(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1)
    
class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray

def batchify(x: dict, agent_list, num_actors):
    max_dim = max([x[a].shape[-1] for a in agent_list])
    def pad(z, length):
        return jnp.concatenate([z, jnp.zeros(z.shape[:-1] + [length - z.shape[-1]], dtype=jnp.float32)], -1)

    x = jnp.stack([x[a] if x[a].shape[-1] == max_dim else pad(x[a]) for a in agent_list])
    return x.reshape((num_actors, -1))

def unbatchify(x: jnp.ndarray, agent_list, num_envs, num_actors):
    x = x.reshape((num_actors, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}

def make_train(config):
    env = jaxmarl.make(config["ENV_NAME"], **config["ENV_KWARGS"])
    config["NUM_ACTORS"] = env.num_agents * config["NUM_ENVS"]

    num_single_step_data = config['NUM_ACTORS'] * config['NUM_MINIBATCHES']
    config['TOTAL_BATCH_SIZE'] = num_single_step_data * max(config['TARGET_TOTAL_BATCH_SIZE'] // num_single_step_data, 1)
    config['NUM_STEPS'] = config['TOTAL_BATCH_SIZE'] // config["NUM_ACTORS"] # the number of steps per environment per update
    config["NUM_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )

    # print NUM_STEPS and prompt warning if this is smaller than the environment episode length
    jax.debug.print(f"\n*******************************************************")
    episode_length = env.episode_length
    jax.debug.print(f"The agents will update every {config['NUM_STEPS']} steps of interaction per environment.")
    jax.debug.print(f"The environment episode length is {episode_length} steps.")
    if config["NUM_STEPS"] < episode_length:
        jax.debug.print("*** Warning: NUM_STEPS is smaller than the environment episode length. Consider increasing NUM_STEPS for better performance!!!")
    jax.debug.print(f"*******************************************************\n")

    config["MINIBATCH_SIZE"] = (
        config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )
    
    env = LogWrapper(env)
    
    def linear_schedule(count):
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / config["NUM_UPDATES"]
        return config["LR"] * frac

    def train(rng):

        # INIT NETWORK
        network = ActorCritic(env.action_space(env.agents[0]).shape[0], activation=config["ACTIVATION"], init_log_std=config["INIT_LOG_STD"])
        rng, _rng = jax.random.split(rng)
        init_x = jnp.zeros(env.observation_space(env.agents[0]).shape, dtype=jnp.float32)
        network_params = network.init(_rng, init_x)
        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(optax.clip_by_global_norm(config["MAX_GRAD_NORM"]), optax.adam(config["LR"], eps=1e-5))

        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )
        
        # INIT ENV
        rng, _rng = jax.random.split(rng)
        reset_rng = jax.random.split(_rng, config["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset)(reset_rng)
        # set the initial env_state data_idx to zero, enforcing all parallel envs to start from day 0
        # env_state = env_state.replace(env_state=env_state.env_state.replace(data_idx=jnp.zeros((config["NUM_ENVS"],), dtype=jnp.int32)))
        
        # TRAIN LOOP
        def _update_step(runner_state, unused):
            # COLLECT TRAJECTORIES
            def _env_step(runner_state, unused):
                train_state, env_state, last_obs, rng = runner_state

                obs_batch = batchify(last_obs, env.agents, config["NUM_ACTORS"])
                # SELECT ACTION
                rng, _rng = jax.random.split(rng)
                
                pi, value = network.apply(train_state.params, obs_batch)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                env_act = unbatchify(action, env.agents, config["NUM_ENVS"], env.num_agents)

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                rng_step = jax.random.split(_rng, config["NUM_ENVS"])
                obsv, env_state, reward, done, info = jax.vmap(env.step)(
                    rng_step, env_state, env_act,
                )
                # jax.debug.print("done={d}, t={t}, data_idx={data_idx}", d=done["__all__"], t=env_state.env_state.t, data_idx=env_state.env_state.data_idx)

                info = jax.tree.map(lambda x: x.reshape((config["NUM_ACTORS"])), info)
                transition = Transition(
                    batchify(done, env.agents, config["NUM_ACTORS"]).squeeze(),
                    action,
                    value,
                    batchify(reward, env.agents, config["NUM_ACTORS"]).squeeze(),
                    log_prob,
                    obs_batch,
                    info,
                )
                runner_state = (train_state, env_state, obsv, rng)
                return runner_state, transition

            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, None, config["NUM_STEPS"]
            )
            
            # CALCULATE ADVANTAGE
            train_state, env_state, last_obs, rng = runner_state
            last_obs_batch = batchify(last_obs, env.agents, config["NUM_ACTORS"])
            _, last_val = network.apply(train_state.params, last_obs_batch)

            def _calculate_gae(traj_batch, last_val):
                def _get_advantages(gae_and_next_value, transition):
                    gae, next_value = gae_and_next_value
                    done, value, reward = (
                        transition.done,
                        transition.value,
                        transition.reward,
                    )
                    delta = reward + config["GAMMA"] * next_value * (1 - done) - value
                    gae = (
                        delta
                        + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
                    )
                    return (gae, value), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val, dtype=jnp.float32), last_val),
                    traj_batch,
                    reverse=True,
                    unroll=8,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val)
            
            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, traj_batch, gae, targets):
                        # RERUN NETWORK
                        pi, value = network.apply(params, traj_batch.obs)
                        log_prob = pi.log_prob(traj_batch.action)

                        # CALCULATE VALUE LOSS
                        value_pred_clipped = traj_batch.value + (
                            value - traj_batch.value
                        ).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
                        value_losses = jnp.square(value - targets)
                        value_losses_clipped = jnp.square(value_pred_clipped - targets)
                        value_loss = (
                            0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()
                        )

                        # CALCULATE ACTOR LOSS
                        ratio = jnp.exp(log_prob - traj_batch.log_prob)
                        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_actor1 = ratio * gae
                        loss_actor2 = (
                            jnp.clip(
                                ratio,
                                1.0 - config["CLIP_EPS"],
                                1.0 + config["CLIP_EPS"],
                            )
                            * gae
                        )
                        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
                        loss_actor = loss_actor.mean()
                        entropy = pi.entropy().mean()

                        total_loss = (
                            loss_actor
                            + config["VF_COEF"] * value_loss
                            - config["ENT_COEF"] * entropy
                        )
                        return total_loss, (value_loss, loss_actor, entropy, ratio)

                    grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                    total_loss, grads = grad_fn(
                        train_state.params, traj_batch, advantages, targets
                    )
                    train_state = train_state.apply_gradients(grads=grads)
                    
                    loss_info = {
                        "total_loss": total_loss[0],
                        "actor_loss": total_loss[1][1],
                        "critic_loss": total_loss[1][0],
                        "entropy": total_loss[1][2],
                        "ratio": total_loss[1][3],
                    }
                    
                    return train_state, loss_info

                train_state, traj_batch, advantages, targets, rng = update_state
                rng, _rng = jax.random.split(rng)
                batch_size = config["MINIBATCH_SIZE"] * config["NUM_MINIBATCHES"]
                assert (
                    batch_size == config["NUM_STEPS"] * config["NUM_ACTORS"]
                ), "batch size must be equal to number of steps * number of actors"
                permutation = jax.random.permutation(_rng, batch_size)
                batch = (traj_batch, advantages, targets)
                batch = jax.tree.map(
                    lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
                )
                shuffled_batch = jax.tree.map(
                    lambda x: jnp.take(x, permutation, axis=0), batch
                )
                minibatches = jax.tree.map(
                    lambda x: jnp.reshape(
                        x, [config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])
                    ),
                    shuffled_batch,
                )
                train_state, loss_info = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                update_state = (train_state, traj_batch, advantages, targets, rng)
                return update_state, loss_info

            def callback(metric):
                wandb.log(
                    metric
                )

            update_state = (train_state, traj_batch, advantages, targets, rng)
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            metric = traj_batch.info
            rng = update_state[-1]

            # Log metrics
            r0 = {"ratio0": loss_info["ratio"][0,0].mean()}
            # jax.debug.print('ratio0 {x}', x=r0["ratio0"])
            loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
            metric = jax.tree.map(lambda x: x.mean(), metric)
            metric = {**metric, **loss_info, **r0}
            # the return needs to be updated to be the average of those actual episode returns
            returns = traj_batch.info["returned_episode_returns"]
            mask = traj_batch.info["returned_episode"]
            metric["returned_episode_returns"] = (returns * mask).sum() / (mask.sum() + 1e-9)

            jax.experimental.io_callback(callback, None, metric)
            runner_state = (train_state, env_state, last_obs, rng)
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (train_state, env_state, obsv, _rng)
        runner_state, metric = jax.lax.scan(
            _update_step, runner_state, None, config["NUM_UPDATES"]
        )
        return {"runner_state": runner_state, "metrics": metric}

    return train


# --- CHANGE START ---
# update the config path and name to match your new configuration file ippo_ff_hems_c_network
@hydra.main(version_base=None, config_path=".", config_name="ippo_ff_hems_c_network")
# --- CHANGE END ---
def main(config):
    config = OmegaConf.to_container(config) 
    # set to train mode
    config["ENV_KWARGS"]["mode"] = "train"

    wandb.init(
        entity=config["ENTITY"],
        project=config["PROJECT"],
        tags=["IPPO", "FF", "HEMS"], # add a new tag
        config=config,
        mode=config["WANDB_MODE"],
    )

    rng = jax.random.PRNGKey(config["SEED"])
    rngs = jax.random.split(rng, config["NUM_SEEDS"])    

    # record the training time
    start_time = time.time()
    train_jit = jax.jit(make_train(config))
    out = jax.vmap(train_jit)(rngs)
    print(f'\n******************************************************')
    jax.tree_util.tree_map(lambda x: x.block_until_ready(), out)
    print(f"Training completed in {time.time() - start_time:.2f} seconds, the number of env interaction steps is {config['TOTAL_TIMESTEPS']}.")
    print(f'******************************************************\n')

    # save the trained model
    final_runner_state_seed0 = jax.tree_util.tree_map(lambda x: x[0], out["runner_state"])
    final_train_state = final_runner_state_seed0[0]
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 1. get the relative save path from the config
    relative_save_path = config.get("SAVE_PATH", "models/hems_network_ppo")
    
    # 2. convert the relative path to an absolute path
    absolute_save_path = os.path.abspath(relative_save_path)
    os.makedirs(absolute_save_path, exist_ok=True) # make sure the directory exists

    # 3. save the model parameters
    checkpoints.save_checkpoint(ckpt_dir=absolute_save_path, 
                                target=final_train_state.params, 
                                step=int(config["TOTAL_TIMESTEPS"]), # step should be an integer
                                overwrite=True)
    
    print(f"\nModel parameters from the first seed saved to: {absolute_save_path}")


    # plotting the results
    plt.figure(figsize=(8, 5))
    plt.plot(out["metrics"]["returned_episode_returns"].mean(axis=0))
    plt.savefig(f"ippo_ff_{config['ENV_NAME']}.png")
    plt.xlabel("Updates")
    plt.ylabel("Returns")
    plt.title(f"IPPO-FF on {config['ENV_NAME']}")
    print(f"Plot saved to ippo_ff_{config['ENV_NAME']}.png")
    # plt.show()

from jax import config
if __name__ == "__main__":
    # config.update("jax_disable_jit", True) # for debugging
    main()