"RL IPPO algorithm"

import os
import time
from typing import Sequence

import jax
import jax.numpy as jnp
from jaxmarl.environments import MultiAgentEnv
import numpy as np
import optax
import distrax
import jaxmarl
import wandb
import hydra
import flax.linen as nn
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
import flax.linen as nn
from flax import struct
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
from flax.training import checkpoints
from jaxmarl.wrappers.baselines import LogWrapper  # use the LogWrapper from jaxmarl

from ..envs import make_env, make_network
from ..types import Transition
from .util import batchify, linear_schedule, unbatchify


class IPPORunnerState(struct.PyTreeNode):
    "Runner state of the IPPO algorithm"

    training_iteration: int
    train_state: TrainState = struct.field(pytree_node=True)
    env_state: struct.dataclass = struct.field(pytree_node=True)
    obsv: dict[str, jnp.ndarray] = struct.field(pytree_node=True)
    rng: jnp.ndarray = struct.field(pytree_node=True)


class IPPOUpdateState(struct.PyTreeNode):
    "Update state of IPPO algorithm"

    train_state: TrainState = struct.field(pytree_node=True)
    traj_batch: Transition = struct.field(pytree_node=True)
    advantages: jnp.ndarray = struct.field(pytree_node=True)
    targets: jnp.ndarray = struct.field(pytree_node=True)
    rng: jnp.ndarray = struct.field(pytree_node=True)


class IPPO:
    def __init__(self, config: dict):
        self.config = config
        self.env = LogWrapper(make_env(config))
        self.network = make_network(config)
        self.rng = jax.random.PRNGKey(config["SEED"])
        config["NUM_ACTORS"] = self.env.num_agents * config["NUM_ENVS"]
        config["NUM_UPDATES"] = (
            config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
        )
        config["MINIBATCH_SIZE"] = (
            config["NUM_ACTORS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
        )
        self.learning_rate = linear_schedule(config)

    def _next_rng(self, n: int = 1):
        self.rng, _rng = jax.random.split(self.rng)
        if n <= 1:
            return _rng
        return jax.random.split(_rng, n)

    def _create_init_network_states(self):
        "Returns initial network parameters"
        _rng = self._next_rng()
        init_x = jnp.zeros(self.env.observation_space(self.env.agents[0]).shape)
        return self.network.init(_rng, init_x)

    def _create_optimisers(self) -> TrainState:
        network_params = self._create_init_network_states()
        if self.config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(self.config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=self.learning_rate, eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(self.config["MAX_GRAD_NORM"]),
                optax.adam(self.config["LR"], eps=1e-5),
            )

        return TrainState.create(
            apply_fn=self.network.apply,
            params=network_params,
            tx=tx,
        )

    def _init_env(self, rng):
        reset_rng = jax.random.split(rng, self.config["NUM_ENVS"])
        init_obs, env_state = jax.vmap(self.env.reset)(reset_rng)
        return init_obs, env_state

    def _create_init_runner_state(self) -> IPPORunnerState:
        train_state = self._create_optimisers()
        rng = self._next_rng()
        init_obs, env_state = self._init_env(rng)
        return IPPORunnerState(0, train_state, env_state, init_obs, self._next_rng())

    def _loss_fn(self, params, traj_batch, gae, targets):
        # RERUN NETWORK
        pi, value = self.network.apply(params, traj_batch.obs)
        log_prob = pi.log_prob(traj_batch.action)

        # CALCULATE VALUE LOSS
        value_pred_clipped = traj_batch.value + (value - traj_batch.value).clip(
            -self.config["CLIP_EPS"], self.config["CLIP_EPS"]
        )
        value_losses = jnp.square(value - targets)
        value_losses_clipped = jnp.square(value_pred_clipped - targets)
        value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

        # CALCULATE ACTOR LOSS
        ratio = jnp.exp(log_prob - traj_batch.log_prob)
        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
        loss_actor1 = ratio * gae
        loss_actor2 = (
            jnp.clip(
                ratio,
                1.0 - self.config["CLIP_EPS"],
                1.0 + self.config["CLIP_EPS"],
            )
            * gae
        )
        loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
        loss_actor = loss_actor.mean()
        entropy = pi.entropy().mean()

        total_loss = (
            loss_actor
            + self.config["VF_COEF"] * value_loss
            - self.config["ENT_COEF"] * entropy
        )
        return total_loss, (value_loss, loss_actor, entropy, ratio)

    # TRAIN LOOP
    def _collect_trajectories(
        self, runner_state: IPPORunnerState
    ) -> tuple[IPPORunnerState, Transition]:
        def _env_step(
            runner_state: IPPORunnerState,
        ) -> tuple[IPPORunnerState, Transition]:
            obs_batch = batchify(
                runner_state.obsv, self.env.agents, self.config["NUM_ACTORS"]
            )

            # SELECT ACTION
            rng, _rng = jax.random.split(runner_state.rng)
            pi, value = self.network.apply(runner_state.train_state.params, obs_batch)
            action = pi.sample(seed=_rng)
            log_prob = pi.log_prob(action)
            env_act = unbatchify(
                action, self.env.agents, self.config["NUM_ENVS"], self.env.num_agents
            )

            # STEP ENV
            rng, _rng = jax.random.split(rng)
            rng_step = jax.random.split(_rng, self.config["NUM_ENVS"])
            obsv, env_state, reward, done, info = jax.vmap(self.env.step)(
                rng_step,
                runner_state.env_state,
                env_act,
            )

            info = jax.tree.map(lambda x: x.reshape((self.config["NUM_ACTORS"])), info)
            transition = Transition(
                batchify(done, self.env.agents, self.config["NUM_ACTORS"]).squeeze(),
                action,
                value,
                batchify(reward, self.env.agents, self.config["NUM_ACTORS"]).squeeze(),
                log_prob,
                obs_batch,
                info,
            )
            # TODO: check if train state really should not be updated here!
            runner_state = runner_state.replace(
                train_state=runner_state.train_state,
                env_state=env_state,
                obsv=obsv,
                rng=rng,
            )
            return runner_state, transition

        runner_state, traj_batch = jax.lax.scan(
            _env_step, runner_state, None, self.config["NUM_STEPS"]
        )
        return runner_state, traj_batch

    def _compute_advantages(self, runner_state: IPPORunnerState, traj_batch):
        last_obs_batch = batchify(
            runner_state.obsv, self.env.agents, self.config["NUM_ACTORS"]
        )
        _, last_val = self.network.apply(
            runner_state.train_state.params, last_obs_batch
        )

        def _calculate_gae(traj_batch, last_val):
            def _get_advantages(gae_and_next_value, transition):
                gae, next_value = gae_and_next_value
                done, value, reward = (
                    transition.done,
                    transition.value,
                    transition.reward,
                )
                delta = reward + self.config["GAMMA"] * next_value * (1 - done) - value
                gae = (
                    delta
                    + self.config["GAMMA"]
                    * self.config["GAE_LAMBDA"]
                    * (1 - done)
                    * gae
                )
                return (gae, value), gae

            _, advantages = jax.lax.scan(
                _get_advantages,
                (jnp.zeros_like(last_val), last_val),
                traj_batch,
                reverse=True,
                unroll=8,
            )
            return advantages, advantages + traj_batch.value  # advantages, targets

        return _calculate_gae(traj_batch, last_val)

    def setup(self) -> IPPORunnerState:
        self._create_init_network_states()
        return self._create_init_runner_state()

    def _update_epoch(
        self, update_state: IPPOUpdateState
    ) -> tuple[IPPOUpdateState, dict]:
        def _update_minbatch(train_state, batch_info):
            traj_batch, advantages, targets = batch_info
            grad_fn = jax.value_and_grad(self._loss_fn, has_aux=True)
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

        # train_state, traj_batch, advantages, targets, rng = update_state
        rng, _rng = jax.random.split(update_state.rng)
        batch_size = self.config["MINIBATCH_SIZE"] * self.config["NUM_MINIBATCHES"]
        assert batch_size == self.config["NUM_STEPS"] * self.config["NUM_ACTORS"], (
            "batch size must be equal to number of steps * number of actors"
        )
        permutation = jax.random.permutation(_rng, batch_size)
        batch = (update_state.traj_batch, update_state.advantages, update_state.targets)
        batch = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)
        shuffled_batch = jax.tree.map(lambda x: jnp.take(x, permutation, axis=0), batch)
        minibatches = jax.tree.map(
            lambda x: jnp.reshape(
                x, [self.config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])
            ),
            shuffled_batch,
        )
        train_state, loss_info = jax.lax.scan(
            _update_minbatch, update_state.train_state, minibatches
        )
        update_state = IPPOUpdateState(
            train_state,
            update_state.traj_batch,
            update_state.advantages,
            update_state.targets,
            rng,
        )
        return update_state, loss_info

    def _training_iteration(
        self, runner_state: IPPORunnerState
    ) -> tuple[IPPORunnerState, dict]:
        reset_rng, runner_state = runner_state.next_rng()
        init_obs, env_state = self._init_env(self.config["NUM_ENVS"], reset_rng)
        rollout_state, traj_batch = self._collect_trajectories(runner_state)
        runner_state = runner_state.replace(
            train_state=rollout_state.train_state,
            env_state=rollout_state.env_state,
            obsv=rollout_state.obsv,
            rng=rollout_state.rng,
        )
        advantages, targets = self._compute_advantages(runner_state, traj_batch)
        init_update_state = IPPOUpdateState(
            runner_state.train_state, traj_batch, advantages, targets, runner_state.rng
        )
        update_state, loss_info = jax.lax.scan(
            self._update_epoch, init_update_state, length=self.config["UPDATE_EPOCHS"]
        )
        train_state = update_state.train_state
        metric = traj_batch.info
        rng = update_state.rng

        r0 = {"ratio0": loss_info["ratio"][0, 0].mean()}
        loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
        metric = jax.tree.map(lambda x: x.mean(), metric)
        metric = {**metric, **loss_info, **r0}
        jax.experimental.io_callback(callback, None, metric)

        runner_state = runner_state.replace(
            training_iteration=runner_state.training_iteration + 1,
            train_state=rollout_state.train_state,
            env_state=rollout_state.env_state,
            obsv=rollout_state.obsv,
            rng=rollout_state.rng,
        )
        return runner_state, metric

    @jax.jit
    def _train(self) -> IPPORunnerState:
        runner_state = self.setup()
        runner_state, _ = jax.lax.scan(
            lambda s, _: self._training_iteration(s),
            runner_state,
            length=self.config["NUM_UPDATES"],
        )
        return runner_state
