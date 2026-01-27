"RL IPPO algorithm"

import jax
import wandb
import jax.numpy as jnp
import jax.experimental
from functools import partial
import optax
from flax import core, struct
from flax.training.train_state import TrainState
from jaxmarl.wrappers.baselines import LogWrapper  # use the LogWrapper from jaxmarl
from typing import Any

from ..registry import make_env
from ..types import Transition
from ..models.actor_critic import ActorCritic
from .util import batchify, linear_schedule, unbatchify, gae
from .algorithm import Algorithm, AlgorithmState


class IPPORolloutState(struct.PyTreeNode):
    "Runner state of the IPPO algorithm"
    params: core.FrozenDict[str, Any] = struct.field(pytree_node=True)
    env_state: struct.dataclass = struct.field(pytree_node=True)
    obsv: dict[str, jnp.ndarray] = struct.field(pytree_node=True)
    rng: jnp.ndarray = struct.field(pytree_node=True)

    def next_rng(self):
        rng, _rng = jax.random.split(self.rng)
        return _rng, self.replace(rng=rng)


class IPPOState(AlgorithmState):
    "Update state of IPPO algorithm"
    rollout_state: IPPORolloutState = struct.field(pytree_node=True)
    rng: jax.Array = struct.field(pytree_node=True)


class IPPO(Algorithm):

    def __init__(self, config: dict, callbacks=None):
        super().__init__(config, callbacks)
        self.env = LogWrapper(make_env(config))
        self.network = ActorCritic(
            self.env.action_spaces[self.env.agents[0]].n,
            activation=self.config.get("ACTIVATION", "tanh"),
            hidden_dim=self.config.get("HIDDEN_DIM", 16),
        )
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

    def _create_optax_state(self) -> TrainState:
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

    def _create_init_rollout_state(self, params) -> IPPORolloutState:
        rng = self._next_rng()
        init_obs, env_state = self._init_env(rng)
        return IPPORolloutState(params, env_state, init_obs, self._next_rng())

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

    def _env_step(
        self, rollout_state: IPPORolloutState, _
    ) -> tuple[IPPORolloutState, Transition]:
        obs_batch = batchify(
            rollout_state.obsv, self.env.agents, self.config["NUM_ACTORS"]
        )

        # SELECT ACTION
        rng, _rng = jax.random.split(rollout_state.rng)
        pi, value = self.network.apply(rollout_state.params, obs_batch)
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
            rollout_state.env_state,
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
        rollout_state = rollout_state.replace(
            env_state=env_state,
            obsv=obsv,
            rng=rng,
        )
        return rollout_state, transition

    def _collect_trajectories(
        self, rollout_state: IPPORolloutState
    ) -> tuple[IPPORolloutState, Transition]:
        _, rollout_state = rollout_state.next_rng()
        rollout_state, traj_batch = jax.lax.scan(
            self._env_step, rollout_state, None, self.config["NUM_STEPS"]
        )
        return rollout_state, traj_batch

    def _compute_advantages(self, rollout_state: IPPORolloutState, traj_batch):
        last_obs_batch = batchify(
            rollout_state.obsv, self.env.agents, self.config["NUM_ACTORS"]
        )
        _, last_val = self.network.apply(
            rollout_state.params, last_obs_batch
        )
        gamma = jnp.asarray(self.config["GAMMA"], dtype=last_val.dtype)
        lam = jnp.asarray(self.config["GAE_LAMBDA"], dtype=last_val.dtype)
        return gae(
            traj_batch, last_val, gamma, lam
        )

    def initialise(self) -> AlgorithmState:
        self._create_init_network_states()
        optax_state = self._create_optax_state()
        rollout_state = self._create_init_rollout_state(optax_state.params)
        return IPPOState(
            training_iteration=0,
            optax_state=optax_state,
            rollout_state=rollout_state,
            rng=self._next_rng(),
        )

    def _update_epoch(
        self, batch: tuple, ippo_state: IPPOState, _
    ) -> tuple[IPPOState, dict]:
        def _update_minbatch(optax_state, batch_info):
            traj_batch, advantages, targets = batch_info
            grad_fn = jax.value_and_grad(self._loss_fn, has_aux=True)
            total_loss, grads = grad_fn(
                optax_state.params, traj_batch, advantages, targets
            )
            optax_state = optax_state.apply_gradients(grads=grads)

            loss_info = {
                "total_loss": total_loss[0],
                "actor_loss": total_loss[1][1],
                "critic_loss": total_loss[1][0],
                "entropy": total_loss[1][2],
                "ratio": total_loss[1][3],
            }

            return optax_state, loss_info

        rng, _rng = jax.random.split(ippo_state.rng)
        batch_size = self.config["MINIBATCH_SIZE"] * self.config["NUM_MINIBATCHES"]
        assert batch_size == self.config["NUM_STEPS"] * self.config["NUM_ACTORS"], (
            "batch size must be equal to number of steps * number of actors"
        )
        permutation = jax.random.permutation(_rng, batch_size)
        batch = jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[2:]), batch)
        shuffled_batch = jax.tree.map(lambda x: jnp.take(x, permutation, axis=0), batch)
        minibatches = jax.tree.map(
            lambda x: jnp.reshape(
                x, [self.config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])
            ),
            shuffled_batch,
        )
        optax_state, loss_info = jax.lax.scan(
            _update_minbatch, ippo_state.optax_state, minibatches
        )
        ippo_state = ippo_state.replace(optax_state=optax_state, rng=rng)
        return ippo_state, loss_info

    def _training_iteration(
        self, ippo_state: IPPOState, _
    ) -> tuple[IPPOState, dict]:#
        rollout_state = ippo_state.rollout_state.replace(params=ippo_state.optax_state.params)
        rollout_state, traj_batch = self._collect_trajectories(rollout_state)
        advantages, targets = self._compute_advantages(rollout_state, traj_batch)

        ippo_state = ippo_state.replace(
            rollout_state=rollout_state,
            rng=rollout_state.rng,
        )
        batch = (traj_batch, advantages, targets)
        ippo_state, loss_info = jax.lax.scan(
            lambda ippo_state, _: self._update_epoch(batch, ippo_state, _),
            ippo_state,
            length=self.config["UPDATE_EPOCHS"]
        )
        ippo_state = ippo_state.replace(
            training_iteration=ippo_state.training_iteration + 1
        )

        metric = traj_batch.info
        r0 = {"ratio0": loss_info["ratio"][0, 0].mean()}
        loss_info = jax.tree.map(lambda x: x.mean(), loss_info)
        metric = jax.tree.map(lambda x: x.mean(), metric)
        metric = {**metric, **loss_info, **r0}

        return ippo_state, metric
