"RL IPPO algorithm"

import jax
import jax.numpy as jnp
import jax.experimental
import optax
from flax import core, struct
from flax.training.train_state import TrainState
from typing import Any

from sageflex.envs.registry import make_env
from ..types import Transition
from ..models.actor_critic import ActorCritic, CategoricalHead, GaussianHead
from ..jaxmarl_util import LogWrapper
from ..jaxmarl_util.spaces import Box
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
        action_space = self.env.action_spaces[self.env.device_agents[0]]
        if isinstance(action_space, Box):
            import numpy as np
            action_head = GaussianHead(int(np.prod(action_space.shape)))
        else:
            action_head = CategoricalHead(action_space.n)

        self.network = ActorCritic(
            action_head=action_head,
            activation=self.config.get("ACTIVATION", "tanh"),
            hidden_dim=self.config.get("HIDDEN_DIM", 16),
        )
        self.rng = jax.random.PRNGKey(config["SEED"])
        config["NUM_ACTORS"] = self.env.num_devices * config["NUM_ENVS"]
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
        """Returns initial network parameters.

        In independent mode (``INDEPENDENT_PARAMS: true``) a separate
        parameter set is created for every agent; the returned pytree has
        a leading ``num_devices`` axis so it can be consumed directly by
        ``jax.vmap``.
        """
        init_x = jnp.zeros(self.env.observation_space(self.env.device_agents[0]).shape)
        if self.config.get("INDEPENDENT_PARAMS", False):
            _rngs = self._next_rng(self.env.num_devices)
            return jax.vmap(lambda rng: self.network.init(rng, init_x))(_rngs)
        _rng = self._next_rng()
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
            rollout_state.obsv, self.env.device_agents, self.config["NUM_ACTORS"]
        )

        # SELECT ACTION
        rng, _rng = jax.random.split(rollout_state.rng)
        if self.config.get("INDEPENDENT_PARAMS", False):
            # Reshape to (num_devices, NUM_ENVS, obs_dim) for per-agent forward pass.
            # batchify lays agents out contiguously: [agent0_envs, agent1_envs, ...].
            per_agent_obs = obs_batch.reshape(
                (self.env.num_devices, self.config["NUM_ENVS"], -1)
            )
            pi, value = jax.vmap(self.network.apply)(rollout_state.params, per_agent_obs)
            # pi batch shape: (num_devices, NUM_ENVS); value: (num_devices, NUM_ENVS)
            action = pi.sample(seed=_rng)        # (num_devices, NUM_ENVS)
            log_prob = pi.log_prob(action)        # (num_devices, NUM_ENVS)
            # Flatten back to (NUM_ACTORS, ...) for uniform Transition storage.
            action = action.reshape((self.config["NUM_ACTORS"],) + action.shape[2:])
            log_prob = log_prob.reshape(self.config["NUM_ACTORS"])
            value = value.reshape(self.config["NUM_ACTORS"])
        else:
            pi, value = self.network.apply(rollout_state.params, obs_batch)
            action = pi.sample(seed=_rng)
            log_prob = pi.log_prob(action)
        env_act = unbatchify(
            action, self.env.device_agents, self.config["NUM_ENVS"], self.env.num_devices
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
            batchify(done, self.env.device_agents, self.config["NUM_ACTORS"]).squeeze(),
            action,
            value,
            batchify(reward, self.env.device_agents, self.config["NUM_ACTORS"]).squeeze(),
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
        if self.config.get("INDEPENDENT_PARAMS", False):
            per_agent_obs = jnp.stack(
                [rollout_state.obsv[a] for a in self.env.device_agents]
            )  # (num_devices, NUM_ENVS, obs_dim)
            _, last_val = jax.vmap(self.network.apply)(
                rollout_state.params, per_agent_obs
            )  # (num_devices, NUM_ENVS)
            last_val = last_val.reshape(self.config["NUM_ACTORS"])
        else:
            last_obs_batch = batchify(
                rollout_state.obsv, self.env.device_agents, self.config["NUM_ACTORS"]
            )
            _, last_val = self.network.apply(rollout_state.params, last_obs_batch)
        gamma = jnp.asarray(self.config["GAMMA"], dtype=last_val.dtype)
        lam = jnp.asarray(self.config["GAE_LAMBDA"], dtype=last_val.dtype)
        return gae(traj_batch, last_val, gamma, lam)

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
        rng, _rng = jax.random.split(ippo_state.rng)
        ippo_state = ippo_state.replace(rng=rng)

        if self.config.get("INDEPENDENT_PARAMS", False):
            return self._update_epoch_independent(batch, ippo_state, _rng)

        # --- Shared params path ---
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

        batch_size = self.config["MINIBATCH_SIZE"] * self.config["NUM_MINIBATCHES"]
        assert batch_size == self.config["NUM_STEPS"] * self.config["NUM_ACTORS"], (
            "batch size must be equal to number of steps * number of actors"
        )
        permutation = jax.random.permutation(_rng, batch_size)
        flat_batch = jax.tree.map(
            lambda x: x.reshape((batch_size,) + x.shape[2:]), batch
        )
        shuffled_batch = jax.tree.map(
            lambda x: jnp.take(x, permutation, axis=0), flat_batch
        )
        minibatches = jax.tree.map(
            lambda x: jnp.reshape(
                x, [self.config["NUM_MINIBATCHES"], -1] + list(x.shape[1:])
            ),
            shuffled_batch,
        )
        optax_state, loss_info = jax.lax.scan(
            _update_minbatch, ippo_state.optax_state, minibatches
        )
        return ippo_state.replace(optax_state=optax_state), loss_info

    def _update_epoch_independent(
        self, batch: tuple, ippo_state: IPPOState, _rng: jax.Array
    ) -> tuple[IPPOState, dict]:
        """Per-agent update using stacked params and ``jax.vmap``.

        Each agent's minibatch is shuffled independently and its gradient
        is computed via a vmapped ``value_and_grad`` call.  A single
        ``apply_gradients`` then updates all stacked per-agent params at once.
        """
        num_devices = self.env.num_devices
        num_envs = self.config["NUM_ENVS"]
        num_steps = self.config["NUM_STEPS"]
        num_minibatches = self.config["NUM_MINIBATCHES"]
        per_agent_batch_size = num_steps * num_envs
        per_agent_mb_size = per_agent_batch_size // num_minibatches

        traj_batch, advantages, targets = batch

        # Reshape (NUM_STEPS, NUM_ACTORS, ...) -> (num_devices, per_agent_batch_size, ...)
        # batchify lays agents contiguously: rows 0..NUM_ENVS-1 = agent 0, etc.
        def _split_obs(x):
            s = x.shape  # (NUM_STEPS, NUM_ACTORS, obs_dim)
            return (
                x.reshape((s[0], num_devices, num_envs) + s[2:])
                .swapaxes(0, 1)
                .reshape((num_devices, per_agent_batch_size) + s[2:])
            )

        def _split_scalar(x):
            # x: (NUM_STEPS, NUM_ACTORS)
            return (
                x.reshape((num_steps, num_devices, num_envs))
                .swapaxes(0, 1)
                .reshape((num_devices, per_agent_batch_size))
            )

        agent_traj = Transition(
            done=_split_scalar(traj_batch.done),
            action=_split_scalar(traj_batch.action),
            value=_split_scalar(traj_batch.value),
            reward=_split_scalar(traj_batch.reward),
            log_prob=_split_scalar(traj_batch.log_prob),
            obs=_split_obs(traj_batch.obs),
            info=jax.tree.map(_split_scalar, traj_batch.info),
        )
        agent_advantages = _split_scalar(advantages)  # (num_devices, per_agent_batch_size)
        agent_targets = _split_scalar(targets)         # (num_devices, per_agent_batch_size)

        # Shuffle each agent's data independently.
        agent_rngs = jax.random.split(_rng, num_devices)  # (num_devices, 2)

        def _shuffle_agent(rng, traj_i, adv_i, tgt_i):
            perm = jax.random.permutation(rng, per_agent_batch_size)
            return (
                jax.tree.map(lambda x: jnp.take(x, perm, axis=0), traj_i),
                jnp.take(adv_i, perm, axis=0),
                jnp.take(tgt_i, perm, axis=0),
            )

        shuffled_traj, shuffled_adv, shuffled_tgt = jax.vmap(_shuffle_agent)(
            agent_rngs, agent_traj, agent_advantages, agent_targets
        )

        # Build minibatches: (num_devices, num_minibatches, per_agent_mb_size, ...)
        def _minibatch(x):
            s = x.shape  # (num_devices, per_agent_batch_size, ...)
            return x.reshape((num_devices, num_minibatches, per_agent_mb_size) + s[2:])

        mb_traj = jax.tree.map(_minibatch, shuffled_traj)
        mb_adv = shuffled_adv.reshape((num_devices, num_minibatches, per_agent_mb_size))
        mb_tgt = shuffled_tgt.reshape((num_devices, num_minibatches, per_agent_mb_size))

        # Transpose to (num_minibatches, num_devices, ...) so lax.scan iterates minibatches.
        mb_traj_t = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), mb_traj)
        mb_adv_t = jnp.swapaxes(mb_adv, 0, 1)
        mb_tgt_t = jnp.swapaxes(mb_tgt, 0, 1)

        def _update_minbatch_independent(optax_state, mb_data):
            mb_traj, mb_adv, mb_tgt = mb_data
            # Each field has leading num_devices dim; vmap grad over that axis.
            per_agent_grad_fn = jax.vmap(
                jax.value_and_grad(self._loss_fn, has_aux=True)
            )
            total_loss, grads = per_agent_grad_fn(
                optax_state.params, mb_traj, mb_adv, mb_tgt
            )
            # grads has the same stacked shape as optax_state.params -> one update call.
            optax_state = optax_state.apply_gradients(grads=grads)
            loss_info = {
                "total_loss": total_loss[0],   # (num_devices,)
                "actor_loss": total_loss[1][1],
                "critic_loss": total_loss[1][0],
                "entropy": total_loss[1][2],
                "ratio": total_loss[1][3],
            }
            return optax_state, loss_info

        optax_state, loss_info = jax.lax.scan(
            _update_minbatch_independent,
            ippo_state.optax_state,
            (mb_traj_t, mb_adv_t, mb_tgt_t),
        )
        return ippo_state.replace(optax_state=optax_state), loss_info

    def _training_iteration(
        self, ippo_state: IPPOState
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
