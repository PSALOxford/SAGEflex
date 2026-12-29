# Compiled execution

`sageflex.train` compiles rollout and learning together using `jax.jit`.
The environment and the learning algorithm can be defined independently
and still run as a single JAX program.

:::{figure} /_static/paper/training-flow.svg
:width: 100%
:class: sf-paper sf-flow
:alt: Data and configuration enter the experiment. The learner updates a policy, and evaluation replays a saved policy.

The CPU manages validation and saves metrics, checkpoints and experiment
metadata. Training can resume from a checkpoint.
:::

## One training update

Within each update, `jax.lax.scan` advances the rollout with fixed policy
parameters. The learner then uses the collected trajectory to update the
policy parameters. Within each GPU, `jax.vmap` batches compatible policies
and environments.

The first call compiles the program and runs a warm-up update. SAGEflex
discards that update and reports compilation and warm-up time separately.
Changing the device layout, episode length or number of parallel environments
can trigger recompilation.

## Across GPUs

By default, training uses one device. With [multiple local GPUs](../training.md#split-environments-across-local-gpus),
SAGEflex distributes complete environments using `jax.shard_map` and
combines gradients before the optimiser step. Each GPU holds a copy of
the network, policy parameters and optimiser state.

`num_parallel_envs` sets the total number of parallel environments across
the selected GPUs. The order of floating-point reductions can vary with
the number of GPUs, even with the same seeds.

[Training throughput](../reproducibility/index.md#training-throughput) ·
[Million-agent experiment](../reproducibility/index.md#fleet-control)
