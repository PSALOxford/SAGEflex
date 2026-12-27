# Compiled execution

A simulation advances in time, while independent environments can run in
parallel. SAGEflex uses `scan` for successive steps and `vmap` for parallel
environments. It compiles the rollout and learner update with `jit`.

:::{figure} /_static/paper/training-flow.svg
:width: 100%
:class: sf-paper
:alt: Data and configuration enter the experiment. The learner updates a policy, and evaluation replays a saved policy.

The host reads the profiles and saves the run. The compiled program
works on arrays with fixed shapes.
:::

## Compilation versus execution

The first learner call traces Python control flow, lowers JAX programs, and
compiles them for the selected backend. The printed `JIT compilation and warm-up`
duration includes a discarded update. It is separate from the recorded
training updates. A short smoke experiment
can therefore spend most of its wall time compiling.

A new Python process normally compiles the program again. A compatible entry
in the JAX compilation cache can avoid this compilation.

## Shapes are part of an experiment

Agent count, device layout, observation/action dimensions, episode length,
network topology, `num_parallel_envs`, and many learner batch sizes affect
compiled shapes. Changing one can cause recompilation. Changing only array
values such as a PRNG key or current profile row does not.

Physical device execution uses exact-size homogeneous batches. SAGEflex does
not add universal padding to make unrelated device states fit one array.

## PyTrees and static structure

A PyTree is a nested container, such as a dictionary of arrays or a state record
containing arrays. Its individual arrays are called leaves.
An array's dtype specifies its number format, such as `float32`.

State, `TimeStep`, learner state, network state, and profile values are PyTrees.
When you use `jit`, `vmap`, or `scan`, keep the tree structure, leaf shapes, and
leaf dtypes fixed. A custom transition can update values. It cannot
conditionally add a dictionary key or change a state leaf's shape.

Build-time strings and Python classes select implementations before tracing.
The compiled hot path contains no config loading, registry lookup, file I/O,
host callback, or per-step object discovery.

Importing a numerical solver module does not change JAX precision. Constructing
a built-in distribution or transmission power-flow network explicitly enables
the process-wide x64 mode before its float64/complex128 solver arrays are
created. Copper-plate and public environment boundaries remain float32. The
training header and run metadata expose the resolved choice.

## Randomness

JAX randomness is explicit. Training, data order, validation, and evaluation
seeds have different meanings and are recorded separately. A custom stochastic
function must accept and split a PRNG key; global NumPy/Python random state must
not control compiled scientific behaviour.

Seeds do not change the validation boundary or the evaluation dataset. They may
change training episode iteration, physical reset samples, policy sampling, or
evaluation randomness according to the declared protocol.

## `jit`, `vmap`, and `scan`

- `jit` compiles the environment and learner entry points.
- `vmap` applies the same function across an array axis, like calling a
  function for each row. SAGEflex uses it for compatible environment,
  agent-network, and device batches.
- `scan` is a loop that passes state from one iteration to the next. SAGEflex
  uses it for rollout timesteps and repeated updates. State shapes stay fixed.

Python loops over build-time device plans are traced and unrolled; they are not
runtime dynamic dispatch.

## Environment-axis device placement

`training_device_ids` opts into a local device mesh. The global learner batch
retains its existing meaning; each device executes an equal subset of its
environments. `shard_map` keeps power-flow calls local, including foreign
cuDSS calls that do not have automatic partitioning rules. Parameters and
optimizer state remain replicated. JAX combines global gradients before
the algorithm's existing clipping and optimizer operations.

This does not partition a large network, parameter population or replay pool.
Those objects must still fit on each selected GPU. Changing mesh size requires
compilation and changes reduction order, not episode IDs or PRNG splitting.
Use matching devices for the JAX mesh. The [fleet study](../reproducibility/index.md#fleet-control)
uses this layout. It demonstrates capacity, not how throughput scales
with the number of GPUs. See [training](../training.md) for configuration.

## Host and device boundaries

Profile CSV parsing, certificate checks, config loading, checkpoint I/O,
logging, plotting, and artifact hashing are host work. Training chunks reduce
metrics on device and transfer them at explicit logging boundaries.
`log_each_update=True` deliberately adds synchronization and is not a normal
performance setting.

## Debugging

For a shape or tracing failure:

1. reproduce the smallest environment eagerly;
2. inspect `env.action_spec()` and the reset `TimeStep` shapes;
3. verify custom state and output dtypes are exact, usually float32/int32/bool;
4. run one transition under `jax.jit`;
5. only then add `vmap` or a learner rollout.

Do not catch a tracer error and convert the traced values to Python values.
Fix the shape, dtype, or control-flow rule that caused the error.

## Slow startup, OOM, and recompilation

### Converged power flow but non-finite action gradients

A converged forward solve does not guarantee a valid adjoint.
GradMA and GradMAP report corrections to the adjoint and rejected
rollouts [separately](../reproducibility/power-flow-solvers.md#skipped-environment-gradient-rows).

In a coupled environment, even a transmission-voltage objective backpropagates
through the distribution solver. Use the default native direct path in the
environment parameter block:

```python
distribution_power_flow="implicit_zbus",
distribution_linear_solver="native_lu",
```

This is the same public option for `DistNetEnv` and `TransDistNetEnv`; keep the
other physical and solver parameters unchanged while comparing alternatives.
The Krylov prototypes need better preconditioning and are not recommended
for speed. No solver choice guarantees every operating point. Check
finite differences away from clipping/constraint kinks. Do not enable a
silent fallback or loosen convergence checks to hide invalid gradients.

### Operational troubleshooting

Slow first call
: Compare the printed compilation time with training time. Reusing one process
  avoids compiling the same shape for every tiny experiment.

Unexpected recompilation
: Check for changing agent/device counts, horizon, action cardinalities,
  `num_parallel_envs`, minibatch shapes, or Python values marked static.

Out of memory
: Reduce `num_parallel_envs`, rollout length, replay capacity, network/problem
  size, or model width. `data_storage="disk"` reduces host profile storage; it
  does not shrink accelerator rollout or learner arrays.

GPU variation
: XLA autotuning and parallel reductions may change float32 accumulation order
  and amplify optimization differences. CPU is a useful lower-variance
  diagnostic reference, not a cross-platform bitwise guarantee. x64 alone
  does not make GPU kernels deterministic.

## Installation choice

Choose a [JAX backend](../installation.md#choose-a-backend) for CPU,
AMD GPU, NVIDIA GPU or TPU. The native solver does not need a CUDA library.
See [hardware and precision](sparse-power-flow.md#hardware-and-precision)
for the numerical requirements.
