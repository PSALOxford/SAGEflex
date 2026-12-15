# Benchmark methodology

Report the scientific workload and the measured boundary with any throughput
number, including steps per second.

## Separate benchmark classes

Kernel microbenchmark
: One device, network, or learner kernel after compilation. Useful for
  implementation comparisons; not end-to-end throughput.

End-to-end training
: Data construction, compilation, updates, validation, checkpoints, and local
  artifacts. State which parts are inside each timer.

Evaluation
: Policy loading, episode protocol, environment replay, and aggregation.

Scaling
: Vary one dimension such as agents, devices, parallel environments, horizon,
  or network size while holding the rest explicit.

Correctness/validation
: Numerical agreement, solver convergence, JAX transform compatibility, and
  artifact integrity. These are not performance scores.

Research outcome
: Return, economic cost, and each named constraint under a locked selection and
  test protocol. These are not implementation throughput.

## Required record

Every published row should bind:

- SAGEflex release and exact source commit/patch;
- config and resolved algorithm parameters;
- dataset identity and chronological split;
- environment, network, agent/device counts, horizon, and action space;
- hardware, driver, Python, JAX/jaxlib, compiler/backend, and core packages;
- compilation cache state, warm-up, repetitions, and seeds;
- compile time, steady execution time, and end-to-end wall time separately;
- memory definition and measurement source;
- aggregation rule and failed/pruned run treatment;
- exact reproduction command and machine-readable raw output.

Environment throughput for a synchronous rollout is

$$
\frac{\text{updates}\times B\times T}{\text{measured steady seconds}},
$$

where `B=num_parallel_envs` and `T=steps_per_environment_per_update`. State whether
optimization work is included; otherwise the number cannot be compared.

## Checked-in evidence

The architecture benchmark recorder validates its JSON schema, clean source,
lockfile, numerical environment, runtime identity, hashes, and canonical
command. The science exporter also binds sweep selection, per-seed run
bundles, held-out reports, policy hashes, and constraint coverage. The rendered
tables are generated views; JSON is the source of truth.

Do not overwrite historical records to make them look current. Regenerate a
new record after semantic, source, dependency, hardware, or protocol changes.

```{toctree}
:hidden:
:maxdepth: 1

../how-to/validate-extension
../how-to/add-benchmark
```
