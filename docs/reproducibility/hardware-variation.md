# Numerical variation across hardware

Identical source, data, and seeds define the same experiment protocol, but they
do not promise bitwise-identical training curves on every accelerator.

## Why curves can diverge

SAGEflex uses float32 for public runtime physics and learning. Parallel
reductions are not associative in floating-point arithmetic, and XLA may pick
different fusion, reduction, or GEMM implementations after autotuning. A small
early difference changes an optimizer update, then future actions and sampled
states; reinforcement learning can amplify it into visibly different curves.

This is distinct from unseeded randomness. Training, data-order, validation,
and evaluation seeds remain explicit and keep separate meanings. It is also
distinct from changing the initial episode: fixed profile membership can still
combine with reset perturbations and policy sampling.

JAX-facing seeds (`seed`, `evaluation_seed`, `validation_seeds`, sweep
`train_seeds`, and CLI evaluation seeds) must fit in `0`–`2**32 - 1`.
Larger values can alias another seed when x64 is disabled and produce a
different key when x64 is enabled. Configuration loading rejects them before
training. NumPy data-order, profile-assignment and sweep-sampler seeds retain
their non-negative integer domain.

## Practical protocol

- Use several independent training seeds and report a distribution, not one
  attractive curve.
- Lock source, data, config, runtime, and selection protocol before opening the
  test split.
- Compare on the same backend family when diagnosing a regression.
- Use `JAX_PLATFORMS=cpu` for a slower repeatability reference when needed.
- Treat dispatch plots as diagnostics; aggregate held-out results are the
  scientific comparison.

Enabling x64 changes precision and cost but is **not** a determinism switch.
Forcing deterministic GPU implementations can be dramatically slower and is
not SAGEflex's default. Record any compiler flags in the run rather than hiding
them in a shell profile. Built-in distribution and transmission power flow use
float64/complex128 internally; training prints this declared solver precision,
while `metadata.json` also records the effective process-level JAX x64 state.

## Interpreting a discrepancy

First compare `source.json`, `resolved_config.json`, `dataset.json`, and the
runtime section of `metadata.json`. Then compare multi-seed held-out metrics.
If identities match and the difference remains within the experiment's
reported seed/hardware variation, report that statistical variation.
Matching identities does not establish bitwise reproducibility.
