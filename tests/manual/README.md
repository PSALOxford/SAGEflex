# Manual Tests And Experiments

These scripts are optional manual checks. They are not part of the default unit
test suite and may require extra packages or longer runtimes.

Run all commands from the repository root.

## Distribution Power Flow

Compare the JAX three-phase distribution power-flow implementation against the
NumPy implementation under random load perturbations.

```bash
uv run python tests/manual/test_jax_powerflow.py
```

Output:

- Prints pass/fail counts, average runtimes, and speedup.
- Saves a timing figure under `tests/manual/figures/`.

Notes:

- The script currently uses constants at the top of the file for network choice,
  number of tests, and perturbation range.
- Optional Anderson timing is included only when `jaxopt` is available.

## Transmission NR Benchmark

Compare the sparse JAX Newton-Raphson AC transmission solver against
`pandapower`.

```bash
uv run --with pandapower python tests/manual/test_transmission_nr_pandapower.py
```

Quick smoke run:

```bash
uv run --with pandapower python tests/manual/test_transmission_nr_pandapower.py \
  --cases case14 \
  --batch-sizes 1
```

Output:

- Prints pandapower runtime, JAX runtime excluding JIT, JIT time, speedups,
  convergence count, voltage/angle errors, and final mismatch.
- If `pandapower` is unavailable, the script prints a `SKIP` message and exits.

Defaults:

- Cases: `case14`, `case24_ieee_rts`, `case118`
- Batch sizes: `1`, `100`, `500`, `1000`

Typical output:

```text
=== case14 ===
batch=1      pp_time=    12.34 ms jax_time_excl_jit=     0.56 ms jax_jit_time=   123.45 ms jax_speedup_excl_jit=   22.04x jax_speedup_incl_jit=    0.10x conv=1/1 max|dV|=1.234e-08 max|dTheta|=5.678e-08 max_mismatch=9.012e-10
```

Fields:

- `pp_time`: pandapower runtime
- `jax_time_excl_jit`: JAX runtime after compilation
- `jax_jit_time`: estimated JIT compilation time
- `jax_speedup_excl_jit`: speedup using JAX runtime after compilation
- `jax_speedup_incl_jit`: speedup including first-call JIT cost
- `max|dV|`: max voltage magnitude error in pu
- `max|dTheta|`: max voltage angle error in radians
- `max_mismatch`: max final power mismatch in pu

## TransDistNet Constraint Comparison

Train the hierarchical `case14 + ieee13` TransDistNet config twice to compare
network constraints off vs on.

```bash
uv run python tests/manual/run_trans_distnet_constraint_training.py
```

Useful shorter run:

```bash
uv run python tests/manual/run_trans_distnet_constraint_training.py \
  --num-dual-iterations 2 \
  --primal-steps-per-dual 1 \
  --batch-size 20 \
  --ppo-epochs 2
```

Output:

- Saves history CSV to `outputs/rl/<out-prefix>_history.csv`.
- Saves comparison figure to `outputs/rl/figures/<out-prefix>_clean_pu_pct.png`.
- Plots cost, distribution voltage violation, transmission PQ voltage
  violation, transmission lineflow violation, and selected dual variables.

Notes:

- The script starts from `conf/trans_distnet/prdl_mappo.py`, which selects
  `prdl-mappo` through its algorithm definition.
- The `network_constraints_off` run only disables dual learning rates for
  `distribution_voltage`, `transmission_voltage`, and `transmission_lineflow`.
  Device constraint learning rates remain unchanged.
