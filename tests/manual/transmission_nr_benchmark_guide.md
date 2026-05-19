# Transmission NR Manual Benchmark

Run the sparse JAX NR vs pandapower benchmark with:

```bash
uv run --with pandapower python tests/manual/test_transmission_nr_pandapower.py
```

Quick smoke run:

```bash
uv run --with pandapower python tests/manual/test_transmission_nr_pandapower.py \
  --cases case14 \
  --batch-sizes 1
```

Default cases are `case14`, `case24_ieee_rts`, and `case118`.
Default batch sizes are `1`, `100`, `1000`, and `10000`.

If you run without pandapower installed, the script will skip:

```text
SKIP: pandapower is unavailable in this environment: No module named 'pandapower'
```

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
- `max|dV|`: max voltage magnitude error in p.u.
- `max|dTheta|`: max voltage angle error in radians
- `max_mismatch`: max final power mismatch in p.u.
