# Add validation evidence

Test the smallest public behaviour whose failure would invalidate the research
claim.

## Choose evidence by risk

| Claim | Focused evidence |
| --- | --- |
| physical equation | trusted numerical input/output with units and tolerance |
| time alignment | identifiable profile values across reset and step |
| JAX compatibility | eager result compared with `jit`; add `vmap`/gradient only if claimed |
| checkpoint support | interrupted/resumed result compared on the same backend |
| data split | fixed chronological episode membership and train-only fitting |
| network failure | explicit failed status, termination, and no stale measurements |

Exercise the public environment, learner, CLI, or artifact boundary rather
than calling a private helper directly. A small bug fix normally needs one
regression case; do not create a test for every branch.

Use the extension table in {doc}`../contributing` to identify the relevant
tests, then exercise the integration path affected by the change. For example:

```shell
uv run pytest tests/unit/envs/test_distnet_env.py -q
uv run pytest tests/unit/experiments/test_run_artifacts.py -q
```

Document the command as focused evidence. Do not call it the full suite unless
`ci/tests.sh` actually completed.
