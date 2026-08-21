# Benchmarks and reproducibility

SAGEflex separates software performance, policy quality, constraint behavior,
and numerical correctness. A result is credible only when its protocol and
machine-readable evidence are explicit.

## Choose the evidence you need

| Question | Page |
| --- | --- |
| Which power-flow solver should I use on an NVIDIA GPU? | {doc}`power-flow-solvers` |
| What exactly should a benchmark record? | {doc}`methodology` |
| Why can the same seed differ across hardware? | {doc}`hardware-variation` |
| What CPU/GPU runtime evidence is checked in? | {doc}`../benchmarks` |
| What research baselines exist, and what are their caveats? | {doc}`../science-baselines` |
| How are validation and test separated? | {doc}`../concepts/model-selection` |
| What does a run preserve? | {doc}`../reference/run-artifacts` |

The checked-in science records are historical protocol calibrations, not
claims that one algorithm has converged, dominates another, or guarantees
constraint satisfaction. Read each record's notice before reusing a number.

```{toctree}
:maxdepth: 1

power-flow-solvers
methodology
hardware-variation
../benchmarks
../science-baselines
../sweeps-and-tracking
```
