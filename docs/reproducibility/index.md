# Benchmarks and reproducibility

Software performance, policy quality, constraint behavior, and numerical
correctness require separate measurements. Each result needs its protocol and
machine-readable evidence.

## Choose the evidence you need

| Question | Page |
| --- | --- |
| Which power-flow solver should I use on an NVIDIA GPU? | {doc}`power-flow-solvers` |
| Which networks were compared with OpenDSS and pandapower? | {doc}`network-coverage` |
| Can material initial overload and SOC shortfall both decrease? | {doc}`joint-constraints` |
| How do dual rates affect coupled GradMAP constraints? | {doc}`coupled-gradmap` |
| Can several feeders influence transmission congestion? | {doc}`multiple-feeders` |
| What exactly should a benchmark record? | {doc}`methodology` |
| Why can the same seed differ across hardware? | {doc}`hardware-variation` |
| What CPU/GPU runtime evidence is checked in? | {doc}`../benchmarks` |
| What research baselines exist, and what are their caveats? | {doc}`../science-baselines` |
| How are validation and test separated? | [Training and model selection](../training.md#select-a-policy-without-test-leakage) |
| What does a run preserve? | {doc}`../reference/run-artifacts` |

The checked-in science records are historical protocol calibrations, not
claims that one algorithm has converged, dominates another, or guarantees
constraint satisfaction. Read each record's notice before reusing a number.

Historical measurements remain bound to their recorded source and protocol.
The standalone power-flow comparison has a separate current campaign; do not
combine its numbers with older algorithm or environment-throughput records.

```{toctree}
:maxdepth: 1

power-flow-solvers
network-coverage
policy-gallery
joint-constraints
coupled-gradmap
multiple-feeders
methodology
hardware-variation
../benchmarks
../science-baselines
../sweeps-and-tracking
```

## Historical measurement records

Superseded pilot configs and their narrative reports are no longer maintained
as examples. Their original configurations, measurements and negative results
remain in these records; they are not recommendations or new results for D.

| Study | Retained evidence |
| --- | --- |
| Mild five-feeder congestion | {download}`Measurements and configurations <five-feeders.json>` |
| Seasonal congestion | {download}`Full test with no overcurrent in either arm <congestion-coordination.json>` |
| Higher background demand | {download}`Failed physical screens <congestion-demand-balance.json>` |
| Cross-season frozen B | {download}`Reduced overcurrent with SOC/cost regressions <cross-season-congestion.json>` |
