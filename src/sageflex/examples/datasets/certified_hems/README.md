# HEMS derivative-check fixture

This four-step dataset is the exact fixed-input profile fixture covered by the
`hems-copper-plate/action-v2` numerical derivative evidence. It exists for
implementation checks and the differentiability tutorial, not as a
representative training dataset or a runtime allowlist.

It is source material, not a runtime package. Before the tutorial, run
`sageflex init-data --config docs/tutorials/examples/differentiability_tutorial.py`, choose
custom data, request one trajectory for each required group, place these exact
CSV contents into the generated templates under `data/hems_differentiable`,
and verify that package. This source directory has no runtime certificate and
cannot be used directly.

All leaves load as compact `float32 (P_group, T)` arrays with `P_group=1` and
`T=4`. The manifest declares hourly samples (`interval_seconds=3600`), matching
the tutorial environment's `dt=1.0` hours. The numerical comparison treats
these profiles, the initial physical state, and all static parameters as fixed
inputs.
