(functions)=
# API reference

Use the top-level `sageflex` functions to run an experiment. For standalone
power flow, construct a [network](networks.md) and call `solve_pf`.
No environment or dataset is required for a network solve.

## Python functions

| Task | Functions |
| --- | --- |
| Create a blank project or start from a demo | {py:func}`sageflex.init_project` |
| Download an optional dataset | {py:func}`sageflex.download_dataset` |
| Prepare and check profiles | {py:func}`sageflex.init_data`, {py:func}`sageflex.verify_data` |
| Read a Python config | {py:func}`sageflex.load_config` |
| Build an environment or a provider | {py:func}`sageflex.build_environment`, {py:func}`sageflex.build_episode_provider` |
| Open the complete runtime | {py:func}`sageflex.build_experiment` |
| Train or tune a policy | {py:func}`sageflex.train`, {py:func}`sageflex.sweep` |
| Test a saved policy | {py:func}`sageflex.evaluate` |
| Inspect a network or run | {py:func}`sageflex.plot_network`, {py:func}`sageflex.plot_run_costs` |
| Compare dispatch or replay it | {py:func}`sageflex.plot_dispatch`, {py:func}`sageflex.plot_dispatches`, {py:func}`sageflex.animate_run` |

[All function signatures](python-api.rst) · [Command line](cli.md) ·
[Configuration fields and defaults](configuration.rst)

## Models and saved runs

- **Simulation.** [Environments](environments.md), [reset and step](environment-contract.md),
  [devices](devices.md) and [networks](networks.md).
- **Learning.** [Algorithms](algorithms.md), [profile format](data.md)
  and [checkpoints](checkpoints.md).
- **Results.** [Run files](run-artifacts.md), [evaluation and replay](../evaluation.md)
  and [compatibility](compatibility.md).

Unless a batch axis is stated, shapes refer to one environment or one solve.

```{toctree}
:hidden:
:maxdepth: 1

sageflex.train <train>
python-api
environments
algorithms
configuration
cli
data
run-artifacts
checkpoints
compatibility
```
