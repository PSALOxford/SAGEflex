# Functions

| Task | Interface |
| --- | --- |
| Load a config or build an experiment | {doc}`python-api` |
| Train, evaluate, plot dispatch or run a sweep | {doc}`python-api` |
| Reset and step an environment | {doc}`environment-contract` |
| Solve power flow without MARL | {doc}`networks` |
| Configure physical devices | {doc}`devices` |
| Look up experiment fields and defaults | {doc}`configuration` |
| Prepare profiles or inspect saved files | {doc}`data` and {doc}`run-artifacts` |
| Use the terminal interface | {doc}`cli` |
| Plot training curves or animate a dispatch | {doc}`../evaluation` |

Function descriptions come from source docstrings. Shapes describe one
environment or one power-flow solve unless a batch axis is stated.
The {doc}`../tutorials/index` supplies complete examples with retained output.

```{toctree}
:maxdepth: 1

python-api
configuration
cli
data
run-artifacts
checkpoints
compatibility
../concepts/jax-execution
../evaluation
```
