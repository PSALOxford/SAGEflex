# Train, resume, evaluate, and compare

## Train

```shell
uv run sageflex train conf/hems/ippo.py
```

Keep the printed `Run bundle:` directory. It is the experiment result; a
checkpoint filename by itself is not.

## Resume an interrupted run

```shell
uv run sageflex train conf/hems/ippo.py --resume runs/<run-id>
```

Resume requires the recorded config, source, dataset, shape, normalization, and
algorithm identity. Completed runs are immutable and reject resume.

## Evaluate the selected policy

```shell
uv run sageflex evaluate runs/<run-id> --seeds 1001 1002 1003
```

Use `--stochastic` only when action sampling is part of the declared protocol.
Use `--mode chronological_carry` only for data whose recorded source identity
and timeline prove adjacency.

## Inspect evidence

```shell
uv run sageflex plot-dispatch runs/<run-id> --seed 1001 --episode 0
```

For learning and selection evidence from Python:

```python
from sageflex.viz import plot_run_costs, plot_training_curves

plot_training_curves("runs/<run-id>")
plot_run_costs("runs/<run-id>")
```

Compare `resolved_config.json`, `dataset.json`, `source.json`, `selection.json`,
and the evaluation reports before comparing scalar metrics. Two curves from
different data or source identities are not controlled replications.

See {doc}`../reference/run-artifacts` and {doc}`../concepts/model-selection`.
