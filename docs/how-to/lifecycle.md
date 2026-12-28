# Train, resume, evaluate, and compare

## Train

Start in your project directory with the [HEMS configuration](configure-experiment.md)
and [verified profiles](manage-data.md).

```shell
uv run sageflex train conf/ippo.py
```

Keep the printed `Run bundle:` directory. It is the experiment result; a
checkpoint filename by itself is not.

## Resume an interrupted run

```shell
uv run sageflex train --resume results/runs/<run-id>
```

Resume requires the recorded config, source, dataset, shape, normalization, and
algorithm identity. Completed runs are immutable and reject resume.

## Evaluate the selected policy

```shell
uv run sageflex evaluate results/runs/<run-id> --data-path winter --seeds 1001 1002 1003
```

Use `--stochastic` only when action sampling is part of the declared protocol.
Use `--mode chronological_carry` only for data whose recorded source identity
and timeline prove adjacency.

## Inspect evidence

```shell
uv run sageflex plot-dispatch results/runs/<run-id> --seed 1001 --episode 0
```

For an IPPO/MAPPO training-curve figure (including final-selection smoke runs):

```python
import json
from pathlib import Path

import numpy as np
from sageflex.viz_tools import plot_training_curves

run = Path("results/runs/<run-id>")
training = [
    record
    for line in (run / "metrics.jsonl").read_text().splitlines()
    if (record := json.loads(line))["kind"] == "train"
]
history = {
    name: np.asarray([record["metrics"][name] for record in training])
    for name in training[0]["metrics"]
}
update_steps = [record["step"] for record in training]
plot_training_curves(history, run / "training_curves.png", update_steps=update_steps)
```

Keep the recorded `step` values: one metric record may summarize several
updates. Without `update_steps`, the figure labels its x-axis as the metric
record index instead of implying a training-update count.

For **validation-selected** runs that have also been evaluated on test data,
`sageflex.plot_run_costs(run)` adds checkpoint
selection and validation/test evidence. It is not applicable to
`selection_strategy="final"`.

Compare `resolved_config.json`, `dataset.json`, `source.json`, `selection.json`,
and the evaluation reports before comparing scalar metrics. Two curves from
different data or source identities are not controlled replications.

See {doc}`../reference/run-artifacts` and
[training and model selection](../training.md#select-a-policy-without-test-leakage).
