# Prepare training and evaluation data

Use pandas to split the [bundled profiles](../reference/data.md) by day.
Use the same time range for all demand, generation, tariff and weather profiles.
Here the first 300 days go into `data/train`. We reserve the remaining
65 days for two separate evaluations.

```python
from pathlib import Path

import pandas as pd
import sageflex
from sageflex.examples import datasets

splits = {"train": (0, 300), "test_a": (300, 330), "test_b": (330, 365)}
for path in datasets.realistic_default().glob("*.csv"):
    frame = pd.read_csv(path)
    day = frame.time_idx // 96
    for name, (start, stop) in splits.items():
        folder = Path("data") / name
        folder.mkdir(parents=True, exist_ok=True)
        frame.loc[(day >= start) & (day < stop)].to_csv(folder / path.name, index=False)

reports = sageflex.verify_data("data", dt=0.25, independent_segment_hours=24)
```

Each row covers 15 minutes. The bundled days are independent, so an
episode must stay within one day. For continuous measurements, omit
`independent_segment_hours`. See [CSV format](dataset-authoring.md)
for custom signals and [Tutorial 1](../tutorials/1_dataset.ipynb) for network demand.

The command checks `train/` first, then each sibling evaluation folder.
Only `train/` is required. Pass the parent directory once.

```shell
sageflex verify-data data --dt 0.25 --independent-segment-hours 24
```

Set `config.data_path = "train"` and `config.dt = 0.25`. The last
`config.validation_fraction` of complete training episodes is reserved
for validation. For a final fit on the whole training folder, use
`selection_strategy="final"` and `validation_fraction=0`.

```python
training = sageflex.train(config)
for name in ("test_a", "test_b"):
    report = sageflex.evaluate(training.run_directory, data_path=name)
    print(name, report.aggregate)
```

Evaluation always takes an explicit `data_path`. You can also pass
`"train"` to evaluate all episodes in the training folder.

## Reuse it safely

One package can support many agent counts and networks when its verified source
pool and profile groups are sufficient. Assignment modes are independent for
agents, each device type, and network-owned demand:

- `shared`: all targets use the first sorted source ID;
- `unique`: target $i$ uses sorted source ID $i$;
- `sample_with_replacement`: each target samples one source ID once for the
  complete run using `assignment_seed`.

Replacement assignment never remaps a device on every episode. Dataset
episodes remain chronological within each source trajectory.

See [Tutorial 1](../tutorials/1_dataset.ipynb) for profile conversion and plots, and
{doc}`../how-to/dataset-authoring` for the exact CSV and manifest format.
