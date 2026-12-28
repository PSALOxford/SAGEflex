# Policy animations

Follow a single GradMAP policy per system through 96 quarter-hour intervals.
The four replays use the sixth held-out day (test index 5, dataset day 297,
evaluation seed 1001). We chose the day for its afternoon price rise and
adjusted the network settings for the replay. Use the examples to study
dispatch near operating limits. They do not estimate typical savings.

[HEMS](#hems) · [IEEE13](#ieee13) · [IEEE123](#ieee123) ·
[Transmission and distribution](#transmissiondistribution) · [Reproduce](#reproduce)

## Read the charts

- **Total** sums the power readings of the indicated devices or meters at each step.
  Positive PCC power means import. Generator and solar output are positive
  when producing power.
- **Mean battery SOC** is total stored energy divided by total installed
  battery capacity. **Mean indoor temperature** averages the readings
  across heat pumps. The clock shows the start of the interval. These two
  state markers show its end.
- **Node voltage range** spans the minimum and maximum across energised
  phases at each step. Node colour represents the phase with the largest
  limit violation, or the largest deviation from 1 p.u. within limits.
  Grey indicates an unavailable reading.
- **Peak line loading** is the highest branch loading relative to its
  rating. Line width and colour show individual branches. Dashed lines
  mark limits. Distribution current ratings are monitoring thresholds.
- Tariffs are in pence per kWh. Shading marks 16:00–19:00. Compare heat
  pump power before and during this period with the indoor temperature.

## HEMS

In this example, three homes share a point of common coupling (PCC). Each device
icon shows its own power. The combined PCC power ranges from −10.8 to
12.8 kW, crossing the modelled −8 and +10 kW limits. The replay keeps
both excursions visible.

:::{figure} /_static/gallery/hems.gif
:class: sf-paper
:width: 100%
:alt: Three homes at a shared PCC with device powers and household imports and exports.

[HEMS replay settings and policy record](../_static/gallery/hems.json)
:::

## IEEE13

Ten sites each have a battery, demand and solar generation. Compare the
voltage band with battery charging as the electricity price rises.
Peak line loading reaches 97.0% and the maximum voltage reaches 1.049 p.u.

:::{figure} /_static/gallery/ieee13.gif
:class: sf-paper
:width: 100%
:alt: Battery dispatch and node voltage range on the IEEE 13-bus distribution network.

[IEEE13 replay settings and policy record](../_static/gallery/ieee13.json)
:::

## IEEE123

Sixty sites share the IEEE 123-bus distribution network. Mean indoor
temperature reaches 20.94 °C at 16:00 and falls to 19.03 °C by 19:00.
Peak line loading reaches 98.4%. The isolated node has no voltage reading.

:::{figure} /_static/gallery/ieee123.gif
:class: sf-paper
:width: 100%
:alt: Batteries, heat pumps and generators on IEEE123, with tariff and indoor temperature.

[IEEE123 replay settings and policy record](../_static/gallery/ieee123.json)
:::

## Transmission–distribution

Three IEEE 13-bus distribution networks connect to Case30 at buses 7,
21 and 30. Each has three sites. The one-way active-power model scales
each distribution network's net power by 27 at the transmission interface.
The device panels report power before scaling.

The transmission (Tx) voltage limits are 0.94–1.06 p.u. The distribution
(Dx) limits are 0.95–1.05 p.u. The Dx band covers all three distribution
networks. Peak line loading reaches 99.5% on Tx and 96.7% on Dx.
Mean indoor temperature falls from 20.95 °C to 19.03 °C during the shaded hours.

:::{figure} /_static/gallery/transdistnet.gif
:class: sf-paper
:width: 100%
:alt: Coupled dispatch with separate transmission and distribution voltage ranges and limits.

[Coupled replay settings and policy record](../_static/gallery/transdistnet.json)
:::

## Replay settings

Validation return selects each checkpoint. The following changes apply
only to the illustrated evaluation. HEMS uses its training settings.

| System | Device capacity scale | Distribution base load scale | Distribution current rating | Transmission scaling |
| --- | ---: | ---: | ---: | ---: |
| IEEE13 | 1.4 | 0.20 | 200 A | — |
| IEEE123 | 7.4 | 0.27 | 360 A | — |
| Transmission–distribution | 32 | 0.27 | 200 A | 27 |

HEMS and IEEE13 use 500 training updates with 128 parallel environments.
IEEE123 and the coupled system use 400 updates with 64 environments.
These two policies observe time-of-day indicators on heat pump rows for
14:00–15:00, 15:00–16:00, 16:00–19:00 and 23:00–24:00. They receive
no future prices. The records above include the selected policy hash,
validation history, training summaries, dataset digest and GIF checksum.

## Reproduce

The gallery and training tutorials share the same
[animation layout](../evaluation.md#animate-a-saved-policy).
The gallery script calls `animate_rollout` on a recorded episode after applying
the settings above. The tutorials call `sageflex.animate_run` on the selected
checkpoint. Both use Matplotlib and Pillow. The figures use Arial and Times
New Roman where installed.

Use the [installation guide](../installation.md) for CPU or GPU support.
The four GradMAP configurations ship in `sageflex.examples`. Run the commands
from the repository root. The first 292 days include 73 validation days.
Keep the last 73 days for evaluation. See {doc}`../reference/data` for
source years and alignment limitations.

```python
from pathlib import Path

import pandas as pd
import sageflex
from sageflex.examples import datasets

for name, start, stop in (("train", 0, 292), ("test", 292, 365)):
    folder = Path("data/gallery") / name
    folder.mkdir(parents=True)
    for path in datasets.realistic_default().glob("*.csv"):
        frame = pd.read_csv(path)
        day = frame.time_idx // 96
        rows = frame.loc[(day >= start) & (day < stop)]
        rows.to_csv(folder / path.name, index=False)
        if path.name == "demand.csv":
            network = rows.rename(columns={"device_id": "network_profile_id"})
            for level in ("distribution", "transmission"):
                network.to_csv(folder / f"{level}_demand.csv", index=False)

sageflex.verify_data("data/gallery", dt=0.25, independent_segment_hours=24)
```

```bash
uv run python -m docs.examples.policy_gallery --config src/sageflex/examples/gallery_hems.py --output results/hems.gif
uv run python -m docs.examples.policy_gallery --config src/sageflex/examples/gallery_ieee13.py --output results/ieee13.gif
uv run python -m docs.examples.policy_gallery --config src/sageflex/examples/gallery_ieee123.py --output results/ieee123.gif
uv run python -m docs.examples.policy_gallery --config src/sageflex/examples/gallery_transdistnet.py --output results/transdistnet.gif
```

Replace `--config CONFIG` with `--run results/runs/RUN` to reuse a compatible
checkpoint and its recorded dataset. The script writes the GIF, a PNG
still and a JSON record. Saved runs require the original source identity,
including the visualization modules. An older checkpoint requires its
matching checkout. The included GIFs can be viewed directly.
