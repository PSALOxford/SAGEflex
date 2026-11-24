# Trained-policy animations

Four GradMAP experiments use the same animation tool. The saved animations
were generated with cuDSS for distribution and transmission. Their recorded
results remain unchanged. Current gallery configurations use JAX native direct
solves for forward power flow and implicit gradients. HEMS has no power-flow solve.

These are single-seed demonstrations, not algorithm comparisons or safety
claims. Each animation shows the first held-out day, not a day selected for its
appearance. The adjacent JSON files record the selected checkpoint, dataset,
runtime, and three-day deterministic test preview. Use the full evaluator for
aggregate test performance.

## Reproduce

Use the CPU or GPU installation from {doc}`../installation`. The current
configs do not require cuDSS. Commands run from the repository root.
To reproduce a saved cuDSS run, use its recorded config and source version.

```bash
uv sync --extra benchmarks
uv run sageflex init-data --config conf/gallery/transdistnet.py
uv run sageflex verify-data data/policy_gallery --config conf/gallery/transdistnet.py
```

In `init-data`, use 24 hours, 15-minute resolution, 365 episodes, and no custom
data. This creates one verified package for all four configs. Bundled series
have different source years; see {doc}`../reference/data` for source terms and
alignment limitations. Do not replace this directory with another dataset while
replaying a saved run.

The `benchmarks` extra supplies PYPOWER, which loads the case30 network.

```bash
uv run python docs/examples/policy_gallery.py --config conf/gallery/hems.py --output docs/_static/gallery/hems.gif
uv run python docs/examples/policy_gallery.py --config conf/gallery/ieee13.py --output docs/_static/gallery/ieee13.gif
uv run python docs/examples/policy_gallery.py --config conf/gallery/ieee123.py --output docs/_static/gallery/ieee123.gif
uv run python docs/examples/policy_gallery.py --config conf/gallery/transdistnet.py --output docs/_static/gallery/transdistnet.gif
```

Each config uses 128 parallel environments, 96 steps per environment per update,
and 500 updates.
Training and model selection use chronological training/validation splits;
test data is not used to choose a checkpoint. Tracking is disabled.

Each device type uses the configured profile assignment. Shared profiles do
not become independent samples just because the environment has more agents.
The 365 episodes split into 219 training, 73 validation, and 73 test days.
Validation and test cover different seasons. Their costs are not directly
comparable. Negative economic cost means net export revenue, not negative demand.

To regenerate an image without training, replace `--config CONFIG` with
`--run runs/RUN`. Replay requires compatible source and the recorded dataset.
See {doc}`../evaluation` to use the tool with your own environment or topology.

## Measured checks

These are single runs, not a speed benchmark. Both GPUs ran jobs concurrently
on the same host. Python 3.12.12, JAX/jaxlib 0.11.0, CUDA 13, SpineAX 0.0.5;
the JSON records include the driver, package versions, and content fingerprints.

Validation uses all 73 validation days with deterministic actions. Each arrow
compares the initial policy with the validation-selected policy on those same
days. Violation is the evaluator's normalized magnitude, not violation frequency.
An improved total does not imply that every constraint improved.
Fleet sizes and device ratings differ across rows; do not compare their costs
as an algorithm benchmark.

| Environment | Validation economic cost (GBP/day) | Normalized violation |
| --- | ---: | ---: |
| HEMS | 6.50 → 1.39 | 1.01273 → 0.18415 |
| IEEE13 | 134.10 → −105.37 | 0.10674 → 0.01700 |
| IEEE123 | 96.58 → 2.29 | 1.00664 → 0.17018 |
| Case30 + 3 IEEE13 | 15.57 → 1.32 | 1.02979 → 0.16923 |

Each JSON includes the three-day test preview and individual constraint
metrics. The animation uses the first test day. This short preview is not a
full-season performance estimate.
All four runs selected update 500 using validation episode return, not cost alone.

| Environment | GPU | Compile + warm-up (s) | Training segment (s) |
| --- | --- | ---: | ---: |
| HEMS | RTX PRO 5000 Blackwell | 6.06 | 18.96 |
| IEEE13 | RTX A6000 | 6.48 | 183.60 |
| IEEE123 | RTX A6000 | 12.70 | 394.74 |
| Case30 + 3 IEEE13 | RTX PRO 5000 Blackwell | 14.22 | 1092.45 |

The training segment includes validation and runner work after warm-up. Dataset
setup, environment construction, the final test preview, and animation export
are outside this timer. Timings are not repeated measurements.

## HEMS

The animations use captured, verified policy actions without modifying them.
Replayed `TimeStep` leaves matched within `rtol=atol=2e-5`.
Each JSON keeps the original training identity and records the rendering source
hashes separately. Replaying an old policy still requires its compatible source;
the renderer does not bypass this check.

Three heterogeneous agents. Node colors show import/export; the stored-energy
panel shows the sum across batteries.

![HEMS trained policy](../_static/gallery/hems.gif)

[Recorded run metadata](../_static/gallery/hems.json)

## IEEE13

Ten battery sites connected to the physical feeder. Each site also has fixed
demand and solar. Bus colors show worst-phase voltage; line colors show current
loading. Device markers show net power. The scales stay fixed across frames.

![IEEE13 trained policy](../_static/gallery/ieee13.gif)

[Recorded run metadata](../_static/gallery/ieee13.json)

## IEEE123

Sixty heterogeneous agents. The layout retains every physical branch and uses
the same bus, line, and device colors as IEEE13. Bus labels are omitted at this
size; device types retain distinct markers.

![IEEE123 trained policy](../_static/gallery/ieee123.gif)

[Recorded run metadata](../_static/gallery/ieee123.json)

## Transmission–distribution

Case30 and three IEEE13 feeders, with three heterogeneous agents per feeder.
The connections represent the configured one-way active-power coupling;
they do not imply a jointly solved transmission-distribution AC system.
Each feeder's exchange has a factor of 15 when passed to transmission. This
represents aggregated copies, not 15 times as many independently trained agents.
The dispatch panels show the actual feeder devices, before that transmission
coupling scale.

![Coupled trained policy](../_static/gallery/transdistnet.gif)

[Recorded run metadata](../_static/gallery/transdistnet.json)
