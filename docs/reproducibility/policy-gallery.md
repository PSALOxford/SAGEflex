# Policy animations

Follow GradMAP through the first held-out day in each environment.
The simulations use different device fleets. Compare the power, energy
and grid limits within each animation, not the costs across networks.

[HEMS](#hems) · [IEEE13](#ieee13) · [IEEE123](#ieee123) ·
[Coupled feeders](#transmissiondistribution) · [Reproduce](#reproduce)

## HEMS

Node colours show import and export for the site. The stored energy
panel adds the energy in all batteries.

:::{figure} /_static/gallery/hems.gif
:class: sf-paper
:width: 100%
:alt: HEMS trained policy on the first test day with device histories.

[Run configuration, selected policy and test preview](../_static/gallery/hems.json)
:::

## IEEE13

Ten battery sites connected to the physical feeder. Each site also has fixed
demand and solar. Bus colors show worst-phase voltage; line colors show current
loading. Device markers show net power. The scales stay fixed across frames.

:::{figure} /_static/gallery/ieee13.gif
:class: sf-paper
:width: 100%
:alt: IEEE13 trained policy on the first test day with device histories.

[Run configuration, selected policy and test preview](../_static/gallery/ieee13.json)
:::

## IEEE123

Sixty heterogeneous agents. The layout retains every physical branch and uses
the same bus, line, and device colors as IEEE13. Bus labels are omitted at this
size; device types retain distinct markers.

:::{figure} /_static/gallery/ieee123.gif
:class: sf-paper
:width: 100%
:alt: IEEE123 trained policy on the first test day with device histories.

[Run configuration, selected policy and test preview](../_static/gallery/ieee123.json)
:::

## Transmission–distribution

Case30 and three IEEE13 feeders, with three heterogeneous agents per feeder.
The connections represent the configured one-way active-power coupling;
they do not imply a jointly solved transmission-distribution AC system.
Each feeder's exchange has a factor of 15 when passed to transmission. This
represents aggregated copies, not 15 times as many independently trained agents.
The dispatch panels show the actual feeder devices, before that transmission
coupling scale.

:::{figure} /_static/gallery/transdistnet.gif
:class: sf-paper
:width: 100%
:alt: Coupled trained policy on the first test day with device histories.

[Run configuration, selected policy and test preview](../_static/gallery/transdistnet.json)
:::

## Measured checks

Each replay uses a policy selected by validation return. The animation
shows one test episode, not a performance average. The linked run records
include the validation results, individual constraint metrics and test
preview. The AC networks use native JAX for both forward solves and
implicit gradients. HEMS does not need an AC solve.

## Reproduce

Use the CPU or GPU installation from {doc}`../installation`. The current
configs do not require cuDSS. Commands run from the repository root.
Use the recorded config and source version to reproduce a saved run.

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
