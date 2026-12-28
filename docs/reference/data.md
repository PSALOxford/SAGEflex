# Data and manifest format

Place training and validation profiles in `data/train/`. Use sibling
folders such as `data/winter/` and `data/summer/` for evaluation.
`sageflex verify-data data --dt 0.25` checks them all. The training folder
is required. Each non-hidden directory alongside `train/` is an evaluation
dataset. For a separate dataset collection, pass its own root, for example
`sageflex verify-data data/charging --config conf/maddpg.py`.

`dt` is the time step in hours, as in a training configuration. Use
`--config` to read it from the configuration and include custom signals,
such as vehicle arrival and departure times in the [EV charging project](../tutorials/4_customisation.md).
If `train/manifest.json` already records the interval, you can omit `dt`.
All folders must have the same interval. Their lengths and numbers of
sources may differ. Training also checks episode boundaries and assignment
capacity.

The closest project containing the config owns its `data/` directory.
Both `data_path="train"` and `data_path="data/train"` refer to
`data/train` in that project. Nested projects keep separate copies.
Python configurations can also point to an existing verified package with an
absolute `str` or `pathlib.Path`. Keep the training profiles for checkpoint resume and the
evaluation profiles for replay. A custom episode provider may supply its own data source.

## Installed examples

The installed library keeps read-only datasets under
`sageflex/examples/datasets/`. The `sageflex.data` module verifies
and loads profile packages. Network models live in `sageflex/networks/cases/`.

```python
from sageflex.examples import datasets

profiles = datasets.realistic_default()
```

The [dataset tutorial](../tutorials/1_dataset.ipynb) uses the bundled
profiles for 20 households. The training notebooks generate a separate
pair of three-site packages under `data/three_sites/train/` and `data/three_sites/test/`.

The second part of Tutorial 1 shows how to
[generate demand and PV profiles with HEDGE](../tutorials/1_dataset.ipynb#generate-household-profiles-with-hedge).

## Package layout

```text
data/
├── train/
│   ├── manifest.json
│   ├── verification.json
│   ├── agent.csv
│   └── demand.csv
├── winter/
└── summer/
```

Each folder has its own manifest and certificate. For standard [CSV names](../how-to/dataset-authoring.md), verification infers the mapping.
Use forward slashes for nested profile paths in the manifest, such as
`profiles/demand.csv`. The certificate uses the same path on every platform.
Keep CSV paths inside the dataset and omit parent components (`..`).
For a symbolic link within the dataset, the certificate records the name
in the manifest and hashes the target contents. Verify again after
changing a link.
The Python and CLI interfaces take hours. The manifest stores the same
durations in seconds, so `dt=0.25` is recorded as `interval_seconds: 900`.

## Manifest schema 0.3.0

The top-level object has exactly:

```json
{
  "schema_version": "0.3.0",
  "dataset_id": "my-dataset",
  "time_axis": {
    "column": "time",
    "step": 1,
    "interval_seconds": 900,
    "independent_segment_seconds": 86400
  },
  "groups": {
    "demand": {
      "file": "demand.csv",
      "id_column": "profile_id",
      "signals": {"demand": "demand__unitless"}
    }
  }
}
```

Unknown keys and missing required keys are rejected. `interval_seconds` is a
positive Python integer and is part of dataset identity. `step` describes the
integer source coordinate increment; it does not set the physical timestep.

`independent_segment_seconds` is optional. Set it when the rows are a sequence
of independently reset source segments rather than one continuous trajectory.
Episode duration must divide the duration of a segment.
Chronological state carry also cannot
cross these boundaries, even when adjacent segments have consecutive time
indices. Carry within a segment is allowed. Omit the field only for a genuinely
continuous source timeline.

The provider includes `independent_segment_id` in host-side `EpisodeMetadata`:
`None` for continuous data, otherwise the zero-based segment index measured
from the first source row. `contiguous()` and `evaluate_policy()` in carry mode
reject transitions between different segment IDs. Custom episode sources must
preserve this metadata; independent evaluation still resets at every episode.

## Reading episodes

The provider's `get_episode()` and `get_episode_profiles()` return owned
float32 arrays shaped `(P_group, T)`. They remain valid after the provider or
runtime closes; editing a returned episode does not change the dataset.
Only the requested episode is copied, including with `data_storage="disk"`.

Batches returned by iteration or `batches()` are JAX arrays shaped
`(B, P_group, T)` and also remain valid after closing the provider. Disk-backed
views are copied before device transfer when they still share mapped source
memory; already-owned batch buffers and in-memory data keep their usual path.

The iterator returned by `batches()` has a `peek()` method. It retains the
current batch without advancing the episode schedule; `next(iterator)` consumes
that batch. A snapshot taken before consumption restores the same batch.
IPPO, MAPPO, and QMIX use this contract to continue short training rollouts
within one episode. Custom training providers must supply the same iterator
contract. See {doc}`algorithms` for the reset and bootstrap rules.

When a factory supplies batches to `evaluate_policy()`, the evaluator opens one
iterator per seed and calls its `close()` method, if provided, when that seed
finishes or evaluation fails or is cancelled. The caller-owned provider stays
open and can supply a new iterator for another evaluation.

## CSV contract

Each row contains the time column, one source ID, and the signal columns named
by the manifest. Rows for each ID must be complete and chronological. Values
must be finite and satisfy the `ProfileSignal` bounds owned by the selected
agent, device, or network definition.
Source IDs are literal, nonempty strings without surrounding whitespace;
`NA`, `NULL`, and leading-zero IDs such as `001` remain identifiers, not missing
values or numbers. Missing or non-finite numeric signals are still rejected.

Built-in signals are:

| Group | Signal | Source unit/range |
| --- | --- | --- |
| `agent` | `import_price`, `export_price` | GBP/kWh, finite |
| `demand` | `demand` | unitless `[0, 1]` |
| `solar` | `solar` | unitless `[0, 1]` |
| `heat_pump` | `outdoor_temp` | °C, schema-bounded |
| distribution/transmission demand | `demand` | unitless multiplier |

Custom components own their own `ProfileSchema`; the data layer does not keep
a second whitelist.

## Assignment semantics

`shared`
: Every target uses the same source ID.

`unique`
: Every target uses a different source ID and therefore requires at least as
  many source trajectories as targets.

`sample_with_replacement`
: Each target is assigned one source ID using `assignment_seed`. That mapping
  remains fixed across all episodes; SAGEflex does **not** resample an ID at
  every episode.

Agent, device, and network owners may use different modes.

The bundled example covers 365 days at 15-minute resolution. It combines
20 residential demand profiles with one regional profile each for tariffs,
solar generation and outdoor temperature. The series come from different
years. The residential profiles are
chronologically ordered but omit six incomplete source dates, so they are for
independently reset daily episodes rather than chronological state carry. Its
manifest declares 86,400-second independent segments. Use episode durations
that divide 24 hours. Some source files also have non-Apache,
non-commercial data terms. Exact provenance and licensing ship beside the
bundled files; use custom data when those assumptions or terms do not fit a
study.

The bundled demand library uses offline interpolation across the retained
days. At 23:45 the interpolated value includes 00:00 of the next retained
day, even across a date gap or a later split. Episode resets isolate physical
state. They do not make these precomputed shapes causal. For forecasting,
split raw observations first and fit preprocessing on the training split.

The following terms apply separately to each series.

- `demand.csv` uses 20 household profiles from the [CLNR TC1a trial](https://www.networkrevolution.co.uk/resources/project-data/)
  between 1 January 2012 and 5 January 2013. Retain the project and partner
  credits and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- `solar.csv` uses 2023 Oxford PV from S. Pfenninger and I. Staffell,
  [Renewables.ninja](https://www.renewables.ninja/about), under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- `heat_pump.csv` uses 2023 Oxford temperature from NASA MERRA-2 via
  [Renewables.ninja](https://www.renewables.ninja/news/raw-weather-data).
  Its header references NASA policy. Check their terms for your own use cases.
- `agent.csv` uses 2025 Octopus Energy Agile prices from the third-party
  [Agile Portal](https://agile.octopushome.net/historical-data), accessed
  26 March 2026. Check their terms for your own use cases.

The distributed files retain exact input hashes, selected and omitted dates,
transformations, units, and source-specific terms in their adjacent
`provenance.json` and `DATA_LICENSES.md`.

## Extended household demand

The standard dataset includes 20 household demand profiles. To create a
project with access to 2,116 CLNR profiles, run

```shell
sageflex init homes
cd homes
sageflex download clnr-data
```

If you already have a project, run only `sageflex download clnr-data` from
its root. The command checks the download and saves the profiles in
`data/clnr-data/`. If the folder already exists, it stays unchanged.

### Train IPPO with 24 households

Save {download}`clnr_hems.py <../examples/clnr_hems.py>` in the project root
and run

```shell
python clnr_hems.py
```

The script takes the first 12 days from 24 different households in
`data/clnr-data/demand.npy`, adds the bundled solar and tariff profiles,
and writes `data/clnr_hems/`. It checks that each household has a distinct
demand profile, then trains and evaluates IPPO.

Each profile contains 365 days of 48 half-hourly samples. The samples are
fractions of each household's maximum half-hourly energy use. For example, a sample of 0.6
with `peak_power_kW=5` gives 3 kW. Use these interpolated profiles for
simulation and reset at day boundaries. The demand, solar and tariff
series come from different years. Keep the mixed example local. Before
sharing derived data, retain the source notices and obtain permission
for the tariffs or supply your own.

## Runtime shapes and splits

Compact source arrays are `float32 (P_group, T_total)`. Provider batches are
`float32 (B, P_group, T_episode)`. Build-time read-only maps select exact target
rows without copying a universally padded physical state.

Choose the training and evaluation packages separately. Each directory has
its own manifest, profiles and verification record. Choose any name for each evaluation folder.

```python
config.data_path = "train"
config.validation_fraction = 0.2
training = sageflex.train(config)
winter = sageflex.evaluate(training.run_directory, data_path="winter")
summer = sageflex.evaluate(training.run_directory, data_path="summer")
```

Training reserves the last `floor(validation_fraction * episode_count)`
complete episodes for validation. A seed cannot change membership.
Evaluation uses all complete episodes in the named package in chronological
order by default. Passing `data_path="train"` scores the whole training
package, including validation episodes. This is an in-sample diagnostic.
Keep data used to assess generalisation separate from training and tuning.

Only complete training episodes may change iteration order. Runtime
normalization and learned preprocessing are fit on training episodes only. A
dataset author may separately create a unitless shape library with a recorded
source calibration; that fixed, declared source transform is part of the
dataset identity rather than train-fitted preprocessing. Preserving the
source's physical scale also requires the corresponding static scale in the
experiment config. For CSV preparation and verification, see
{doc}`../how-to/dataset-authoring`.

## Runtime checks and caching

`verify-data` checks the whole package, including CSV layout, time axes,
and physical ranges. The default provider reads the manifest
once and checks the configured schemas, interval and episode boundaries.
It streams the manifest and required CSV files through SHA-256
and compares the hashes with the certificate. Unused CSV groups are left to
`verify-data`. Editing a file without changing its size or timestamp still
invalidates its certificate for that input.

The cache key includes these hashes, the requested schemas and assignments.
A cache hit avoids CSV parsing. The provider verifies the cache metadata and
array bytes before using them. It fits normalization on the training episodes
of the current split. A restored split must have chronological, disjoint
episode IDs, and a restored batch order must match its split. A group of
training seeds shares one provider. Independent candidates reopen their
inputs so that source changes remain detectable.

## Offline cache tools

This example uses the [HEMS project configuration](../how-to/configure-experiment.md)
and [verified profiles](../how-to/manage-data.md). These host-side functions are provisional. They use a loaded configuration and
its explicit device/network profile requirements; no environment or learner is
constructed.

```python
import sageflex
from sageflex.data.profile_cache import (
    prepare_profile_cache, export_profile_cache, install_profile_cache,
)

config = sageflex.load_config("conf/ippo.py")
cache = prepare_profile_cache(config)
bundle = export_profile_cache(config, "profile-cache-export")
# On another host with the identical verified dataset and configuration:
installed = install_profile_cache(config, "profile-cache-export")
```

Export and installation create new directories; they do not overwrite existing
caches. The bundle records source identity, schema, ownership, scales, resolved
assignments and array checksums. It contains compact sources and per-agent power
bounds, not fitted training normalization or learner state. A different target
layout needs its own cache preparation.

Training extrema are fitted on the same chronological training intervals as
before. Tariff extrema are calculated once per source and then gathered by
assignment. Net demand retains float32 device sums per owner before computing
extrema, using bounded owner/time blocks instead of a full agents-by-timeline
matrix. Neither optimization changes source data or episode membership.

For a custom device-to-profile mapping, call
`GrainEpisodeProvider.net_demand_extrema(profile_plan, split="train")`.
It returns two float32 arrays shaped `(num_agents,)`: minimum and maximum net
demand in kW over that split. The plan specifies the source rows, device owners
and physical scales. The function sums devices in their stable order before
finding extrema. It prepares the mapping once for the split, not once per day.
Use the training split for observation normalization; never copy another
feeder's extrema when its device capacities differ. This is a host-side
operation, not a function to call inside `jit`.

```{toctree}
:hidden:
:maxdepth: 1

../how-to/manage-data
../how-to/dataset-authoring
```
