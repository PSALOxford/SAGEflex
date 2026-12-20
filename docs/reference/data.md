# Data and manifest format

Every experiment uses a package below project `data/`. A package is usable
only after `sageflex init-data` has written its plan and `sageflex verify-data`
has written a certificate for the current bytes and schemas. There is no
implicit runtime profile directory.

`verify-data --config` reads component schemas from the config. Its certificate
records that the package passed the content and schema checks. It does not
guarantee compatibility with every experiment. Training also checks `dt`,
horizon boundaries, and assignment capacity. For example, a valid 15-minute package is not compatible
with `dt=0.5`, and one tariff trajectory cannot serve two `unique` agents.

The closest project containing the config owns its `data/` directory.
Both `data_path="three_sites"` and `data_path="data/three_sites"` refer to
`data/three_sites` in that project. Nested projects keep separate copies.
Keep profiles available for evaluation and checkpoint resume.

## Installed examples

The installed library keeps read-only datasets under
`sageflex/examples/datasets/`. The `sageflex.data` module prepares, verifies
and loads profile packages. Network models live in `sageflex/networks/cases/`.

```python
from sageflex.examples import datasets

profiles = datasets.realistic_default()
archive = datasets.hedge()
```

The default profiles include 20 households. The standalone
[dataset tutorial](../tutorials/1_dataset.ipynb) reads a four-home HEDGE
sample. The training notebooks generate a separate synthetic three-site
profile package under `data/three_sites/`. You can inspect and reuse these
profiles without downloading a demonstration project.

## Package layout

```text
data/<package>/
├── manifest.json
├── data-plan.json
├── verification.json
├── agent.csv
└── <one CSV for each selected device or network group>
```

The exact certificate filename and extra generated templates are managed by
the commands; user code should not construct certificates manually.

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
`init-data` then resamples each segment separately and requires the requested
episode duration to divide one segment, so it cannot interpolate or construct
an episode across a segment boundary. A materialized package keeps this field,
and the runtime provider repeats the check if a later experiment reuses the
package with a different episode length. Chronological state carry also cannot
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

Agent, device, and network owners may use different modes. Bundled defaults may
be mixed with custom groups, but their limited unique IDs and episodes can
force sharing or chronological repetition; `init-data` reports those tradeoffs.

The current realistic default contains 365 complete daily profiles at
15-minute resolution. Its unique capacities are 20 residential demand profiles
and one regional profile for each of tariff, solar, and outdoor temperature.
It is a non-contemporaneous composite. The residential profiles are
chronologically ordered but omit six incomplete source dates, so they are for
independently reset daily episodes rather than chronological state carry. Its
manifest declares 86,400-second independent segments; `init-data` therefore
accepts episode durations that divide 24 hours and rejects episodes that would
join separate source days. Some source files also have non-Apache,
non-commercial data terms. Exact provenance and licensing ship beside the
bundled files; use custom data when those assumptions or terms do not fit a
study.

The bundled values are derived from the following sources; their calendar
periods remain separate rather than being presented as one observed year:

- Residential demand uses 365 complete days selected from a
  2012-01-01--2013-01-05 CLNR observation span: R. Wardle et al., “Dataset
  (TC1a): basic profiling of domestic smart meter customers,” accessed
  September 27, 2020.
- Solar availability and outdoor temperature use hourly 2023 Oxford point
  series from S. Pfenninger and I. Staffell,
  [Renewables.ninja](https://www.renewables.ninja/).
- Import and export prices use the calendar-year 2025 records obtained from
  Octopus Energy's [Agile historical data
  portal](https://agile.octopushome.net/historical-data), accessed March 26,
  2026.

The distributed files retain exact input hashes, selected and omitted dates,
transformations, units, and source-specific terms in their adjacent
`provenance.json` and `DATA_LICENSES.md`.

## Runtime shapes and splits

Compact source arrays are `float32 (P_group, T_total)`. Provider batches are
`float32 (B, P_group, T_episode)`. Build-time read-only maps select exact target
rows without copying a universally padded physical state.

Train/validation/test membership is chronological and independent of seeds.
Only complete training episodes may change iteration order. Runtime
normalization and learned preprocessing are fit on training episodes only. A
dataset author may separately create a unitless shape library with a recorded
source calibration; that fixed, declared source transform is part of the
dataset identity rather than train-fitted preprocessing. Preserving the
source's physical scale also requires the corresponding static scale in the
experiment config. For the full authoring workflow, interpolation rules, and
verification diagnostics, see
{doc}`../how-to/dataset-authoring`.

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
