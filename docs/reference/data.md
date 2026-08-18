# Data and manifest format

Every experiment uses a package below repository `data/`. A package is usable
only after `sageflex init-data` has written its plan and `sageflex verify-data`
has written a certificate for the current bytes and schemas. There is no
implicit runtime profile directory.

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
    "interval_seconds": 900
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

Unknown or missing keys are rejected. `interval_seconds` is a positive Python
integer and is part of dataset identity. `step` describes the integer source
coordinate increment; it does not set the physical timestep.

## CSV contract

Each row contains the time column, one source ID, and the signal columns named
by the manifest. Rows for each ID must be complete and chronological. Values
must be finite and satisfy the `ProfileSignal` bounds owned by the selected
agent, device, or network definition.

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

## Runtime shapes and splits

Compact source arrays are `float32 (P_group, T_total)`. Provider batches are
`float32 (B, P_group, T_episode)`. Build-time read-only maps select exact target
rows without copying a universally padded physical state.

Train/validation/test membership is chronological and independent of seeds.
Only complete training episodes may change iteration order. Normalization is
fit on training episodes only. For the full authoring workflow, interpolation
rules, and verification diagnostics, see
{doc}`../tutorials/06_dataset_authoring`.
