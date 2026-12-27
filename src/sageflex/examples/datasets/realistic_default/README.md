# Realistic default profile library

This library contains 365 complete daily profiles at 15-minute resolution:

| Group | Source IDs | Underlying source | Source period |
| --- | ---: | --- | --- |
| residential/network demand | 20 | CLNR TC1a residential smart meters | 365 complete days in a 2012-01-01–2013-01-05 span |
| import/export tariff | 1 | Octopus Agile half-hourly rates | 2025 |
| solar availability | 1 | Renewables.ninja Oxford PV | 2023 |
| outdoor temperature | 1 | Renewables.ninja Oxford weather | 2023 |

The library combines records from different years. Each source keeps its own
chronological order, but the same
`time_idx` in different groups does not mean that the measurements occurred on
the same calendar date. It is appropriate for software examples and controlled
experiments whose assumptions state this limitation; it is not evidence of an
observed joint demand-weather-price distribution.

The residential source omits six incomplete calendar dates inside its
observation span. The builder concatenates the remaining complete days in
chronological order. Use independently reset daily episodes; this default is
not suitable for calendar-sensitive chronological state carry. The manifest
records each day as an independent 86,400-second segment. Keep that boundary
when splitting the data. Episodes must fit within a single source day.

Demand and solar remain unitless shapes. Their physical scale is the
`peak_power_kW` in each device or network configuration. The exact source
hashes, column selection, retained dates, omitted dates and transformations
are recorded in `provenance.json`. The demand columns keep their original
order. The library omits trial IDs and household peaks. Scaling defines
the fixed input shapes before learner normalization.

## Assignment capacity

`demand` supports up to 20 targets in `unique` mode. Tariff, solar, and weather
are regional signals with one source ID, so realistic use normally selects
`shared` or `sample_with_replacement` for those groups. Copying the same
regional trace under 20 different IDs would not create independent data.

Write the selected rows to `data/train/` and any evaluation folders. Verify them together with
`sageflex verify-data data --dt 0.25 --independent-segment-hours 24`.

## Rebuild

With the audited GradMA source tree available, rebuild or verify the tracked
bytes with:

```console
uv run python tools/build_realistic_default_data.py \
  --source-root /path/to/GradMA/sageflex_environments/data
uv run python tools/build_realistic_default_data.py \
  --source-root /path/to/GradMA/sageflex_environments/data --check
```

The script rejects source files whose SHA-256 does not match the audited input.

## Data terms and attribution

These data files are not relicensed under SAGEflex's Apache-2.0 software
license. See [DATA_LICENSES.md](DATA_LICENSES.md) before redistribution or
commercial use.
