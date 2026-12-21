# Realistic default profile library

This is the source library selected when `sageflex init-data` uses bundled
defaults. It contains 365 complete daily profiles at 15-minute resolution:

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
records each day as an independent 86,400-second segment, so `init-data`
resamples days separately and rejects episode durations that would cross a day
boundary. Materialized packages retain that boundary, and runtime construction
checks it again if the package is reused with a different episode length.

The original demand preprocessing interpolates the full series before
materialization. Each 23:45 sample except the last averages the 23:30 value
and the next retained midnight. This includes adjacent days later assigned
to different splits. Use these profiles as fixed simulation inputs. For
causal prediction, start with raw observations and split before filling gaps.

## Transformations

- The first 20 household columns and first 365 complete days on or after
  2012-01-01 are selected from GradMA's timestamped processed CLNR table. Six
  incomplete dates are omitted and listed in `provenance.json`. GradMA's
  upstream preparation removed households with at least 1% missing data and
  linearly interpolated remaining household gaps. Each selected profile is
  divided by its maximum over the selected days and linearly interpolated
  from 30 to 15 minutes. The raw CLNR field is documented as kWh per 30-minute
  interval, but GradMA renamed it to kW and divided it by two; that conversion
  does not establish a valid resulting physical unit. The provenance therefore
  marks the processed unit as unresolved, and the bundled output makes no
  physical-scale claim for that signal.
- Agile prices are converted from pence/kWh to GBP/kWh. Two missing local
  half-hours at the daylight-saving transition are linearly filled, then the
  series is interpolated from 30 to 15 minutes. Negative import prices are real
  source values and are retained.
- Oxford PV is divided by its recorded source-year maximum in kW for the
  source's nominal 1 kW system. PV and outdoor temperature are interpolated
  from hourly UTC values to 15 minutes.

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

The source files are not a verified runtime package. `init-data` materializes
the requested duration under `data/`, and `verify-data` certifies those exact
bytes before training.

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
