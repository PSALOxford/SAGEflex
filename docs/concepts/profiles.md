# Profile data

A weather signal can apply to a whole feeder. Household demand usually
varies from site to site. SAGEflex separates the time series from the
rules that assign them to devices.

## Choose the signals

The default dataset combines residential demand from the Customer-Led
Network Revolution smart meter trial, Oxford solar and outdoor temperature
from Renewables.ninja, and Octopus Agile import and export tariffs.
The series come from different years. They describe a common calendar
for simulation, not simultaneous measurements.

Use pandas to [split the bundled profiles](../how-to/manage-data.md). You can replace demand and solar with
[synthetic HEDGE profiles](../tutorials/1_dataset.ipynb#generate-household-profiles-with-hedge) and keep
the default weather and tariffs.

## Assign a source to each device

| Assignment | Example |
| --- | --- |
| `shared` | All heat pumps see the same outdoor temperature. |
| `unique` | Each household uses a different measured demand trace. |
| `sample_with_replacement` | Several households may draw the same trace. Each keeps its assigned source across episodes. |

Devices that share a trace can still have different ratings and policies.
The profile assignment seed controls this mapping. It does not select
the days used for testing.

## Verify and split the data

Run {py:func}`sageflex.verify_data` before training. It checks the required
signals, finite values, declared bounds and regular time axis. Check the
units yourself: interval energy in kWh and average power in kW describe
different quantities.

The episode provider splits the series chronologically. It fits
normalisation on training data alone. Training can shuffle complete
episodes, but samples within an episode always stay in order. Validation
and test use successive held-out periods.

[Plot and verify profiles](../tutorials/1_dataset.ipynb) ·
[Source dates and file formats](../reference/data.md) ·
[Prepare a dataset](../how-to/manage-data.md)
