# Data attribution and source-specific terms

The Apache-2.0 license at the SAGEflex repository root applies to software, not
to the third-party-derived profile values in this directory.

## Residential demand

`demand.csv` is a normalized, resampled subset of the timestamped processed
Customer-Led Network Revolution (CLNR) TC1a domestic smart-meter table in the
GradMA research source tree. The [UK Energy Research Centre data catalogue](https://ukerc.rl.ac.uk/cgi-bin/dataDiscover.pl?Action=detail&dataid=08bf6217-64ed-4648-a335-f7cd054ae11e)
identifies the CLNR dataset as CC BY-SA. The transformed subset must retain
attribution and applicable share-alike terms. The original project was led by
Northern Powergrid and Durham University.

Suggested citation: R. Wardle et al., “Dataset (TC1a): basic profiling of
domestic smart meter customers,” accessed September 27, 2020.

## Solar and outdoor temperature

`solar.csv` and `heat_pump.csv` are transformed from 2023 Oxford point series
downloaded from [Renewables.ninja](https://www.renewables.ninja/). Renewables.ninja
publishes its data under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/):
redistribution and adaptation require attribution and are limited to
non-commercial use. Cite:

- S. Pfenninger and I. Staffell,
  [“Renewables.ninja”](https://www.renewables.ninja/).

- Stefan Pfenninger and Iain Staffell, “Long-term patterns of European PV
  output using 30 years of validated hourly reanalysis and satellite data,”
  *Energy* 114 (2016), 1251–1265,
  [doi:10.1016/j.energy.2016.08.060](https://doi.org/10.1016/j.energy.2016.08.060).

Commercial users must replace these bundled profiles or obtain suitable rights
from the data provider.

## Tariff

`agent.csv` contains transformed 2025 Agile import/export tariff records from
Octopus Energy's [Agile historical data
portal](https://agile.octopushome.net/historical-data), accessed March 26,
2026. Octopus also documents rate access through its
[public REST price endpoint](https://docs.octopus.energy/rest/guides/endpoints/).
Octopus Energy remains the source and trademark owner; SAGEflex grants no
additional rights in the underlying tariff records. Check the provider's
current terms before redistribution or commercial use.

## No warranty

The profiles are provided for reproducible research examples without warranty.
They are a non-contemporaneous composite and must not be represented as one
jointly observed year.
