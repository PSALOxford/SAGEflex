# Data attribution and source-specific terms

The Apache-2.0 license at the SAGEflex repository root applies to software, not
to the third-party-derived profile values in this directory.

## Residential demand

`demand.csv` contains 20 household profiles from R. Wardle et al.,
[CLNR TC1a domestic smart meter data](https://www.networkrevolution.co.uk/resources/project-data/).
Credit the Customer-Led Network Revolution project, Northern Powergrid,
British Gas, Durham University, Newcastle University and EA Technology.
The project received support from Ofgem's [Low Carbon Networks Fund](https://www.ofgem.gov.uk/sites/default/files/docs/2015/05/clnr-g026_project_closedown_report_final_v2.pdf#page=9).

The [UKERC data catalogue](https://ukerc.rl.ac.uk/cgi-bin/dataDiscover.pl?Action=detail&dataid=08bf6217-64ed-4648-a335-f7cd054ae11e)
links the source licence. These adapted shapes are distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retain
attribution, link the licence, describe changes and use the same licence
when sharing adaptations. SAGEflex selected 365 days from the processed
half-hourly GradMA table, divided each profile by its maximum and
interpolated to 15 minutes. See `provenance.json` for the source units.

## Solar generation

`solar.csv` derives from the 2023 Oxford PV Point API v1.4 export by
Stefan Pfenninger and Iain Staffell, [Renewables.ninja](https://www.renewables.ninja/).
The download specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
SAGEflex divided hourly PV output by its annual maximum and interpolated to
15 minutes. Sharing this adaptation requires attribution, a licence link
and a description of changes. Use is limited to non-commercial purposes.
For commercial use, obtain permission or replace the series.
[Renewables.ninja](https://www.renewables.ninja/about) requests citations to
both the [PV study](https://doi.org/10.1016/j.energy.2016.08.060) and
the [wind study](https://doi.org/10.1016/j.energy.2016.08.068).

## Outdoor temperature

`heat_pump.csv` contains Oxford hourly `t2m` values from the 2023
[Renewables.ninja weather export](https://www.renewables.ninja/news/raw-weather-data)
based on NASA MERRA-2 reanalysis. SAGEflex interpolated to 15 minutes.
The Weather Point API v1.0 header credits Renewables.ninja and refers to the
[NASA Earth Science data policy](https://science.nasa.gov/earth-science/earth-science-data/data-information-policy).
Check the
[site terms](https://www.renewables.ninja/about) for your own series for other uses.

## Tariffs

`agent.csv` contains 2025 Agile import and export prices from Octopus
Energy via the third-party [Agile Portal](https://agile.octopushome.net/historical-data),
accessed 26 March 2026. SAGEflex filled clock gaps, converted pence/kWh to
GBP/kWh and interpolated to 15 minutes. The maintainers included the
processed prices for 1.0. SAGEflex grants no additional rights in the tariff records. Please check [Octopus terms](https://octopus.energy/policies/terms-of-use/) for other use especially commercial purposes.

## No warranty

The profiles are provided for reproducible research examples without warranty.
They are a non-contemporaneous composite and must not be represented as one
jointly observed year.
