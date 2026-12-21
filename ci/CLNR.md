# Household demand profiles

Derived from R. Wardle et al., [CLNR TC1a domestic smart meter data](https://www.networkrevolution.co.uk/resources/project-data/).
Credit the Customer-Led Network Revolution project, Northern Powergrid,
British Gas, Durham University, Newcastle University and EA Technology.
The project received support from Ofgem's [Low Carbon Networks Fund](https://www.ofgem.gov.uk/sites/default/files/docs/2015/05/clnr-g026_project_closedown_report_final_v2.pdf#page=9).

The [UKERC catalogue](https://ukerc.rl.ac.uk/cgi-bin/dataDiscover.pl?Action=detail&dataid=08bf6217-64ed-4648-a335-f7cd054ae11e)
links the source licence. These adapted profiles are distributed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Retain attribution, link the licence, describe changes and apply the same
licence when sharing adaptations. No warranty is provided.

SAGEflex selected households by coverage, filled missing readings, selected
365 daily segments and divided each series by its maximum. See
`provenance.json` for dates and transformations. `demand.npy` contains
unitless half-hourly shapes indexed by household, day and interval.
Each day is an independent episode. The archive contains no tariff, weather
or generation profiles. The software licence is separate.
