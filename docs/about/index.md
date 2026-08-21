# About SAGEflex

SAGEflex stands for **Scaling-up Agents-based Grid-Edge Flexibility**. It is
pre-1.0 research software for JAX-native multi-agent coordination of grid-edge
flexibility. It prioritizes legible physical equations, exact-shape
heterogeneous execution, chronological data boundaries, and self-describing
local experiments.

## Scope

Current built-ins cover HEMS, distribution, and one-way coupled
transmission-distribution environments; battery, heat-pump, demand, solar, and
generator devices; IPPO, MAPPO, QMIX, and their projected primal-dual variants.
Experimental GradMA and GradMAP learners differentiate the implicit DistNet
path and reject non-converged or non-finite gradient rows. The platform does
not claim formal safety, universal grid-model validity,
bitwise accelerator reproducibility, or a distributed training service.

## Cite and identify

Use the repository `CITATION.cff`. A research result should also name the exact
release/commit and preserve its run directory, because a version alone cannot
identify a dirty patch, dataset, or resolved configuration.

## Project records

- {doc}`../api-stability` — public, provisional, and internal interfaces.
- {doc}`architecture` — accepted ADRs, numerical validation records, and historical
  architecture roadmap.
- {doc}`../releasing` — verification and publication boundary.
- {doc}`documentation-audit` — why this website is organized as a research
  interface.
- Repository `CHANGELOG.md` — user-visible changes and migrations.

```{toctree}
:maxdepth: 1

documentation-audit
architecture
../api-stability
../releasing
```
