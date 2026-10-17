# Architecture decisions and history

The concise current mental model is {doc}`../concepts/mental-model`. This page
preserves design decisions and historical implementation evidence for
contributors; it is not the first-run path.

## Accepted decisions

```{toctree}
:maxdepth: 1

../architecture/adr/001-environment-transition-protocol
../architecture/adr/002-device-state-layout
../architecture/adr/003-network-block-contract
../architecture/adr/004-sibling-network-environments
../architecture/adr/005-device-action-layout
../architecture/adr/006-ippo-execution-and-parameter-groups
../architecture/adr/007-independent-ippo-mappo-primal-dual
../architecture/adr/008-qmix-and-primal-dual-qmix
../architecture/adr/009-verified-reusable-profile-data
../architecture/adr/010-project-local-environment-classes
../architecture/adr/011-project-local-algorithm-entries
../architecture/adr/012-direct-environment-class-selection
../architecture/adr/013-gradma-gradmap
../architecture/adr/014-differentiable-environment-cores
../architecture/adr/015-direct-authoring-contracts
../architecture/adr/016-configurable-sparse-power-flow-solvers
../architecture/adr/017-adaptive-converged-root-power-flow
../architecture/adr/018-multiple-distribution-feeders
../architecture/adr/019-project-local-import-lifetime
../architecture/adr/020-single-environment-base
../architecture/adr/021-direct-research-execution
../architecture/adr/022-domain-packages
../architecture/adr/template
```

## Numerical derivative evidence

```{toctree}
:maxdepth: 1

../architecture/certifications/hems-copper-plate-action-v2
../architecture/certifications/distnet-implicit-action-v1
../architecture/certifications/trans-distnet-implicit-action-v1
../architecture/certifications/hems-v0-action-v1
```

## Historical roadmap

{doc}`../architecture-roadmap` records the phased migration and its evidence.
Sections describing pre-migration debt are historical and must not override the
current source, accepted ADRs, or public reference.

```{toctree}
:hidden:

../architecture-roadmap
```
