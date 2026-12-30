<!--
Use [Type] scope: description, e.g. [Fix] networks: Handle single-phase loads
Types: Feat, Fix, Refactor, Perf, Doc, Test, CI, Chore, Misc
An optional hardware tag goes after the type, e.g. [Perf] [AMD] networks: Reduce solve time
-->

## Research change

Describe the experiment capability, numerical correction, or simplification.

## Evidence

- [ ] Focused tests cover the changed contract or equation.
- [ ] Shape and dtype comments document non-obvious large arrays.
- [ ] CPU/GPU performance was checked when a compiled hot path changed.
- [ ] Documentation and the smallest executable example were updated.
- [ ] No private data, credentials, generated run bundle, or source-bearing
      artifact is included.
- [ ] No package, release, tracking run, or artifact was published without
      explicit project-owner authorization.

## Compatibility boundary

List intentionally changed public behavior. Do not add an undeclared fallback.
