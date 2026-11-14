---
orphan: true
---

# API status

SAGEflex is pre-1.0 research software. Interfaces can change before 1.0;
scientific correctness fixes can also change numerical results.

| Status | Interfaces | Compatibility |
| --- | --- | --- |
| Public | Top-level Python functions, CLI, environment reset/step, verified profile format and versioned run files | Changes must document affected behavior and any migration. |
| Provisional | Algorithm/configuration classes, extension interfaces, concrete state fields, telemetry and numerical measurements | May change without compatibility aliases. |
| Internal | Private functions, learner buffers, caches and implementation-only fields | No compatibility promise. |

Use {doc}`reference/python-api` for callable signatures,
{doc}`reference/configuration` for configuration fields and
{doc}`reference/compatibility` for saved-run restrictions.

## Extending SAGEflex

Subclass `GridEnv` or a concrete environment for new equations. Define devices
with their `DeviceSpec` and any external-data schema. Import an
`AlgorithmDefinition` directly from a built-in or local algorithm module.
The tutorials provide complete examples; internal runner or cache layouts are
not extension interfaces.

## Saved experiments

Evaluation and resume check the recorded implementation, configuration and data.
Use an old run's recorded source rather than rewriting its identity. Equal
seeds do not guarantee bitwise-equal GPU results.

Constraint penalties, device-local clipping and primal-dual updates are not
formal safety guarantees. Report measured violations with their physical
meaning and experiment protocol.

## Maintenance records

Accepted design decisions remain in `docs/architecture/adr/` in the source
repository. Historical proposals are not descriptions of current availability.
For development checks and releases, see {doc}`contributing` and {doc}`releasing`.
