# Newcomer issue drafts

These are ready-to-file drafts for contributor onboarding. Maintainers can
copy them into the relevant release or community milestone when it opens.

## Add a hand-computed passive-demand scaling example

**Scope:** documentation and one numerical unit test.

Add a three-step example showing how a unitless demand profile is multiplied by
`peak_power_kW`, assigned to an agent, and included in net power. Use plain
NumPy expected values and name every shape and unit. Do not change runtime code.

**Acceptance:** the example test passes and the dataset-authoring guide links to
it.

## Improve one config-path validation message

**Scope:** config loader and its focused test only.

Choose one existing nested config error whose path is ambiguous. Make the
message identify the exact list index and field without changing accepted
inputs or adding a fallback.

**Acceptance:** one invalid fixture proves the full path and the config-loader
suite remains green.

## Add one telemetry series to a tutorial plot

**Scope:** an existing tutorial plus the standard rollout telemetry schema.

Plot one already-recorded telemetry value with a labelled unit. If the value is
not in the schema, add it through the existing opt-in telemetry contract and a
shape/dtype test; do not read private environment attributes from plotting
code.

**Acceptance:** the notebook executes in reduced CI mode and the telemetry
contract test passes.

## Document one benchmark JSON field

**Scope:** benchmark documentation only.

Explain one existing timing or memory field, including what is excluded and
why it cannot be inferred from GPU utilization.

**Acceptance:** the wording matches the benchmark schema and exact replay
command.
