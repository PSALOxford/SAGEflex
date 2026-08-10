# Add a benchmark

Decide first whether the result measures a kernel, end-to-end training,
evaluation, scaling, correctness, or a scientific outcome. Do not combine
these into one unqualified steps-per-second number.

## Required record

Store machine-readable raw output with:

- source release/commit and dirty-state policy;
- scenario and exact problem dimensions;
- resolved config and algorithm;
- Python, JAX, backend, driver, and package versions;
- hardware and visible device;
- compilation inclusion, warm-up, repetitions, and seeds;
- aggregation definition, throughput unit, and memory definition;
- exact reproduction command.

Architecture records use the schemas and runners under
`benchmarks/architecture/`. Scientific baseline records use
`benchmarks/science/science_baseline.schema.json` and are exported from
ordinary validated run/sweep bundles. Rendered Markdown is derived evidence;
the JSON remains authoritative.

Validate the relevant schema and renderer rather than hand-editing generated
results. A normal pull request may validate an existing record and run a tiny
smoke case; expensive baselines belong to an explicit manual or scheduled
protocol.

See {doc}`../reproducibility/methodology`, {doc}`../benchmarks`, and
{doc}`../science-baselines`.
