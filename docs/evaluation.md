# Evaluation

Evaluation starts from one authoritative training run, not from a config and a
manually selected checkpoint:

```bash
sageflex evaluate runs/<run>
```

SAGEflex opens and validates the run bundle, reconstructs its copied config in
a compatible source checkout/package, rebuilds the content-identified dataset,
and loads the inference-only policy named by `selection.json`. Algorithm,
environment, layout/shape, source, dataset, normalization, and config
fingerprints are checked before policy parameters are decoded or applied.

## Independent held-out evaluation

The default protocol resets environment physical state for every held-out
episode:

```bash
sageflex evaluate runs/<run> --mode independent
```

This is the appropriate default when test episodes are an independently
sampled split. Policy state follows the declared `Policy` protocol: it is
prepared and reset at every episode boundary, then carried only through active
steps within that episode. Fixed-horizon filler after an early termination is
excluded from cost, constraint, and solver denominators.

The current evaluator exposes only the current observation to the controller;
future profiles are not an implicit oracle information set.

## Multi-seed and stochastic evaluation

Evaluate the same test episodes with several independent action/environment RNG
streams:

```bash
sageflex evaluate runs/<run> --seeds 101 202 303
```

If `--seeds` is omitted, evaluation uses the `evaluation_seed` recorded in the
run config. Seeds must be unique non-negative integers. Deterministic policy
actions are the default; opt into policy sampling explicitly:

```bash
sageflex evaluate runs/<run> --seeds 101 202 303 --stochastic
```

Every invocation has a canonical `evaluation_id` derived from its selected
policy, mode, deterministic/stochastic choice, requested episode limit, seeds,
and exact per-seed episode timeline metadata. Its authoritative report lives at
`evaluations/<evaluation_id>.json`; `evaluation.json` is a convenient copy of
the latest report. Reports contain each episode, each seed aggregate, and the
aggregate over all seed/episode pairs. They preserve source block ID, real
timeline start and end, manifest step, active step count, economic cost,
boundary flags, physical-unit constraint KPIs, applicability-aware denominators,
solver failure/residual KPIs, and actual per-seed wall time.

The same scalar summaries are published to `metrics.jsonl` with
`kind="evaluation"`, `split="test"`, and the protocol ID. Re-evaluating the same
protocol and seed atomically replaces that row. A full deterministic report, a
two-episode smoke report, a stochastic report, and a chronological report have
different IDs and therefore coexist instead of silently overwriting one
another. Optional tracking mirrors every seed under a distinct namespace and
also records the cross-seed aggregate.

For a quick smoke check, limit the number of test episodes per seed:

```bash
sageflex evaluate runs/<run> --max-episodes 2
```

This changes the report population and its `evaluation_id`; it is not a
substitute for the declared full evaluation protocol in a published result.

The Python API is equivalent:

```python
import sageflex

result = sageflex.evaluate(
    "runs/<run>",
    evaluation_seeds=(101, 202, 303),
    mode="independent",
    deterministic=True,
)
print(result.aggregate.economic_cost_mean)
```

## Chronological state carry

Use chronological carry only when the dataset split is a real adjacent time
sequence and the research question requires physical state continuity:

```bash
sageflex evaluate runs/<run> --mode chronological_carry
```

Before carrying state, SAGEflex proves for every adjacent pair that:

- `source_block_id` increases by exactly one;
- `manifest_step` is unchanged;
- `next.timeline_start == previous.timeline_end + manifest_step`.

Any source-block gap, split wraparound, timestamp gap, or changed manifest step
raises an error. Built-in proportional splitting produces contiguous temporal
train/validation/test ranges, but imported explicit split artifacts are still
revalidated before state is carried. The mode carries only the environment's
declared physical-state arrays. Policy episode state is still prepared/reset at
every boundary according to its own protocol. Use `independent` unless the
research question specifically requires physical state continuity.

## Selection and data separation

Training selects a policy from validation records only when the config declares
`selection_strategy="validation"`, a positive `validation_prop`, and non-empty
`validation_seeds`. `selection.json` records the explicit soft/hard constraint
regime and its evidence. Soft RL maximizes equal-seed-mean episode return. Hard
RL first applies the declared feasibility tolerance to the worst seed, then
minimizes mean cost; if infeasible, it minimizes violation first. The separate
`selection_strategy="final"` mode requires no validation split or seeds and
names the final training policy explicitly. Test data is opened only by
evaluation, never as a fallback model-selection split.

Training runtimes may access train/validation; evaluation runtimes may access
train/test. Normalization always comes from the recorded training episode IDs.

## Reproducing a report elsewhere

Copying only a `.msgpack` file is insufficient. Evaluation requires:

1. the complete run directory;
2. the identified compatible source checkout/package, including any recorded
   tracked patch;
3. the available dataset whose portable content identity matches
   `dataset.json`.

The copied `config.py` is the authoritative experiment intent; evaluation does
not reread a mutable original config. Evaluate from compatible recorded source,
then relocate a missing machine-local dataset without changing its identity:

```bash
sageflex evaluate runs/<run> --data-path /datasets/my_profiles
```

The override changes only where the data is found. Its manifest and portable
content fingerprint must still match `dataset.json`. Run metadata records the
exact training, split, and default evaluation seeds separately.

The Python equivalent is
`sageflex.evaluate("runs/<run>", data_path="/datasets/my_profiles")`.
