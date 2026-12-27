# Checkpoints, policies, and resume

SAGEflex stores a resume checkpoint and a separate inference policy.

Resume checkpoint
: Complete learner state for continuing the same run: parameters, optimizer
  state, algorithm counters, constraint multipliers where applicable, and PRNG state.

Inference policy
: Parameters and architecture metadata for action selection during evaluation
  and dispatch. It cannot resume optimization.

Both use a versioned header, a content hash, and a payload encoded by the
algorithm. Writers publish atomically so an interruption leaves either the previous
complete artifact or the next complete artifact, not a half-written file.

The built-in learners accept both `jax.random.key(seed)` (typed keys) and
`jax.random.PRNGKey(seed)` (legacy keys). Typed-key checkpoints store the key's
bits and PRNG implementation together, preserving the stream on restore even
when the initialization template uses a different key implementation. Legacy
keys keep their existing checkpoint encoding; ordinary CLI training still
uses legacy keys. This does not bypass run source-compatibility checks.

## Resume

Resume uses an explicitly saved checkpoint. The runner propagates exceptions
and interrupts; it does not roll back a partial chunk or repair a partially
written run. Check that the run contains a complete checkpoint before resuming.

Pass the run directory alone. Resume loads the run's `config.py` and
imports custom code from the project. You can edit your notebook or move
the original input file. Keep the project modules and dependencies used
for training available. Use `sageflex.load_config` and start a new run
to change a scientific setting.

```shell
uv run sageflex train --resume results/runs/<run>
```

Resume validates run identity, current source fingerprint, resolved scientific
configuration, dataset identity, algorithm definition/callables, checkpoint format,
and content hash. Resume requires matching package contents even when
[ordinary evaluation](compatibility.md) would only warn. Pass explicit
overrides to change run operations.

```shell
uv run sageflex train --resume results/runs/<run> \
  --resume-option log_each_update=true --resume-option evaluation_batch_size=2
```

Each repeatable `--resume-option` takes `FIELD=JSON`: use `true`/`false` for
booleans, numbers for sizes, `null` for an unset optional value, and a quoted
JSON string such as `--resume-option 'data_storage="memory"'` in a POSIX
shell. Python callers use the same boundary:

```python
import sageflex

result = sageflex.train(
    resume_from="results/runs/<run>",
    resume_options={"log_each_update": True, "evaluation_batch_size": 2},
)
```

Allowed fields are `checkpoint_interval_chunks`, `max_resume_checkpoints`,
`evaluation_batch_size`, `data_storage`, `training_device_ids`, `log_each_update`, `run_name`,
`runs_directory`, `tracking_mode`, `tracking_entity`, and `tracking_project`.
Their normal config validation still applies; an existing tracking mirror
also retains its identity checks. `run_name` and `runs_directory` do not move
or rename the resumed run. Overrides apply to that invocation only and are
recorded as `metadata.json` → `details.last_resume_operational_config`.
The saved `config.py`, source hashes and run identity remain unchanged.

`training_device_ids` changes placement, not the global environment count or
learner state shape. Python resume may pass `(0, 1)` to use two local devices,
or `None` to return to single-device execution. Keep `num_parallel_envs` fixed.
Changed reduction order can produce small numerical differences; this is not
a bitwise-reproducibility guarantee. See {doc}`../training` for hardware limits.

If all training updates were saved before validation or final policy publication
failed, resume retries the remaining validation/export without another learner
warm-up. The returned training metrics remain those of the last saved training
record; finalization does not replace them with a new rollout.
Likewise, stopping a resumed run before its first new chunk commits preserves
the saved metrics rather than reporting the warm-up diagnostic as training.

Keep the saved `config.py` unchanged. Resume checks the package and the
recorded implementation hashes. Keep the matching project code, including
any modules that your functions import. SAGEflex does not archive those
modules. To change learning rates, seeds or datasets, start a new experiment.

## Evaluation selection

```shell
uv run sageflex evaluate results/runs/<run> --data-path test --seeds 1001 1002
```

The evaluator reads `selection.json`; users do not choose a policy filename.
Validation selection and intentional final-checkpoint selection are distinct
protocols. Test outcomes never retroactively change the selected policy.

Cross-source loading of old learner internals is not promised. Reproduce an
old run with its recorded source and environment; consult release notes when a
format version changes.
