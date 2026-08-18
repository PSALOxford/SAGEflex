# Checkpoints, policies, and resume

SAGEflex stores two deliberately different artifacts.

Resume checkpoint
: Complete learner state: parameters, optimizer state, algorithm counters,
  constraint multipliers where applicable, and PRNG state. It exists to
  continue the same run.

Inference policy
: Minimal parameters and architecture metadata needed for action selection. It
  exists for evaluation and dispatch and cannot resume optimization.

Both use a versioned header, a content hash, and opaque algorithm-owned bytes.
Writers publish atomically so an interruption leaves either the previous
complete artifact or the next complete artifact, not a half-written file.

## Resume

```shell
uv run sageflex train path/to/original_config.py --resume runs/<run>
```

Resume validates run identity, current source fingerprint, resolved scientific
configuration, dataset identity, algorithm definition/callables, checkpoint format,
and content hash. Operational fields that are explicitly allowed to change are
handled separately from scientific identity. If validation fails, fix the
source/data mismatch or use the recorded source; do not rename arbitrary files
to bypass it.

## Evaluation selection

```shell
uv run sageflex evaluate runs/<run> --seeds 1001 1002
```

The evaluator reads `selection.json`; users do not choose a policy filename.
Validation selection and intentional final-checkpoint selection are distinct
protocols. Test outcomes never retroactively change the selected policy.

Cross-source loading of old learner internals is not promised. Reproduce an
old run with its recorded source and environment; consult release notes when a
format version changes.
