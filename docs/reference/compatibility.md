# Compatibility and maturity

SAGEflex is **pre-1.0 research software**. The CLI workflow, top-level Python
functions, environment reset/step protocol, verified data contract, stable
network boundary, and versioned run artifacts are public. Algorithm extension
objects, telemetry, provider internals, and concrete solver measurements remain
provisional.

The standard built-in learners are IPPO, MAPPO, QMIX and their named
primal-dual variants. `differentiable_hems` is experimental and intentionally
restricted to the certified one-agent, four-step differentiable HEMS example;
its presence in the algorithm catalogue does not imply general environment or
network support.

The complete authoritative classification is {doc}`../api-stability`. In
short:

- **Public** changes are documented and normally receive migration guidance.
- **Provisional** interfaces may change as experiments expose better designs.
- **Internal** names, including private JAX buffers and cache layout, have no
  compatibility promise.
- **Planned** functionality appears only in {doc}`../architecture-roadmap`, not
  in tutorials or this reference.

Scientific correctness fixes may change numerical results even on a public
surface. Such changes must explain the affected semantics and evidence. No
current learner provides a formal safety guarantee; constraint metrics report
empirical behavior under the recorded protocol.

## Current pre-1.0 config migration

Environment selection no longer uses built-in `env_name` lookup or the former
project-local `environment_type` field. Import the class and assign it through
the single `environment` field:

```python
from sageflex.envs import HEMS

config = dict(
    environment=HEMS,
    # ordinary experiment fields...
)
```

This applies equally to built-in and project-local environments. Existing run
bundles remain bound to the exact source revision that created them; use that
recorded source to evaluate or resume a pre-migration run.

For citation, use the repository `CITATION.cff` and record the exact release or
commit from `source.json`. A package version alone does not identify a dirty or
locally extended experiment.
