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

For citation, use the repository `CITATION.cff` and record the exact release or
commit from `source.json`. A package version alone does not identify a dirty or
locally extended experiment.
