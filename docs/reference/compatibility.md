# Compatibility and maturity

## Execution source versus provenance

Training records a digest of the entire installed package and separate hashes
for the selected algorithm, environment, network, devices and episode provider.
Keep custom project modules under version control. When the project loader
imports a module again, its contents must match the training record.
The initial record lives in `source.json`. If validation first imports a
policy dependency, the runner records its digest in
`metadata.json` under `details.validation_project_files`. Both evaluation
and checkpoint resume use these records.

Evaluation checks the saved configuration, training normalization, environment,
policy shapes and selected implementations. It verifies the requested dataset
separately and records its identity in the evaluation report. A change confined to
the package digest, such as editing a plotting function, emits a warning.
The evaluation report records the executing source. Matching entry points
alone cannot establish that all their dependencies are equivalent.

Use `sageflex.evaluate(run, data_path="test", strict_source=True)` or
`sageflex evaluate RUN_DIR --data-path test --strict-source` to require the recorded package
contents too. Checkpoint resume always uses this stricter comparison because
the learner continues with saved optimizer and rollout state. An editable
installation and a wheel can match when they contain the same package files.

Runs whose source document lacks `package_tree_sha256` use the legacy exact-source
identity and require their recorded software. Their missing content evidence
is not reconstructed by guessing or rewriting old artifacts. Numerical results
can still differ across hardware with compatible source.

## User-audit corrections

Deterministic IPPO/MAPPO inference now passes the unsquashed Gaussian mean
without an extra `[-1, 1]` clip, matching the policy-command semantics used in
training. Built-in devices still clip their execution commands. Custom hooks
that depend on out-of-range commands can therefore produce different evaluation
rewards or constraints; keep this correction explicit when comparing runs.

Distribution placement now excludes delta connections with a missing endpoint
phase (for example, C–A at IEEE13 bus 646, which has only B/C). Explicit invalid
`net_index` values fail during construction. The smaller candidate set can also
change random seed-to-meter assignments; use explicit valid indices when keeping
a study's topology fixed, and do not pool old and new runs as identical scenarios.

Terminal device constraint frequencies now count final-transition checks, not
all timesteps. Earlier `soc_end`/`temp_end` frequencies were diluted by episode
length; accumulated violations, rewards, and device dynamics are unchanged.
Keep this metric-definition change explicit when comparing old and new runs.

Evaluation report `1.1.0` separates `protocol_id` from the runtime-and-result
content-addressed `evaluation_id`. Existing `1.0.0` reports remain readable;
the normal source-compatibility rules still apply to replay or evaluation.
New CPU/GPU evaluations retain their own runtime metadata and numerical
results rather than requiring bitwise equality with an older report.

## Current interfaces

The saved `config.py` imports classes and functions by module name, such as
`envs.charging_env.ChargingEnv`. Keep the modules and dependencies available
when you move a project. Use the recorded SAGEflex revision for older runs.
Operational resume overrides keep the same source checks.
See {doc}`checkpoints`.

The CLI workflow, top-level Python
functions, environment reset/step protocol, verified data contract, stable
network boundary, and versioned run artifacts are public. Algorithm extension
objects, telemetry, provider internals, and concrete solver measurements remain
provisional.

The standard built-in learners are IPPO, MAPPO, QMIX and their named
primal-dual variants. GradMA and GradMAP are experimental continuous-action
learners that require finite environment gradients and converged forward
power-flow steps.

The complete authoritative classification is {doc}`../api-stability`. In
short:

- **Public** changes are documented and normally receive migration guidance.
- **Provisional** interfaces may change as experiments expose better designs.
- **Internal** names, including private JAX buffers and cache layout, have no
  compatibility promise.
- **Planned** functionality is not documented as available in tutorials or
  reference pages.

Scientific correctness fixes may change numerical results even on a public
surface. Such changes must explain the affected semantics and evidence. No
current learner provides a formal safety guarantee; constraint metrics report
empirical behavior under the recorded protocol.

## Migrating environment configurations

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

The former `EnvLogic` callback bundle was also removed. Put agent/device specs
on the environment class and override the named `GridEnv` methods directly.
Runtime differentiability signatures and the special `differentiable_hems`
learner were removed with them: use the ordinary physical-action transition,
validate derivatives numerically, and check actual solver convergence and
finite gradients. See the [differentiability boundary](algorithms.md#differentiability-boundary).

The same cleanup replaced abbreviated or misleading names elsewhere. Configs
must use the current names directly; the loader does not keep silent aliases.

The experimental differentiable learners now follow the same identity rule as
IPPO, MAPPO, and QMIX: `gradma` and `gradmap` mean fixed penalties, while
`prdl-gradma` and `prdl-gradmap` mean projected dual ascent. Pre-split run
bundles remain evaluable only with their recorded source snapshot; they are not
silently reinterpreted under the new names.

Distribution power flow now uses one maintained Z-bus implementation. Replace
the former compound derivative field as follows:

| Previous `distribution_pf_mode` | Current field |
|---|---|
| `"forward"` | `distribution_derivative="implicit"` |
| `"implicit_bicgstab"` | `distribution_derivative="implicit"` |
| `"unrolled"` | `distribution_power_flow="explicit_zbus"`, `distribution_linear_solver="native_bicgstab"`, `distribution_derivative="unrolled"` |

The first mapping preserves Z-bus forward values while attaching the default
implicit VJP; solver reports and convergence semantics are unchanged.

| Previous name | Current name |
|---|---|
| `env_kwargs` | `environment_options` |
| `EnvParams` / `env_params` | `EnvironmentParameters` / `environment_parameters` |
| environment constructor `mode` | `data_split` |
| `profile_data` | `profile_assignments` |
| `action_nbins` | `discrete_action_bins` |
| `num_envstep_per_update` / `rollout_steps` | `steps_per_environment_per_update` |
| `num_primal_steps` | `training_updates` |
| `num_dual_iterations` | `dual_updates` |
| `primal_steps_per_dual` | `policy_updates_per_dual_update` |
| `constraint_coeffs` | `constraint_penalties` |
| `constraint_lrs` | `dual_learning_rates` |
| `constraint_regime` / `constraint_mode` | `AlgorithmDefinition.primal_dual` for training and `selection_criterion` for validation |
| `transmission_num_iterations` | `transmission_max_iterations` |
| `validation_prop` | `validation_fraction` |
| `split_seed` | `training_episode_order_seed` |
| `anneal_lr` | `anneal_learning_rate` |
| `clip_eps` | `clip_epsilon` |
| `ent_coef` | `entropy_coefficient` |
| `vf_coef` | `value_loss_coefficient` |
| `max_grad_norm` | `max_gradient_norm` |
| `init_log_std` | `initial_log_std` |
| `chunk_updates` | `updates_per_chunk` |
| `checkpoint_every_chunks` | `checkpoint_interval_chunks` |
| `validation_every_chunks` | `validation_interval_chunks` |
| `debug_per_update` | `log_each_update` |
| `run_root` | `runs_directory` |
| `capacity_scaler` | `capacity_scale` |
| `substation_p_kW` / `substation_q_kVAr` | `slack_p_kW` / `slack_q_kVAr` |
| `substation_p_abs_kW` / `substation_q_abs_kVAr` | `slack_p_abs_kW` / `slack_q_abs_kVAr` |
| `substation_power_kW` / `substation_reactive_power_kVAr` | `slack_power_kW` / `slack_reactive_power_kVAr` |
| HEMS `substation` / `substation_kW` | `pcc` / `pcc_kW` |
| `substation_import_limit` / `substation_export_limit` | `pcc_import_limit` / `pcc_export_limit` |
| `substation_import_limit_kW` / `substation_export_limit_kW` | `pcc_import_limit_kW` / `pcc_export_limit_kW` |
| `substation_cap` / `substation_cap_reverse` | `pcc_import_limit` / `pcc_export_limit` |
| `nonlinear_eff_mode` | `use_nonlinear_efficiency` |
| `DeviceSpec.block_cls` | `DeviceSpec.block_class` |
| `ConstraintSpec.*_margin_result_field` | `ConstraintSpec.*_margin_field` |
| `substation_reverse_cap_kW` | `pcc_export_limit_kW` |
| `ScenarioBatch` | `EpisodeBatchWithMetadata` |
| `ScenarioSnapshot` / `ScenarioIterator` | `EpisodeScheduleSnapshot` / `EpisodeBatchIterator` |
| `PolicyInfo.info_names` / `values` | `PolicyDiagnostics.diagnostic_names` / `agent_diagnostics` |
| checkpoint header `scenario` | `episode_schedule` |

Project-local algorithms put an imported `AlgorithmDefinition` directly in
`config["algorithm"]`. Its main fields are `config_class`, `build_learner`,
`load_policy`, and `decode_policy_config`. A `Learner` follows the direct
`initialize → update → build_policy` lifecycle.
`ExperimentRuntime.environment` replaces the ambiguous `env` field.
The episode provider now uses `get_episode_profiles(...)` for a raw profile
tree and `get_episode(...)` for the profile tree plus source metadata; the
ambiguous `get(...)` method was removed.

For citation, use the repository `CITATION.cff` and record the exact release or
commit from `source.json`. A package version alone does not identify a dirty or
locally extended experiment.
