---
orphan: true
---

# Evaluation

Use {py:func}`sageflex.evaluate` to measure the selected policy on
held-out episodes. Use {py:func}`sageflex.animate_run` to see when and
where that policy changes power.

## Evaluate a saved policy

Pass the run directory and a verified dataset. Relative names start under
the project's `data/` directory. An absolute path works too.

```python
winter = sageflex.evaluate(training.run_directory, data_path="winter")
summer = sageflex.evaluate(training.run_directory, data_path="summer")
```

```bash
sageflex evaluate results/runs/<run> --data-path winter
```

Evaluation uses the selected policy and the normalization fitted during
training. It reads the requested dataset independently of the training
files. Each report records the evaluated dataset and episode IDs. You can
pass the training package for an in-sample check.

When the installed SAGEflex source differs, evaluation warns and records
the current source in `evaluation.json`. To require identical SAGEflex code,
call
`sageflex.evaluate(training.run_directory, data_path="winter", strict_source=True)` or add
`--strict-source` to the command. See [source compatibility](reference/compatibility.md).

## Independent held-out evaluation

The default protocol resets environment physical state for every held-out
episode:

```bash
sageflex evaluate results/runs/<run> --data-path winter --mode independent
```

Use this mode when each test episode starts from reset state. Split membership
is chronological, not randomly sampled. Policy state follows the `Policy` protocol: it is
prepared and reset at every episode boundary, then carried only through active
steps within that episode. Fixed-horizon filler after an early termination is
excluded from cost, constraint, and solver denominators.

`evaluation_batch_size` groups independent episodes into one compiled call
(default: see {doc}`reference/configuration`). This reduces host dispatch, not
the evaluated population. Episodes remain sequential inside a JAX `scan`:
the next random keys and any policy state depend on the previous episode's
actual active steps. The final batch is smaller, never padded or repeated.
Use `1` for single-episode execution. Chronological carry and Python calls with
explicit `initial_state_arrays` retain the single-episode, host-validated reset
boundary regardless of this batch size.

With batches larger than one, `policy.prepare_episode` and `policy.reset` also
run inside that compiled scan. They must use JAX-compatible array operations;
choose `evaluation_batch_size=1` for a custom policy with host-only episode
preparation. This does not relax the JAX requirements on `policy.act_arrays`.

The current evaluator gives the controller only the current observation.
It does not automatically expose future profiles.

## Multi-seed and stochastic evaluation

Evaluate the same test episodes with several independent action/environment RNG
streams:

```bash
sageflex evaluate results/runs/<run> --data-path winter --seeds 101 202 303
```

If `--seeds` is omitted, evaluation uses the `evaluation_seed` recorded in the
run config. Seeds must be unique non-negative integers. Deterministic policy
actions are the default; opt into policy sampling explicitly:

```bash
sageflex evaluate results/runs/<run> --data-path winter --seeds 101 202 303 --stochastic
```

The `protocol_id` identifies the selected policy, mode, deterministic/stochastic
choice, requested episode limit, seeds, and exact per-seed episode timeline.
Each version 1.1 report also has a content-addressed `evaluation_id` binding
that protocol, run identity, actual results, and the **evaluation** runtime
(Python/JAX versions, backend, devices, precision, and numerical settings).
Elapsed times are excluded from the hash. Its authoritative report lives at
`evaluations/<evaluation_id>.json`; `evaluation.json` is a convenient copy of
the latest report. Reports contain each episode, each seed aggregate, and the
aggregate over all seed/episode pairs. They preserve source block ID, real
timeline start and end, manifest step, active step count, economic cost,
boundary flags, physical-unit constraint KPIs, applicability-aware denominators,
solver failure/residual KPIs, and actual per-seed wall time.

### Constraint magnitudes

Each agent/global constraint reports `normalized_cumulative_magnitude` per
episode and `mean_episode_normalized_magnitude` in seed/full aggregates. These
normalized magnitudes use the environment's **learning signal**, including
its physical scales and horizon normalization. Local signals are divided by
the number of devices that define the constraint, with a minimum
denominator of one. Global signals are counted once. Only active transitions contribute. Aggregate means include all evaluated
episodes, with zero contribution when a constraint does not apply. Components
sum to `normalized_constraint_violation_mean` up to floating-point rounding.

For transmission current, an entire episode contributes
$\frac{1}{T}\sum_t \max_{b,e}(I_{t,b,e}/I^{\max}_{b,e}-1)_+$:
the time-averaged worst relative overcurrent across branches and their two ends.
A value of 0.01 is a 1% mean relative excess, not 1% of steps violating.
Early termination retains the configured horizon $T$; it does not rescale the
partial episode to make it appear complete.

`cumulative_magnitude` / `mean_episode_magnitude` retain raw physical units.
`frequency` is the fraction of applicable events that violate the limit.
Fewer violations can still cause a **larger** normalised excess. Normalized magnitude metrics
also appear in `metrics.jsonl` and optional tracking as
`global/transmission_current/mean_episode_normalized_magnitude`, for example.
Older reports without these new fields remain readable; their component
magnitudes cannot in general be recovered from raw maxima or event counts.

The same scalar summaries are published to `metrics.jsonl` with
`kind="evaluation"`, `split="test"`, and the evaluation ID. Repeating the same
results on the same runtime reuses its immutable report and atomically replaces
the corresponding metric row. Different numerical results or runtimes create
separate reports, even with the same protocol: GPU/CPU floating-point variation
is retained as evidence rather than treated as a report conflict. A full deterministic report, a
two-episode smoke report, a stochastic report, and a chronological report have
different IDs and therefore coexist instead of silently overwriting one
another. Optional tracking mirrors every seed under a distinct namespace and
also records the cross-seed aggregate.

For a quick smoke check, limit the number of test episodes per seed:

```bash
sageflex evaluate results/runs/<run> --data-path winter --max-episodes 2
```

In both modes this is an upper limit: a shorter test split is evaluated once,
in chronological order, without repeating episodes to reach the requested count.

This changes the report population and its `evaluation_id`; it is not a
substitute for the declared full evaluation protocol in a published result.

The Python API is equivalent:

```python
import sageflex

result = sageflex.evaluate(
    "results/runs/<run>", data_path="winter",
    evaluation_seeds=(101, 202, 303),
    mode="independent",
    deterministic=True,
)
print(result.aggregate.episode_return_mean)
print(result.aggregate.economic_cost_mean)
print(result.aggregate.normalized_constraint_violation_mean)
print(result.wall_time_seconds)
```

The completion summary shows these test means, the evaluation settings and the
report path. For primal-dual policies, `episode_return_mean` is `None` and the
summary omits it. Compare these means with `training.aggregate` for the selected
policy when validation was enabled. Both results expose `episode_count` and
`step_count` under `aggregate`. Counts include all seeds.

`result.wall_time_seconds` measures policy evaluation, excluding run loading
and report writing. `training.wall_time_seconds` measures the current training
segment including validation.

## Custom baselines from a saved run

Open the saved configuration and dataset through the same path used by
`sageflex.evaluate`. Use the same evaluation data and training normalization for both policies.

```python
import jax.numpy as jnp
from sageflex.algorithm_tools.artifacts import RunBundle
from sageflex.evaluation.policy import FixedPolicy
from sageflex.evaluation.runs import open_evaluation_runtime
from sageflex.evaluation.rollouts import iter_policy_records

def record_cost(previous, current, time_step, actions, telemetry):
    return {"cost": time_step.costs.raw_agent.sum() + time_step.costs.raw_global_extra}

bundle = RunBundle.open("results/runs/<run>")
with open_evaluation_runtime(bundle, data_path="winter") as runtime:
    env = runtime.environment
    policy = FixedPolicy(
        jnp.zeros(env.num_action_components, dtype=jnp.float32),
        runtime.environment_metadata,
    )
    for day, records in iter_policy_records(
        env, policy, evaluation_seed=1001, episode_indices=(0,),
        deterministic=True, record_step=record_cost,
    ):
        print(day, records.keys())
```

This example uses zero **continuous policy commands**, not zero device power.
For categorical actions, pass int32 indices. To replay a trained policy,
import `load_selected_policy` from `sageflex.evaluation.runs` and replace
the `FixedPolicy` assignment with
`policy, _, _ = load_selected_policy(bundle, runtime)`.
The runtime closes its profile provider when the context exits.

## Nominal resets and compact records

`sageflex.evaluate(run, data_path="winter", nominal_reset=True)` uses the environment's nominal
physical initial state. The default, `False`, retains the environment's usual
reset behavior. The saved evaluation protocol records this choice. It is
separate from `mode="chronological_carry"`, which carries physical state after
the first reset.

For large experiments, `sageflex.evaluation.rollouts.iter_policy_records`
accepts a pure JAX function
`record_step(previous_state, next_state, time_step, actions, telemetry)`.
Return a dictionary of arrays; reduce large device arrays inside this function
before the scan stores them. The iterator adds an `active` mask and yields
`(episode_index, host_records)` with only active time rows. It runs independent
test episodes chronologically through the last requested day, including earlier
days needed to preserve policy state and random keys. Pass nominal arrays with
`initial_state_arrays=env.initial_state_arrays(use_random_perturbation=False)`.

`sageflex.viz_tools.dispatch.build_power_bins(device_groups)` returns a JAX
function mapping `(devices,)` power fractions to fixed display-bin means and
an array of bin populations. Groups are ordered integer device-index arrays.
It changes displayed resolution, not device physics. With x64 enabled it uses
the same float64 reduction and float32 output as `block_mean_heatmap`.
`iter_policy_rollouts` remains available when full state/action traces are needed.

For paired experiments, `scan_policy_episode(..., environment_step_keys=keys)`
uses the supplied chronological keys, one per transition. Omit this argument
to retain its normal key splitting. Supply the same reset key separately.
CS4's `paired_training.py` reads these keys and episode IDs from a native run's
`episode_batches/`, not from a reconstructed training schedule. A chunk-mean
training metric is not a per-update cost and must not be paired with one day.

## Animate a saved policy

:::{figure} /_static/gallery/transdistnet.gif
:class: sf-paper
:width: 100%
:alt: Separate transmission and distribution node voltage ranges, line loading and device histories.

A GradMAP policy on Case30 and three IEEE 13-bus distribution networks.
The device totals show power before the transmission model applies its scaling factor.
[Run details](reproducibility/policy-gallery.md#transmissiondistribution)
:::

The policy gallery and training tutorials use the same Matplotlib animation
API. GIF export uses the existing Pillow writer and needs no external encoder.

```python
import sageflex

animation = sageflex.animate_run(
    "results/runs/<run>",
    save_path="dispatch.gif",
    evaluation_seed=1001,
    episode_index=0,
)
```

This replays the selected policy on the first test episode with deterministic
actions. It checks the saved configuration, dataset, and source identity.
If you passed `nominal_reset=True` to `sageflex.evaluate`, pass it to
`sageflex.animate_run` too. This starts the animation from the same device states. See the
{doc}`reproducibility/policy-gallery` for complete training examples.

The animation selects panels for the network, installed devices and
available telemetry. The clock marks the start of
each interval. The SOC and temperature markers show the state at its end.
The faint curves show the rest of the recorded day. Set `peak_hours=(16, 19)`
to shade an interval on the price, heat pump and temperature plots.

- **Total PCC power** is the net import or export across all meters at the shared PCC.
  Import is positive. Export is negative.
- **Total heat pump power**, **Total generator output** and **Total solar output**
  sum the corresponding devices at each step. Generation is positive.
- **Mean battery SOC** is total stored energy divided by total battery
  capacity, expressed as a percentage. **Mean indoor temperature** is
  the arithmetic mean over heat pumps.
- **Node voltage range** covers all energised phases, including the reference
  node. **Peak line loading** is the highest loading relative to the branch
  rating. Coupled systems report transmission (Tx) and distribution (Dx)
  separately. The Dx chart shows limit lines when the networks share bounds.
  The plotted range includes all nodes. Check the configured constraint
  indices when assessing violations.

For a recorded `RolloutTrace`, use `animate_rollout`. Collect grid telemetry
with `include_grid_telemetry=True` in `collect_rollout` or
`collect_policy_rollout`. The saved-run entry point selects it automatically.

```python
from sageflex.viz_tools import animate_rollout

animation = animate_rollout(env, trace, save_path="dispatch.gif", show=False)
```

Network layouts are schematic. Node colour shows the worst phase voltage
and line width shows loading. Failed solves leave missing measurements grey
and display a warning. In coupled systems a failed transmission solve
leaves valid distribution measurements visible.

Custom environments can supply `AnimationTopology(positions, edges,
agent_nodes, labels)`. `positions` is a finite `(nodes, 2)` NumPy array; `edges`
contains zero-based node pairs; `agent_nodes` follows `env.agents` order.
Without a supported network or supplied topology, the tool draws agent
ownership, not an inferred electrical network. Without standard power telemetry,
it displays rewards and normalized violations from `TimeStep`.

Use `frame_stride=2` to display alternate frames without discarding recorded
samples. GIF needs no external encoder; MP4 needs FFmpeg. In a notebook, retain
the returned animation and display `HTML(animation.to_jshtml())`. These are
host-side visualization functions, not JAX-transformed runtime functions.

## Plot training and validation evidence

Save a learning-curve figure to `results/runs/<run>/learning.png`:

```python
import sageflex

sageflex.plot_run_costs("results/runs/<run>")
```

This requires `selection_strategy="validation"`. For final-selection IPPO/MAPPO
runs, use the history-based example in {doc}`how-to/lifecycle` instead. Run it
after test evaluation so all four panels are complete. They show training
cost, validation selection, held-out economic cost, and constraint-violation
frequencies. Test points and bars use only the latest `evaluation.json` report;
older protocols/backends remain saved but are not pooled into these statistics.
Pass `save_path=...` to choose another PNG
location.

## Plot one evaluated dispatch

First evaluate the selected policy, then choose one seed and test episode from
that report:

```bash
sageflex evaluate results/runs/<run> --data-path winter --seeds 1001 1002 1003
sageflex plot-dispatch results/runs/<run> --seed 1001 --episode 0
```

The command saves
`results/runs/<run>/dispatch_test_seed1001_episode0.png`. Use `--output PATH` for a
different PNG path. If `--seed` is omitted, the first seed in the latest
evaluation report is used; `--episode` defaults to zero. The Python equivalent
is:

```python
import sageflex

figure = sageflex.plot_dispatch(
    "results/runs/<run>",
    evaluation_seed=1001,
    episode_index=0,
)
print(figure)
```

For several dispatches, build the network and load the policy once:

```python
figures = sageflex.plot_dispatches(
    "results/runs/<run>", evaluation_seed=1001, episode_indices=(0, 1, 2),
)
```

This returns a tuple of PNG paths in the requested order. Use a distinct output
path for each requested episode.
It still replays preceding episodes to preserve each selected episode's RNG
and policy history; it does not cache or silently reuse a different run.

SAGEflex loads the policy named by `selection.json`, checks run compatibility,
and uses the latest evaluation's deterministic/stochastic setting. Plotting a
later episode first replays the earlier episodes so its RNG and policy state
are unchanged. The title reports the cost computed from this replay. Plotting
does not audit the replay against each field of the saved report. Do not change
the selected policy or dataset between evaluation and plotting.

The compact figure uses these conventions:

- battery power is positive while charging and negative while discharging;
- the system panel includes every device type, including custom passive loads;
  PV/generator meter contributions are negative, so all components sum with
  the same consumption-positive sign convention;
- any difference between the sum of agent meters and slack power appears
  separately as network demand and losses;
- agent meter and slack power are positive for import and negative for
  export;
- battery state is shown as percent of configured capacity;
- heat-pump electricity is in kW and indoor temperature is in degrees Celsius;
- dotted battery lines are end-of-episode targets and shaded temperature bands
  are configured comfort ranges;
- power, load, and tariff stairs cover the control interval in which they were
  applied, while SOC and indoor temperature are placed at that interval's end
  because they are post-action states.

An endpoint dot marks the final SOC/temperature sample (the median for a large
population). Inspect that dot against the terminal target: a step plot's final
vertical segment can otherwise make the terminal deficit hard to see.

When network telemetry is available, the figure also shows distribution voltage
envelopes and transmission voltage/line flow with the actual network's limits,
including when a network is injected directly. Feeders with different voltage
bands show their own color-matched limits; no common voltage envelope is drawn.
Non-converged network values are omitted and labelled, including grid import
and network losses when the distribution solve fails. A transmission-only
failure does not hide valid distribution measurements. Network
rating lines are not arbitrary custom research constraints: a custom ±5 kW
reward/constraint does not change a physical +10/-8 kW network rating.
Panels with up to eight traces show individuals. Larger groups show their
median, 10–90% band, and full min–max range; these are population distributions,
not confidence intervals or constraint guarantees. State-limit lines show the
range of individual targets/comfort bounds, not a shared feasible band.
Select a few agents to inspect their individual devices and limits:

```console
sageflex plot-dispatch results/runs/<run> --agents home_0 home_1 --output selected.png
```

The system panel always includes **all** agents, even when individual panels
are filtered. Selection and population summaries do not discard rollout data.

`plot-dispatch` currently accepts only the latest `independent` evaluation.
Chronological-carry plots require a different multi-episode presentation and
are rejected rather than silently resetting the selected episode. Full
per-step telemetry remains opt-in and is not added to training rollouts,
`metrics.jsonl`, or evaluation JSON reports. Plotting does not write tracking
metrics or contact W&B.

The grouped `plot_rollout` and `animate_rollout_grid` views also mark failed
solves explicitly; the animation shows affected buses and lines in gray.
Display arrays omit failed measurements, but `RolloutTrace.telemetry` retains
the original solver outputs for diagnosis. Transmission and distribution use
their respective convergence flags.

## Chronological state carry

Use chronological carry only when the dataset split is a real adjacent time
sequence and the research question requires physical state continuity:

```bash
sageflex evaluate results/runs/<run> --data-path winter --mode chronological_carry
```

Before carrying state, SAGEflex checks every adjacent pair for these conditions:

- `source_block_id` increases by exactly one;
- `manifest_step` is unchanged;
- `independent_segment_id` is unchanged (`None` denotes a continuous source);
- `next.timeline_start == previous.timeline_end + manifest_step`.

The previous rollout must also have completed its full episode window. Early
termination leaves unsimulated time, so carrying into the next episode raises
an error rather than silently skipping that time or resetting the state. A
final partial episode can still be reported; `independent` evaluation does not
carry state across this boundary.

Any source-block gap, split wraparound, timestamp gap, changed manifest step,
or declared independent-segment crossing raises an error. Consecutive integer
time indices do not make independent days a continuous physical trajectory.
Use `independent` for those days, or select a carry window within one segment.
The mode carries only the environment's
declared physical-state arrays. Policy episode state is still prepared/reset at
every boundary according to its own protocol. Use `independent` unless the
research question specifically requires physical state continuity.

## Selection and data separation

Training selects a policy from validation records only when the config declares
`selection_strategy="validation"`, a positive `validation_fraction`, and non-empty
`validation_seeds`. The [validation criterion](training.md#select-a-policy-without-test-leakage)
and its evidence are recorded in `selection.json`. Evaluation loads the selected
policy directly. Standard algorithms report the fixed-penalty return even when
validation ranked policies by constraint violation and cost. Primal-dual
algorithms report cost and violations without a fixed-penalty return.

The default `selection_strategy="final"` always names the last training policy.
Optional {doc}`validation monitoring <training>` reports its score without
ranking checkpoints. Only evaluation opens test data.

Training reads the training and validation episodes. Evaluation reads the
selected package and uses the normalization saved with the policy.

## Reproducing a report elsewhere

Copying only a `.msgpack` file is insufficient. Evaluation requires:

1. the complete run directory;
2. the identified compatible source checkout/package, including any recorded
   tracked patch;
3. the dataset recorded in the evaluation report.

Evaluation verifies and loads the run's `config.py`. It imports custom
implementations from your project. Keep these modules available even if you
move the original configuration or start a new notebook session.
To replay an evaluation after moving its profiles, supply the new path to
`plot_dispatch`. The contents must match the dataset recorded in the latest
evaluation report.

## Plotting function reference

```{eval-rst}
.. autofunction:: sageflex.viz_tools.plot_training_curves

.. autofunction:: sageflex.viz_tools.plot_run_costs

See :func:`sageflex.animate_run` for animation options.

.. autofunction:: sageflex.viz_tools.animate_rollout

.. autoclass:: sageflex.viz_tools.AnimationTopology
```
