# CS4: stress-matched single-device learning

## Maintained implementation

General execution now lives in SAGEflex: the production battery handles the
zero-command endpoint, `Policy.act_arrays` handles inference, and
`scan_policy_episode` runs the full physical transition for evaluation and
dispatch. The local evaluation wrapper retains only CS4's nominal daily-reset
protocol. Cache export/install and display binning also use core functions.
There is no private fast battery or algorithm-specific action adapter.

The single-device/repeated-feeder scenario below remains a different explicit
model: its passive demand/PV belong to meters. It is not the equivalent of a
full-device model and is not needed for the core construction optimizations.
Historical records and frozen source snapshots retain their original meanings.

## Completed corrected million-agent experiment

The 2026-11-16 corrected run completed on one NVIDIA RTX PRO 5000 Blackwell:
1,020,000 independent one-device agents, 1,024,206 network nodes and one
parallel environment. It completed 370 fresh updates, 29,600 Adam steps,
all 365 training days, final-policy reload and 31 held-out days. Both
controllers use the same explicit zero-command battery endpoint extension.

Mean held-out costs are 551,170.8420 GBP/day for GradMAP and 586,879.5615 for
naive controls. The paired difference, GradMAP minus naive, is
-35,708.7195 GBP/day; cost is lower on all 31 days. Global voltage events
are 176/2976 versus 283/2976 applicable transitions. These are transitions
with at least one violating node, not fractions of nodes. Some device-family
event rates increase; the experiment does not establish feasible control.

The declared paired baseline completed all 370 original training-day/key
replays. The fixed training-day-120 illustration records both complete
96-by-1,020,000 control arrays. Naive and GradMAP have 36 and 30 voltage-event
transitions, with peak voltages 1.19409 and 1.16718 pu. This training-day
illustration is separate from final held-out performance.

Small publication records are in
`records/2026-11-16-repeated120-n1020000-b1/`; large arrays and checkpoints
remain under ignored results with their hashes. The raw run is
`results/2026-11-16-repeated-ieee8500-f120-n1020000-gpu0-b1-committed-370/`.
This is a single-GPU, B=1 result, not a measurement of eight-GPU/B=96 capacity.

The paper shows two CS4 figures in its main text. Its appendix is reserved for
complete power-flow comparisons; learning, tuning and per-step tables remain
in the benchmark records rather than the manuscript.

## Current correction: single IEEE8500 first

The active experiment uses `single_device_run.py`: 8,500 agents, each with
exactly one controllable battery, heat pump or generator, on one IEEE8500.
Passive demand and solar are meter profiles, not extra physical devices.
The archived 100k-agent reference has capacity scale0.012 on one feeder.
To preserve nominal aggregate device rating with8,500agents, the new scale is
`0.012 * 100000 / 8500 = 0.1411764705882353`. Historical RandomState42 load-
conductor placements and the deliberate0.05pu voltage observation scale are
retained. Physical voltage limits remain0.9--1.1pu, with background load0.2.

The verified package is `data/cs4_ieee8500_single_device_20261116`. Its source
CSV bytes and365-day training-only source normalization are unchanged; the
public provider refits per-agent observation statistics for the new scale
on training membership. `prepare_single_device_data.py` records public
initialization, verification and an explicit compact-signal cache transfer.
Only source signals are reused, not old per-agent normalization statistics.

Seven predeclared chronological training days provide a seasonal stress
check before200fresh GradMAP updates with80proximal steps andB=5. Final
weights are evaluated once over the31held-out days. Cost difference is
`GradMAP - naive`, GBP/day, lower is better. Raw physical violations remain
visible; voltage constraints are never tightened merely to create events.

The repeated experiment uses the verified8,500-agent fleet on120feeders
(1,020,000agents). Exact repeated household assignments require the explicit
repeated-profile provider; bare global replacement draws are only samples
from the same distribution. Environment replicas stay whole, with no agent
execution chunks. The complete96-step physical comparison must pass before
learning. At B=1,37dual cycles give370fresh updates with80proximal steps each,
so every one of the365training days is visited before final testing. This
budget was declared before the replicated run; the single-feeder200/B5check
has a different sample budget and is not a matched scaling comparison.

`repeated_device_run.py` explicitly places the initialized learner state on
its selected GPU before the discarded warmup. In the tested single-GPU cuDSS
configuration, leaving it uncommitted creates a second JIT specialization
after the first update returns committed arrays. Small GPU comparisons show
matching initial values and metric vectors with explicit placement. The
ordinary public single-seed training entry also reproduced this extra
compilation while completing normally. A later public-runner fix now commits
fresh and restored state before warmup as well. The frozen experiment retains
its original explicit benchmark placement. Full-state comparisons and
same-source GPU repeats show small floating differences; bitwise equality of
complete training trajectories is not claimed.

## Historical execution evidence

The following records describe the previous lighter-load configuration.
They establish execution only and do not validate its network-control task.
The same per-agent0.012 scale spread across120feeders gave approximately
one twelfth of the reference controlled rating per feeder.


The cloud attempts completed no learner update. A separate local GPU1 GradMAP
experiment completed 200 fresh updates, 16,000 Adam steps, saved-policy reload
and all 31 test days. This establishes the local B=1 configuration below.
The user cancelled million-agent IPPO before any committed update; the fixed
control baseline subsequently completed all 31 test days in a separate process.
This is computational completion, rather than scientific validation against
the historical GradMAP implementation. The single-feeder consistency check
must finish before this experiment is presented as a validated reference match.
The target is1,000,000 independent learner policies on ieee8500_multi_120:
1,024,206 conductor nodes and584,882 buses. The120 feeders share the source
and high-voltage bus, with source impedance divided by120.

The user requests a final8H100 run with about100parallel environments. The
candidate global batch is96, or12environments per GPU. Capacity has not been
demonstrated. Processing environment microbatches must not be reported as96
simultaneous environments.

Formal data must use the four NPY inputs of the archived IEEE8500/100k GradMAP
case. Use all365original training days and the original31test days, with no
validation split or validation curves. The user explicitly chooses fitting
demand/solar normalization on365training days, which differs from the old
396day scaling. Test values must not be clipped. A ZIP under ignored artifacts/
contains the physical source arrays, prepared arrays, exact processing code,
calendar/split notes and per-file hashes. It is a data archive, not yet a
verified SAGEflex profile package. Its metadata documents original per-agent
solar noise and day-index pairing across different historical years.

`export_profiles.py` writes a separate profile package from those prepared
arrays. Supply the custom-source `data-plan.json` created by public init-data
for396daily episodes and the CS4 schema. The actual package must reside inside
repository data/, as required by the public data-path contract; a symlink to
another directory does not satisfy it. Verify the package with its CS4 config
before using it. The current local package is
data/cs4_ieee8500_100k_trainonly_20261115 and its component-schema verification
passes. Profile verification alone does not establish GPU capacity; the
separate measured localB1 result is described below.

Train-only normalized demand can exceed1 on held-out days. The profile adapter
stores z/K and declares a device power bound K*P, preserving physical z*P.
K32 for demand and Ks2 for solar follow from training maxima and the original
raw unit upper bound1; no test-fit scaler or clipping is used. A single compact
source clock reproduces the original fixedseed345 solar U[.7,1.3] stream in the
local environment's public build_state hook. Neural networks and environment
parallelism retain their current implementation; agent tiling is excluded.

`cache_bundle.py` exports or installs a prepared profile cache explicitly.
It checks both the portable dataset identity and the full source-request
fingerprint, including target ownership, scales, schemas and assignment seed.
The installer changes only the machine-local cache key; numerical arrays and
per-agent bounds retain their hashes. It never overwrites an existing cache.
Training normalization is still computed by the original public provider;
the bundle does not cache, replace or bypass that calculation. Production
cache loading is unchanged.

The formal GradMAP configuration is `gradmap_configuration.py`, executed by
`run.py` and `learning.py`. It inherits the designated100k case's200fresh gradients,
80proximal Adam steps per fresh gradient,20dual updates at intervals of10,
and all six dual learning rates150. Actor, optimizer, proximal adaptation and
entropy settings also follow that case. The formal fleet has contiguous
thirds of batteries, heat pumps and generators, with original RNG42 and
capacity scale0.012. Population, physical device count and independent policy
parameter-group count are reported separately. See `protocol.md` for the
exact settings and differences from the historical implementation.

The older `prototype.py`/`configuration.py` storage-only stress-ratio setup remains
an initialization/capacity prototype. It is not the formal learning protocol.
Its per-agent data bounds cannot be rekeyed for the final mixed fleet.
Historical100k/single-feeder results are not evidence for the new target.

`reference_runner.py` retains the common public train/run-bundle path as a
numerical reference. The study entry retains one public environment and
provider for training and final saved-policy evaluation, avoiding a second
large host construction. It uses the same explicit training batches,
discarded warm-up, restored data schedule and original public learner updates.
The complete state, data cursor and normalization are saved locally. This
benchmark checkpoint is not a common-runner RunBundle or a CLI resume claim.
The formal entry runs200updates and31test days; `--pilot` explicitly runs
3updates and1test day. The older reference entry's `--pilot` runs10updates.
The default method list is GradMAP, IPPO and fixed controls, evaluated in that
order with one retained physical environment. All configurations are fixed
before the first test is read; each learner trains only on the training split.
Use `--methods gradmap` for the declared dual-H100 feasibility pilot. IPPO
uses200PPO updates with10epochs/one minibatch, the same actor size, fleet,
dual schedule and data boundaries. Its additional critic is part of IPPO.
The naive baseline uses normalized actions0 for battery/heat-pump/generator;
these are declared controls rather than an optimized rule-based controller.
Outputs live in method subdirectories. The workflow root may already contain
setup logs; method directories are created exclusively and are never reused.

CPU N3/IEEE13/B2 complete200-update checks match the public GradMAP reference
state, schedule, saved policy and31day metrics exactly. The actual IPPO200
saved policy also matches public evaluation on all31days. These checks verify
the benchmark adapter and do not demonstrate million-agent GPU capacity.

Environment-axis multiGPU execution replicates the complete network, policies
and optimizer state on every GPU. Real same-model GPU/cuDSS concurrency and
complete-state equivalence require a hardware check. Total GPU memory is not
the memory available to one replica.

Capacity pilots will execute complete rollout, backward and optimizer updates,
with current-source compiler memory and sampled GPU allocation measurements.
They are feasibility evidence only. A formal result must finish the declared
training budget, save and reload a checkpoint, and evaluate held-out episodes.
Comparisons include IPPO and a configured fixed-action baseline. Dispatch and
animation outputs must come from saved trajectories.

The eight-H100 instance was deleted at the user's extended 11:20 UTC deadline
on 2026-11-16. The official ledger subsequently recorded USD 62.13 across that
instance and the earlier dual-H100 pilot, exceeding the original USD 47 credit
budget. No recharge or further cloud instance is authorized by this record.
The user separately authorized two general host initialization changes in
numeric_bounds.py and profile_source.py; all other production code remains
unchanged.

## Separate local single-environment experiment

The local experiment retains 1,000,000 agents, 120 feeders, 96 steps, 200 fresh
updates and 80 proximal steps, using one complete environment on physical GPU1
(RTX A6000, 48 GB). It does not split agents or microbatch environments. Its
19,200 committed environment transitions and 200 training episodes have a
different sample budget from the attempted global B=8 and B=96 cloud runs.
The provider uses the 365-day training pool and fits normalization on all
365 training days; 200 updates at B=1 do not visit every training day. Final
evaluation retains all 31 held-out days. The result directory is
`results/2026-11-16-local-gpu1-n1m-f120-b1`.

The archived experiment explicitly enabled `--use-zero-command-battery-limit`.
That historical flag and its private class are no longer part of maintained
code; the correction is now unconditional in the production battery. The
archived benchmark-local `ZeroCommandBattery`
subclass uses the public typed-device authoring interface. At exactly zero
efficiency and zero requested power, it defines the removable meter-power
quotient as zero instead of evaluating 0/0. It adds no efficiency floor and
preserves the production equation elsewhere. Two focused tests cover finite
eager/JIT/JVP/VJP execution at that endpoint and bitwise production outputs
and action Jacobians for 100 nonzero-efficiency samples. A 60-agent CPU
integration check completes a 96-step fixed-action episode. Branch derivatives at
physical clipping boundaries do not certify a unique derivative there.

The source archive, explicit benchmark overlays and their hashes are frozen
in the local experiment's `plan.json`. This variant is separate evidence from
the failed cloud runs, whose source and terminal records remain preserved.
The completed GradMAP directory remains unchanged after the IPPO cancellation.
The fixed baseline uses the same frozen source, data, seeds, hardware and
predeclared zero controls, with a new public environment construction under
`fixed-baseline/run/fixed`. Its construction time must not be counted as
GradMAP training time. IPPO cancellation is not a numerical or memory failure.

GradMAP completed the declared 200 updates with 1,000,000 independent parameter
groups and 162,000,000 trainable parameters. Its complete saved state is finite,
and its saved policy matches the checkpoint parameters. Median synchronized
update time is 23.6875 s. Chronological evaluation covers all 31 held-out days
and 2,976 environment steps, with no power-flow failure or voltage constraint
event. Mean daily configured economic cost is 45,825.33 and mean normalized
constraint violation is 0.228419. Device constraint events remain nonzero.
In particular,
the public SoC-step and generator-ramp constraints include requested-command
margins before safe clipping; their event frequencies are not measured applied
state-limit violation rates. These results do not establish overall constraint
feasibility or general benefits across training seeds.

The same 31 held-out days give the fixed controls a mean configured daily
cost of 49,180.12 and mean normalized constraint violation of 0.352516.
The mean cost difference, GradMAP minus naive, is -3,354.79 GBP/day, while
mean normalized violation falls by 0.124096.
Cost is lower on 31/31 days and normalized violation on 24/31 days. These
differences compare aggregate means. This is one training seed, 42;
individual constraint families can
be worse even when the aggregate improves.

Each `metrics.jsonl` seconds field measures one synchronized learner update.
Its cumulative sum is time in learner updates, excluding batch retrieval and
logging. The per-method workflow time also includes initialization, compile,
save and test; shared environment construction is recorded separately. GPU
resident-memory sampling starts at update 57 and is not a lifetime peak trace.

## Paired training baseline and physical dispatch

`train_naive.py` evaluates the predeclared zero normalized actions on exactly
the 200 source days used by the saved training trace. It replays GradMAP's
retained RNG, including each random physical reset and all 96 environment
step keys. These initial conditions differ from the nominal resets used for
the final held-out test. No learning or policy selection is performed.

For each training update, cost difference is `training_cost - naive_cost`, in
GBP/day. Lower is better: negative values mean lower GradMAP cost and positive
values mean higher GradMAP cost.
This is a signed currency difference, not its absolute value and not a
relative percentage. Negative naive net costs remain valid inputs; raw costs
are preserved without normalization, floors or clipping. The held-out test
mean is never used as a training reference.

`dispatch.py` replays the first chronological held-out day for the frozen final
policy and the naive policy, with the same nominal daily reset and evaluation
seed. It records actual import-positive net power divided by rated power for
all one million agents, plus fleet power, applied physical states, phase
voltage extrema, network violations and residuals. Zero normalized actions do
not mean zero physical power for every device type. Full raw power matrices
remain under ignored results; heatmap row averaging is only a display choice
and never partitions agent execution. Agent-attached device power excludes
independent feeder demand and network losses, so it is distinguished from
substation power. Battery mean SoC is total stored energy divided by total
capacity; other state means are explicitly identified in the plot records.

The extra telemetry replay retains the original final policy and evaluation
protocol; it does not replace the original 31-day test. On day365 its cost
differs from the original evaluation by less than0.001GBP per method, and
GradMAP's terminal SoC count is38,721 instead of38,720. The five other
constraint families have the same daily counts; the reason for the small
floating-point/event differences has not been independently established.

## Complete-batch training reference

`paired_training.py` extends the train-day reference to the complete saved
batch. For B=5 and 200 updates it writes 200 rows to `updates.jsonl` and
1,000 rows to `episodes.jsonl`. Every update preserves the exact ordered
`source_block_ids`, five reset keys and time-major `(96, 5)` step-key stream.
The discarded training warm-up does not advance the retained RNG. All five
environments execute together through `jit(vmap(...))`; agents and environments
are not divided into smaller execution batches.

The update reference is the float32 JAX mean of five float32 trajectory cost
sums, matching the GradMAP metric. `plots.py` reads that saved batch mean and
pairs it by update and the complete source-ID sequence. The two-row training
figure shows `GradMAP - naive` in GBP/day and actual constraint metrics against
committed environment steps. The older B=1 records remain readable.

After training and its final test finish, run with the same source, cache,
precision and compiler settings as that completed training job:

```bash
.venv/bin/python -m benchmarks.case_study_4.paired_training \
  --config benchmarks/case_study_4/results/2026-11-16-single-ieee8500-n8500-b5-v4/config.py \
  --training-directory benchmarks/case_study_4/results/2026-11-16-single-ieee8500-n8500-b5-v4/gradmap \
  --output benchmarks/case_study_4/results/2026-11-16-single-ieee8500-n8500-b5-v4/paired-naive
```

This reference measures fixed controls; it does not train or select a policy.
Its elapsed time is auxiliary and is not added to the original learner clock.
