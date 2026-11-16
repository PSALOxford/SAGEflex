# Active stress-matched correction

The current user request supersedes the earlier per-agent capacity rule below.
Validate one IEEE8500 with8,500agents and one physical controllable device per
agent first, then repeat the validated fleet and household mappings120times.
Scale is0.012*(100000/8500), preserving nominal reference aggregate rating.
Demand and solar remain passive meter inputs, not additional agent devices.
The deliberate archived voltage observation scale is0.05pu; physical limits
remain0.9--1.1pu. Current public device equations,96-step normalization and
365-day training-only preprocessing remain in force. Seven predeclared
training days are diagnostics, never held-out selection. Full budget is
200fresh/K80 withB=5 for the single-feeder validation, then31final test days.
Report `C_GradMAP - C_naive` inGBP/day; lower is better.

`single_device.py` and `single_device_run.py` implement this benchmark-local
case. Repeated-profile preparation must preserve the validated local source
assignment rather than silently resampling households on every feeder.

The repeated120-feeder run uses1,020,000agents and B=1. Its predeclared budget
is37dual cycles of10fresh updates, each with80proximal steps:370fresh updates
and29,600Adam steps. This visits all365training days before one chronological
31-day test of the final saved policy. The single-feeder200/B5validation uses
1,000training episodes and is not a sample-budget-matched scaling reference.
All agents execute together in each environment; no agent chunks or
environment microbatches are used. Before the discarded warmup, the repeated
benchmark explicitly commits its initialized learner state to the selected
GPU to avoid a second JIT specialization in the tested cuDSS configuration.
This changes placement only, not initialization values, equations or RNGs.

The declared corrected run is complete. Training and all auxiliary measurements
are retained in the 2026-11-16 repeated120/N1020000/B1 records. It covers all
370 fresh rollouts, 31 paired held-out days, 370 original-key naive replays and
both complete 96-step dispatch illustrations. The CPU host is an AMD EPYC 7453
28-Core Processor; the GPU is an NVIDIA RTX PRO 5000 Blackwell. No multi-GPU
capacity claim follows from this one-environment result.

Both controllers retain the explicit benchmark-local battery endpoint rule:
zero requested power at zero efficiency means unchanged energy and zero
meter power. Nonzero-efficiency paths retain the public operation order.
Voltage magnitude sums the worst lower- and upper-bound excesses at each
step, then sums the 96 steps and divides by `96 * 0.1 pu`. Voltage-event
frequencies instead count applicable global transitions with any constrained
node beyond a limit. The two metrics have different meanings.

## Earlier inheritance and lighter-load execution


This is an experiment definition, not a completed million-agent result.
The reference is the archived case
`ieee8500_n100000_gradmap_cap012_noshare_20261104`, source set949c85f59917.
Its spec SHA256 is
`3f64843bf919c59a9241427a024c8c2402bc206819a28f787f393067c172061b`;
the archived runner SHA256 is
`f66c5565bc6a99f8d072a3b85e01628d347551b436298650d69d447b46b7b8ce`.

| Learning choice | CS4 setting inherited from100k |
| --- | --- |
| Independent policies | One parameter set per agent; no sharing |
| Fresh training updates | 200, represented by20dual cycles ×10policy updates |
| Cached proximal updates | 80per fresh gradient,16,000Adam steps overall |
| Episode | 96steps,15minutes per step |
| Actor | One16-unit tanh hidden layer; orthogonal hidden scale√2/head0.01; zero biases |
| Gaussian exploration | Trainable log standard deviation initialized to−2; clipped actions in[−1,1] |
| Adam | Constant learning rate0.0005; global gradient-norm clip0.5; public Optax defaults |
| Entropy coefficient | 0.01 |
| Proximal coefficient | Initial/minimum50,maximum10,000; multiply/divide by1.1 above0.03/below0.015RMS distance |
| Dual multipliers | Initially zero; projected nonnegative ascent every10fresh updates |
| Dual learning rates | 150for voltage,soc_step,soc_end,temp_step,temp_end,gen_ramp |
| Training seed | 42for the reference scalability run |

Dual ascent uses only the most recent rollout's constraint statistics at each
boundary. It does not average the preceding ten fresh batches. Complete
environment-step recomputation is enabled through the existing public option;
this changes memory/compute use, not the rollout length or cached surrogate.
Full optimizer state, multipliers, proximal coefficient and RNG state belong
to the saved checkpoint.

The fleet expands the old contiguous thirds to333334batteries,333333heat pumps
and333333generators. Rating RNG42 and independent battery-curve RNG42 retain
the original draw order. Batteries use10×U(0.7,1.3)kWh before scaling, power
and terminal target half that capacity. Heat pumps use5.6×U(0.7,1.3)kW,
Cref2kWh/°C,Rref5°C/kW,COP2.25 and reference power5.6kW. Generators use
5×U(0.7,1.3)kW maximum,minimum20% of maximum and ramp fractions0.5/h.
The common capacity scale remains0.012. Demand ratings follow each device's
scaled power; solar ratings additionally alternate0.5/1.5within each type.
Engineering source encodings K32/Ks2 cancel in the declared passive ratings.

The network grows from oneIEEE8500 feeder to the connected120-copy network,
1,024,206conductor nodes and584,882buses. Native background remains0.2 and
voltage limits0.9–1.1pu. Keeping the same per-agent scale while expanding
agents10× and feeders120× reduces average controlled power per feeder to
about1/12of the reference. This is not a matched per-feeder stress experiment.
The target batch96 differs from the original5:200updates process19,200rather
than1,000training episodes. Batch96 is an unverified capacity target, not an
already measured result. No agent partition, policy chunk, environment
microbatch or temporal truncation may substitute for actual parallelism.

## Data and current public semantics

Use the four archived source arrays, their original first396day-indexed
records and endpoint interpolation to96steps. All365training days remain
available; the final31days are held out; no validation subset or curve is used.
The final saved policy is selected directly. Demand/solar source maxima fit
only the365training days, as requested, instead of the historical396days.
Held-out extremes remain intact. The delivered ZIP is immutable and includes
source/calendars/converter/hashes. Different source years are paired by day
index; no same-calendar alignment is claimed.

The current public implementation remains authoritative for physical
equations and data boundaries. Following old learning hyperparameters does
not assert bitwise reproduction of the old solver, policies or trajectories.
The following differences must accompany any comparison:

- Current step constraints normalize by the actual96-step horizon. The old
  array adapter accidentally retained static48-step device/network fields.
  The same dual rate150 therefore acts in different normalized step units.
- Current heat-pump safe clipping respects heating-only power limits; the old
  comfort-band clamp could imply cooling or excess power. Current battery
  efficiency equations also differ from the old0.01efficiency floor. Keep the
  current equations; do not restore those historical behaviors.
- Current voltage observations use their public limit-derived scale; the old
  reference explicitly used0.05pu. Initialization and execution-group RNGs
  follow current public code, so matching seed42 does not imply identical
  initial policy parameters.
- Household assignment uses the current public group-seeded sampler with
  assignment_seed42. It uses the same2116-household source bank, but not the
  old NumPy RandomState42 per-agent mapping. Training permutes complete days
  with separate order seed4242 and repeats that order; it does not draw days
  independently with replacement as the old adapter did.
- Solar noise retains the source-day/step key fold_in(PRNGKey345,global_step)
  and full-agent float64 uniform multipliers in[0.7,1.3], matching the archived
  power-flow process's enabled x64 mode. The product is cast back to float32
  profile state, matching the existing observation/device consumption casts.
  Public normalization fits
  training profile statistics before this build_state transformation, unlike
  the old conservative analytical net-demand observation bounds.
- Final evaluation visits all31test days chronologically, using deterministic
  policy means and a nominal physical reset each day with evaluation seed12387.
  The old test carried state across days. Current independent daily source
  segments remain reset boundaries; no cross-day state carry is asserted.

The formal entry point always declares200fresh updates. Smaller populations
or networks used for protocol checks remain explicitly smaller experiments;
they do not establish million-agent or8H100 capacity. The current47USD cap
must be checked against measured complete-update, evaluation and export time.
An insufficient credit budget is reported rather than silently shortening
the declared learning schedule.

The study retains one public environment/provider across training and final
evaluation. Training still uses only the train split, explicit global B,
order seed4242, complete-day shuffling and repeat. The discarded warm-up
restores the original data schedule. Test episodes each reset to nominal
physical state; retaining the environment object does not carry physical state
between days. Complete learner-state and policy artifacts are saved and read
from disk. The benchmark checkpoint format is distinct from the common CLI's
RunBundle format, and no resume support is claimed here.
