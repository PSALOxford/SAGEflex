# Battery dispatch under network constraints

This small synthetic experiment illustrates how network constraints change
individual battery dispatch. It is not a test of weather or tariff
generalization. Earlier real-profile attempts remain in `records/frozen-v1`,
`frozen-v2` and `frozen-v3`; their scores are not comparable to this protocol.

## Common assets and data

Each of three commercial sites A, B and C has a 1,200 kWh / 300 kW battery,
a 160 kW demand scale and a 600 kW PV scale. Charge and discharge efficiencies
are 0.95. Nominal initial energy and the terminal minimum are 600 kWh.
Device clipping remains enabled; requested-action violations are still reported.

`prepare_data.py` creates twelve synthetic days with 24 hourly intervals.
All sites share one daily demand, solar and price template. Daily demand and
solar scales range from 0.96 to 1.00. Days 0 to 5 train, 6 to 8 validate,
and 9 to 11 are reserved for evaluation. Their inputs exactly repeat training
days 4, 3 and 2, respectively. This is a control illustration, not a test of
unseen profiles or twelve independent weather samples. Power is
in kW, energy in kWh, and `dt=1` hour enters both physics and cost.
Hourly power flow does not resolve peaks within each hour.

## Network settings

| Environment | Connections | Target constraint |
| --- | --- | --- |
| HEMS | Three sites behind one copper-plate PCC | 800 kW import / 600 kW export |
| DistNetEnv | IEEE13 phase A at buses 632/675/680: upstream, downstream and lateral | 0.95 to 1.05 pu voltage |
| TransDistNetEnv | One site in each of three IEEE13 feeders; Case30 buses 7/21/30 | Both-end branch current |

The coupled setting uses a 0.95 to 1.08 pu distribution voltage band and
0.94 to 1.06 pu transmission PQ-bus voltage band. Each feeder's active power
is multiplied by 50 before kW-to-MW conversion. This explicitly scaled
embedding lets three sites affect a transmission system; it does not add
physical batteries. The one-way coupling does not send transmission voltages
back to the feeders.

Case30 branch 21–22 has a synthetic 98 A rating at both ends; the other
branches use 500 A. These wider limits can still bind under extreme actions.
These are illustration settings, not equipment ratings
from the original case. Sites A/B/C remain at bus 675 phases A/B/C within
their separate feeders. `screen.py` tests all six training days with identical
initial states and paired 15 kW perturbations. At training-day hour 19, B
discharging 240 kW and C charging 240 kW reduce branch 21–22 current from
116.13 A to 83.21 A. The control changes no total battery power, but changes
where power enters the mesh. AC currents at both ends determine the result.

For distribution, the zero-command noon maximum reaches 1.098 pu. The
1.05 pu upper bound requires local charging to reduce overvoltage, with
stronger voltage sensitivity at downstream sites. All three sites
use phase A so that phase differences do not explain the spatial comparison.
No transmission voltage feeds back to a distribution feeder. The archived
`location-screen-v1/coupled/branches.npz` records the earlier screening ratings;
ratings do not enter the power-flow equations. The final 98/500 A ratings are
recorded by each training bundle and its replay's current-loading arrays.

## Paired training

For each topology, two fresh seed-42 GradMAP runs differ only in the target
grid penalty: enabled or zero. Physical limits, observations, data order,
initialization, other penalties and selection rules are unchanged. The
coupled control keeps both voltage penalties. The comparison within each
topology identifies the penalty response; comparisons across topologies
also include different network backgrounds and voltage observations.

Each run has 300 updates, 500 parallel episodes and an episode batch size of
500, 20 proximal updates, independent
`(32, 32)` tanh policies, learning rate 0.002, initial log standard deviation
-2 and entropy coefficient 0.001. The initial proximal coefficient is 1000;
this limits the first policy changes before its adaptive rule takes over.
A batch can repeat the six training days.
Device coefficients are 1000 and enabled grid coefficients are 5000,
except the transmission-current coefficient of 60000.
Native direct LU and implicit derivatives are used in both network layers.
Training metrics are saved at every update, without temporal averaging.
Plots use trailing five-update means for training and unsmoothed validation
points. The first training window ends at update 5.
All three validation days are evaluated every 50 updates with reset seed 101.
Validation return selects each policy; all runs complete the full 300 updates.
Final evaluation uses all three reserved days with
nominal resets and seed 1001; the displayed day is always the first one.

## Run and redraw

From the software root:

```bash
JAX_PLATFORMS=cpu .venv/bin/python -m benchmarks.environment_coupling.prepare_data
export CUDA_VISIBLE_DEVICES=0
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1
for environment in distribution coupled; do
  .venv/bin/python -m benchmarks.environment_coupling.screen "benchmarks/environment_coupling/${environment}_limited.py" --output "benchmarks/environment_coupling/records/location-screen-final/$environment"
done
for environment in hems distribution coupled; do
  for mode in limited ignored; do
    run="benchmarks/environment_coupling/records/location-b500-final/${environment}_${mode}"
    .venv/bin/python -m benchmarks.environment_coupling.run train "benchmarks/environment_coupling/${environment}_${mode}.py" --output "$run"
    .venv/bin/python -m benchmarks.environment_coupling.run evaluate "$run" --output "$run/traces"
  done
done
.venv/bin/python -m benchmarks.environment_coupling.plot --records benchmarks/environment_coupling/records/location-b500-final --output benchmarks/environment_coupling/records/location-b500-final/figures
```

Data preparation calls the native initializer and verifier. It requires a
new `data/coupling_illustration` directory. `scout` and `validate` modes save
training-only probes and selected-policy validation traces, respectively.
Generated records are ignored by Git. Saved plots can be redrawn without JAX
or a GPU. Positive battery power charges. The lower panels show PCC power,
phase voltage ranges and branch-current loading, with separate rows for the
two policies and the same axis limits. Shading spans monitored nodes or
branch ends, not uncertainty. Dashed horizontal lines mark physical limits.
Saved headroom summaries remain positive inside a bound, opposite to the
core signed constraint margin.

Network replay also removes each battery command in turn, retaining the
learned pre-action state and the other commands. `without_action_*` arrays
record the resulting currents, meter voltages and convergence. These are
one-hour physical interventions, not reoptimized daily policies.

The paper's latest runs use GPU0, an RTX PRO 5000 Blackwell. Their archives are
in `location-b500-raw-v105/` for HEMS and DistNetEnv, and
`location-b500-current60000-limit98/` for TransDistNetEnv.
The latter reuses the unchanged 98 A zero-penalty control through a local
symlink to `location-b500-current50000-limit98/coupled_ignored`.
The compact measurements record
the actual run paths, captured source and selected updates. No wall-clock
speed claim is made. Earlier bounds, penalty candidates and the all-at-675
experiment remain in their separate `records/` directories.

The distribution policy stays within 0.96488–1.04989 pu across all three
test days. Removing A, B or C's charging separately at noon on the first
day raises maximum voltage to 1.05743, 1.07028 or 1.06999 pu.

The 98 A transmission policy with penalty 60000 has branch 21–22 peaks of
97.97, 98.19 and 98.34 A across the three test days. Its mean daily normalized
current violation is 0.00008568 versus 0.06096 for the control. Mean terminal
energy deficit is 5.39 kWh
across three batteries with a total target of 1800 kWh; mean total site cost
rises from -233.26 to 363.63 GBP/day. These residuals and costs remain part
of the result. Current limits were not relaxed after training.
The 98 A candidate with penalty 50000 remains archived; it has mean current
violation 0.01883 and branch 21–22 peaks of 108.91, 109.28 and 109.47 A.
Penalty and rating revisions were made during development on recurring
templates; do not describe the reserved days as untouched confirmation data.
