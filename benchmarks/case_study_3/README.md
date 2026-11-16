# CS3: trajectory derivatives and differentiable learning

The learning campaign is complete: 24 validation-tuning trials and 36 formal
runs. Saved-policy testing uses all 31 held-out days. `records/` contains the
audited measurements and source provenance; `plots.py` reads these records
without running training. Trajectory and cached-surrogate derivative checks
remain separate from these learning results.

The derivative experiment covers HEMS, DistNetEnv and TransDistNetEnv.
It saves raw AD and central differences over declared step sizes, including
signed, absolute and relative differences. Early-action to terminal-state
sensitivities and fixed-cache GradMAP surrogate derivatives are distinct checks.
Profiles, initial states and random streams remain fixed within each comparison.

Learning compares fixed-penalty continuous IPPO, GradMA and GradMAP with
K=1 and K>1, with matched policies, physical equations, chronological data splits
and environment-transition budgets. Hyperparameter selection uses validation
data only. Training, data order and evaluation seed roles remain distinct.
The exact fleet, penalties, batch, tuning and formal budgets will be recorded
before formal seeds start. A pilot does not count as a learning result.

The declared local matrix uses96agents, four parallel environments and96steps.
Validation tuning has two learning rates,1e-4 and5e-4,100updates and seed7
for each environment/method pair (24trials). Formal training has300updates
and seeds42/43/44 (36runs). Methods are IPPO, GradMA, GradMAP-K1 and
GradMAP-K80. All use the same fixed penalties and actor dimensions.
`campaign.py --phase tune` passes `--training-only`: no tuning trial accesses
the test split. The public provider supplies303train/31validation/31test days;
validation seed101 selects the penalized return, with earlier checkpoints
retained on ties. A learning-rate tie selects1e-4. Assignment, training-order
and final-evaluation seeds are31415,4242 and12345 respectively.
The formal phase requires the complete tuning selection and identical training
source hashes; derivative audits have separate source provenance.

`trajectory.py` saves raw AD/FD and every step size rather than reporting only
a best error. It carries the complete state and uses the public array step,
then replays nominal actions with public solver telemetry. The3agent audit
fleet has one control each for a battery, heat pump and generator; it differs
from the192-control learning fleet. T96 terminal-battery checks establish a
local temporal path and do not certify network sensitivities. Margin and
requested-power signs are diagnostics, not a proof that every clipping,
tariff or voltage-extremum branch stays fixed. Network-output and cached
surrogate checks remain distinct required evidence.

Runs use the public training, checkpoint and evaluation interfaces. All nine
IPPO runs select their initial policy; gradient methods select update 300.
GradMAP-K80 reduces test cost by approximately 31% against that selected IPPO
policy, with greater normalized constraint violations than GradMA and K1.
The coupled environment still has transmission-voltage violations on roughly
93.3% of active test transitions. These outcomes do not establish feasible
control or a converged IPPO baseline.

The saved runtime diagnostics report no invalid/rejected environment gradients
or test solver failures. They do not certify derivative accuracy. The separate
`surrogate.py` CPU audit is complete for all three three-agent, 96-step fixtures:
three parameter directions and nine step sizes each (81 comparisons). It holds
the trajectory and raw physical-gradient cache fixed. At step size 0.01, the
largest absolute and relative differences are 7.471e-6 and 1.982e-4. All step
sizes, raw signed differences and frozen arrays are in `records/surrogate/`;
this certifies the measured fixed-cache parameter derivatives only. Physical
trajectory sensitivities still require their separate finite differences.
Learning plots show economic cost, normalized violation sums, recorded work
time and complete subprocess time. See `records/curves_schema.json` for the
distinct timing windows and `records/review.json` for the independent audit.

Local compute is preferred. The completed frozen CS2 campaign is independent.
Production code remains read-only.
