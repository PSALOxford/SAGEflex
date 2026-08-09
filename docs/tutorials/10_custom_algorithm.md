# Tutorial 10: Define and run a formal MADDPG experiment

This tutorial implements **multi-agent deep deterministic policy gradient
(MADDPG)** as a project-local algorithm and runs it through the standard
SAGEflex lifecycle.

The complete implementation is supplied as a download instead of being
printed as a very long page:

{download}`Download maddpg.py <examples/maddpg.py>`

The default experiment is a formal 500-update run, not a smoke test. It
matches the maintained HEMS IPPO experiment's fleet, physical horizon,
environment batch, chronological split proportions, fixed constraint
coefficients, and validation protocol wherever the algorithms permit.

MADDPG requires continuous actions, while `conf/hems/ippo.py` currently uses
five-bin discrete actions. Their scores are therefore **not** a controlled
algorithm comparison. The aligned protocol gives MADDPG a comparable training
budget; it does not make the action spaces mathematically identical.

## 1. Problem and CTDE assumptions

Let there be {math}`A` agents. At time {math}`t`, agent {math}`i` observes
{math}`o_{i,t}\in\mathbb{R}^{O}` and emits a continuous action
{math}`a_{i,t}\in[-1,1]^D`.

MADDPG uses centralized training with decentralized execution (CTDE):

- actor {math}`\mu_{\theta_i}` receives only agent {math}`i`'s local
  observation;
- critic {math}`Q_{\phi_i}` receives every agent's observation and action;
- each actor and critic has its own parameters in this tutorial;
- the exported inference policy contains actors only.

```{math}
a_{i,t}=\mu_{\theta_i}(o_{i,t}),
\qquad
Q_{\phi_i}
=Q_{\phi_i}
(o_{1,t},\ldots,o_{A,t},a_{1,t},\ldots,a_{A,t}).
```

The tutorial implementation deliberately requires homogeneous observation and
action shapes. Parameter sharing is not assumed.

## 2. Tensor contract

The symbols below map directly to array axes in `maddpg.py`.

| Symbol | Meaning | Runtime shape |
| --- | --- | --- |
| {math}`B` | parallel training episodes | static scalar |
| {math}`T` | physical steps collected per runner update | static scalar |
| {math}`A` | agents | static scalar |
| {math}`O` | local observation dimension | static scalar |
| {math}`D` | local continuous action dimension | static scalar |
| {math}`M` | replay minibatch size | static scalar |
| {math}`R` | replay capacity | static scalar |
| {math}`\mathbf{o}` | joint observation | {math}`(M,A,O)` |
| {math}`\mathbf{a}` | joint action | {math}`(M,A,D)` |
| {math}`\mathbf{r}` | per-agent reward | {math}`(M,A)` |
| {math}`d` | environment continuation discount | {math}`(M,)` |

A rollout is collected as {math}`(T,B,\ldots)`, then flattened in
chronological step-major order to {math}`TB` replay entries. Physical
environment state remains exact-sized; replay batching adds no universal
padding.

## 3. Replay transition and one-step Bellman target

The ring buffer stores

```{math}
(\mathbf{o}_t,\mathbf{a}_t,\mathbf{r}_t,d_t,
 \mathbf{o}_{t+1},m_t),
```

where {math}`m_t` marks a real transition rather than fixed-shape filler after
early termination.

The environment supplies the cost-based reward
{math}`\widehat{r}_{i,t}`, while the soft algorithm applies the configured
constraint coefficients before storing replay. If
{math}`c^{\mathrm{agent}}_{i,k,t}` and
{math}`c^{\mathrm{global}}_{\ell,t}` are applicable normalized violations,
then

```{math}
r_{i,t}
=
\widehat{r}_{i,t}
-\frac{1}{1000}
\left(
\sum_k \lambda_k c^{\mathrm{agent}}_{i,k,t}
+
\sum_\ell \lambda_\ell c^{\mathrm{global}}_{\ell,t}
\right).
```

The factor {math}`1/1000` and the ordered named coefficients are identical
to the built-in soft IPPO formulation. Inapplicable constraints contribute
zero. Omitting this equation would train a different, cost-only control
problem and produce misleading SOC and comfort behavior.

The target actors and target critics then define

```{math}
\mathbf{a}'_t
=
\bigl(
\mu_{\bar{\theta}_1}(o'_{1,t}),\ldots,
\mu_{\bar{\theta}_A}(o'_{A,t})
\bigr),
```

```{math}
y_{i,t}
=
r_{i,t}
+\gamma d_t
Q_{\bar{\phi}_i}(\mathbf{o}_{t+1},\mathbf{a}'_t).
```

The target is stopped before differentiating. The masked critic objective is

```{math}
\mathcal{L}_Q(\phi_1,\ldots,\phi_A)
=
\frac{
\sum_{t,i}m_t
\left(Q_{\phi_i}(\mathbf{o}_t,\mathbf{a}_t)-y_{i,t}\right)^2
}{
\sum_{t,i}m_t
}.
```

This is a **one-step Bellman target**. The tutorial has no `n_step`
multi-step-return parameter.

## 4. Deterministic actor objective and gradient ownership

For actor {math}`i`, the critic sees current actions from every actor:

```{math}
\widetilde{\mathbf{a}}_i
=
\left(
\operatorname{sg}(\mu_{\theta_1}(o_1)),\ldots,
\mu_{\theta_i}(o_i),\ldots,
\operatorname{sg}(\mu_{\theta_A}(o_A))
\right),
```

where {math}`\operatorname{sg}` means stop-gradient. The objective is

```{math}
\mathcal{L}_{\mu_i}(\theta_i)
=
-\frac{
\sum_t m_t
Q_{\phi_i}(\mathbf{o}_t,\widetilde{\mathbf{a}}_{i,t})
}{
\sum_t m_t
},
\qquad
\mathcal{L}_{\mu}
=
\frac{1}{A}\sum_i\mathcal{L}_{\mu_i}.
```

This detail matters. Using replay actions for the other agents would define a
different surrogate; allowing gradients through every actor would mix
ownership between objectives. The implementation constructs every current
action, stops all of them, then replaces only agent {math}`i`'s slice with its
live differentiable action.

## 5. Exploration and target updates

Training adds independent Gaussian exploration before clipping to the physical
action interval:

```{math}
a^{\mathrm{env}}_{i,t}
=
\operatorname{clip}
\left(
\mu_{\theta_i}(o_{i,t})+\sigma\epsilon_{i,t},
-1,1
\right),
\qquad
\epsilon_{i,t}\sim\mathcal{N}(0,I).
```

Evaluation is deterministic unless `sageflex evaluate --stochastic` is
requested.

After every replay gradient step, target parameters receive a Polyak update:

```{math}
\bar{\theta}_i
\leftarrow
(1-\tau)\bar{\theta}_i+\tau\theta_i,
\qquad
\bar{\phi}_i
\leftarrow
(1-\tau)\bar{\phi}_i+\tau\phi_i.
```

Actor and critic gradients are clipped by global norm before their separate
Adam updates.

## 6. Environment samples and optimizer steps are different budgets

One formal runner update does two things:

1. collect {math}`B\times T` new environment transitions and insert them into
   the replay ring;
2. draw `gradient_steps_per_update` independent replay minibatches and apply
   one critic update, one actor update, and one target update for each.

The default values are

```{math}
B=500,\quad T=96,\quad U=500,\quad G=80,\quad M=1024.
```

Therefore the declared experiment performs:

- {math}`500\times96\times500=24{,}000{,}000` environment transitions;
- {math}`500\times80=40{,}000` replay optimizer steps;
- full 24-hour rollouts at 15-minute resolution;
- validation checkpoint selection every five 10-update chunks (50 runner
  updates), matching `conf/hems/ippo.py`.

The replay capacity is {math}`1{,}048{,}576`, which safely exceeds one
{math}`500\times96=48{,}000`-transition collection.

## 7. Connect the algorithm to SAGEflex

The common runner needs one explicit module-level entry:

```python
MADDPG_ENTRY = AlgorithmEntry(
    name="tutorial_maddpg",
    config_type=TrainingConfig,
    capabilities=CAPABILITIES,
    build=build_learner,
    load_policy=load_policy,
    decode_policy_config=decode_policy_config,
    tracking_metrics=TRACKING_METRICS,
)
```

This is not decorator registration. The experiment config imports this exact
object and exposes it as `algorithm_entry`. The built-in catalog remains
unchanged.

## 8. Download the algorithm module

Use the `maddpg.py` download at the top of this page and save it as
`projects/maddpg/maddpg.py`.

Read that file in mathematical order:

1. `Actor` and `CentralCritic`;
2. `ReplayState`, `Transition`, and rollout collection;
3. `_critic_loss` and `_actor_loss`;
4. `_optimise_replay`, `_soft_update`, and `_update`;
5. policy export/loading and `MADDPG_ENTRY`.

The actor, critic, replay ring, targets, losses, optimizers, and update order
remain together in this local file. SAGEflex supplies lifecycle contracts and
small tensor helpers, not a hidden MADDPG framework.

## 9. Create the formal experiment config

Open the config:

```bash
mkdir -p projects/maddpg
nano projects/maddpg/experiment.py
```

Copy the config below. It is also available as
{download}`maddpg_experiment.py <examples/maddpg_experiment.py>`.

```{literalinclude} examples/maddpg_experiment.py
:language: python
:linenos:
```

The important selection boundary is:

```python
from maddpg import MADDPG_ENTRY

algorithm_entry = MADDPG_ENTRY

config = dict(
    algorithm="tutorial_maddpg",
    # formal environment and optimisation protocol
)
```

Check both files before preparing data:

```bash
uv run python -c "from sageflex import load_config; c = load_config('projects/maddpg/experiment.py'); print(type(c).__name__, c.algorithm, c.episode_length, c.num_updates)"
```

Expected output ends with:

```text
TrainingConfig tutorial_maddpg 96 500
```

## 10. Initialize and verify data

Initialization is mandatory:

```bash
uv run sageflex init-data --config projects/maddpg/experiment.py
```

Use the formal physical timeline and the same eight chronological source
episodes as the maintained HEMS example:

```text
Episode duration in hours: 24
Time resolution in minutes: 15
Number of complete episode trajectories: 8
Do you want to provide any custom agent, device, or network data? no
```

The config uses `shared` assignment, so the same source trajectory may serve
all three homes while remaining fixed across episodes. Verify the resulting
package against the exact config:

```bash
uv run sageflex verify-data data/tutorial_maddpg_24h --config projects/maddpg/experiment.py
```

Training refuses an absent, stale, timestep-incompatible, or
capacity-incompatible certificate before JAX compilation.

## 11. Formal run and quick run

The default command launches the complete 500-update experiment:

```bash
uv run sageflex train projects/maddpg/experiment.py
```

In informal conversation, a training-step limit is sometimes called
`n_step`. In this config the exact runner field is `num_updates`. Do not
confuse it with the one-step Bellman target defined earlier.

If you only want to check that your local implementation compiles and runs,
manually reduce these fields in `experiment.py`:

```python
num_updates=5,
episodes_per_batch=16,
gradient_steps_per_update=4,
replay_capacity=32_768,
replay_batch_size=256,
```

Keep `hours=24`, `dt=0.25`, and `num_envstep_per_update=96` unchanged so
episode semantics remain valid. This quick configuration is an integration
check, not a performance result.

## 12. Evaluate the selected policy and inspect dispatch

The formal config selects checkpoints on chronological validation episodes.
Replace `<run>` with the directory printed by training:

```bash
uv run sageflex evaluate runs/<run> --seeds 1001 1002
uv run sageflex plot-dispatch runs/<run> --seed 1001 --episode 0
```

Interpret performance using validation/test episode return, economic cost, and
constraint violations together. Actor loss, critic loss, and Q magnitudes are
optimization diagnostics; they are not physical performance metrics.

The run bundle captures `maddpg.py` under `local_source/`. Resume and
evaluation therefore reconstruct the algorithm bytes that produced the
policy, not whichever copy remains in `projects/maddpg/` later.

## 13. What is and is not comparable to IPPO

The supplied MADDPG and `conf/hems/ippo.py` configs align:

- three-home device fleet and physical parameters;
- 24-hour episodes and 15-minute timestep;
- 500 parallel episodes and 500 runner updates;
- full 96-step collections;
- training/validation/test proportions;
- validation seeds and selection frequency;
- fixed soft-constraint coefficients.

They differ by design in action representation, policy/critic architecture,
on-policy versus replay optimization, and exploration. A publication-quality
algorithm comparison must either give both methods the same continuous action
space or explicitly treat action representation as part of the method.
