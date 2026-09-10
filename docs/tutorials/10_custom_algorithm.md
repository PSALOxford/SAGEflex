# Tutorial 10: Define and run a formal MADDPG experiment

This tutorial implements **multi-agent deep deterministic policy gradient
(MADDPG)** as a project-local algorithm and runs it through the standard
SAGEflex lifecycle.

The complete implementation is supplied as a download instead of being
printed as a very long page:

{download}`Download maddpg.py <examples/maddpg.py>`

The default experiment is a formal 500-update run, not a smoke test. It
matches the maintained HEMS IPPO experiment's fleet, physical horizon,
chronological split proportions, and validation protocol wherever the
algorithms permit.

MADDPG requires continuous actions, while `conf/hems/ippo.py` currently uses
five-bin discrete actions. Their scores are therefore **not** a controlled
algorithm comparison. The aligned physical protocol makes the resulting
dispatches interpretable; it does not make the action spaces or sample budgets
mathematically identical.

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
| {math}`D^{(n)}` | n-step bootstrap discount | {math}`(M,)` |

A rollout is collected as {math}`(T,B,\ldots)`, then flattened in
chronological step-major order to {math}`TB` replay entries. Physical
environment state remains exact-sized; replay batching adds no universal
padding.

## 3. Replay transition and n-step Bellman target

The environment first produces one-step rewards and continuation discounts.
For replay, the learner combines at most {math}`n` chronological transitions
without crossing the end of the collected episode. Let
{math}`h_t=\min(n,T-t)` for a full-length episode. It computes

```{math}
R^{(n)}_{i,t}
=
\sum_{k=0}^{h_t-1}
\gamma^k
\left(\prod_{j=0}^{k-1}d_{t+j}\right)
r_{i,t+k},
```

```{math}
D^{(n)}_t
=
\gamma^{h_t}
\prod_{j=0}^{h_t-1}d_{t+j}.
```

An environment discount of zero stops both later rewards and bootstrapping.
Near a truncation boundary, the return uses the available steps and the final
next observation; it never wraps into another episode. The ring buffer stores

```{math}
(\mathbf{o}_t,\mathbf{a}_t,\mathbf{R}^{(n)}_t,D^{(n)}_t,
 \mathbf{o}_{t+h_t},m_t),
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

The factor {math}`1/1000` and the ordered named-coefficient mechanism are the
same as in the built-in soft IPPO formulation. The formal MADDPG config uses
100 for the applicable coefficient values because its deterministic off-policy
critic needed a stronger cost/feasibility trade-off than the maintained IPPO
config's 50. Inapplicable constraints contribute zero. Omitting this equation
would train a different, cost-only control problem and produce misleading SOC
and comfort behavior.

The target actors and target critics then define

```{math}
\mathbf{a}'_{t+h_t}
=
\bigl(
\mu_{\bar{\theta}_1}(o_{1,t+h_t}),\ldots,
\mu_{\bar{\theta}_A}(o_{A,t+h_t})
\bigr),
```

```{math}
y_{i,t}
=
R^{(n)}_{i,t}
+D^{(n)}_t
Q_{\bar{\phi}_i}(\mathbf{o}_{t+h_t},\mathbf{a}'_{t+h_t}).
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

The formal config uses `n_step=8`. Setting `n_step=1` recovers the ordinary
one-step Bellman target exactly. The longer target makes two hours of HEMS
cost and constraint consequences directly visible to the critic while keeping
the target network bootstrap.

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

The first runner update ignores the untrained actors and fills replay with
independent uniform actions:

```{math}
a^{\mathrm{env}}_{i,t}\sim\mathcal{U}[-1,1].
```

Later updates add independent Gaussian exploration before clipping to the
physical action interval:

```{math}
a^{\mathrm{env}}_{i,t}
=
\operatorname{clip}
\left(
\mu_{\theta_i}(o_{i,t})+\sigma_u\epsilon_{i,t},
-1,1
\right),
\qquad
\epsilon_{i,t}\sim\mathcal{N}(0,I).
```

For runner update {math}`u`, after {math}`K` uniform warm-up updates, the
standard deviation follows the explicit linear schedule

```{math}
\sigma_u
=
\sigma_{\mathrm{initial}}
+
\min\!\left(\frac{\max(u-K,0)}{D},1\right)
\left(\sigma_{\mathrm{final}}-\sigma_{\mathrm{initial}}\right).
```

The formal config uses {math}`K=1`, {math}`D=200`,
{math}`\sigma_{\mathrm{initial}}=0.10`, and
{math}`\sigma_{\mathrm{final}}=0.02`. This gives the replay buffer broad action
coverage before the deterministic actors have learned anything, then reduces
exploration as the policy improves.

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

The downloaded experiment config sets

```{math}
B=64,\quad T=96,\quad U=500,\quad G=80,\quad M=4096.
```

Therefore the declared experiment performs:

- {math}`64\times96\times500=3{,}072{,}000` environment transitions;
- {math}`500\times80=40{,}000` replay optimizer steps;
- {math}`40{,}000\times4096=163{,}840{,}000` sampled replay rows, about
  {math}`53.3` samples per newly collected transition;
- full 24-hour rollouts at 15-minute resolution;
- validation checkpoint selection every five 10-update chunks (50 runner
  updates), matching `conf/hems/ippo.py`.

The replay capacity is {math}`262{,}144`, which safely exceeds one
{math}`64\times96=6{,}144`-transition collection. The collection batch is
deliberately smaller than IPPO's on-policy batch: MADDPG learns by repeatedly
sampling earlier transitions, so environment collection and optimization are
separate budgets rather than quantities that should be set equal.

## 7. Connect the algorithm to SAGEflex

The common runner needs one explicit module-level definition:

```python
MADDPG_DEFINITION = AlgorithmDefinition(
    name="tutorial_maddpg",
    config_class=TrainingConfig,
    build_learner=build_learner,
    load_policy=load_policy,
    decode_policy_config=decode_policy_config,
    constraint_mode="soft",
    metrics_to_track=METRICS_TO_TRACK,
)
```

This is not decorator registration. The experiment config imports this exact
object and assigns it directly to `config["algorithm"]`. Built-in and
project-local algorithms use the same path; there is no catalogue.

## 8. Download the algorithm module

Use the `maddpg.py` download at the top of this page and save it as
`projects/maddpg/maddpg.py`.

`projects/` is a Git-ignored local workspace. The tutorial files do not become
part of the SAGEflex source tree, but a training run still captures their exact
contents in its `local_source/` bundle.

Read that file in mathematical order:

1. `Actor` and `CentralCritic`;
2. `ReplayState`, `Transition`, and rollout collection;
3. `_critic_loss` and `_actor_loss`;
4. `_optimise_replay`, `_soft_update`, and `_update`;
5. policy export/loading and `MADDPG_DEFINITION`.

The actor, critic, replay ring, targets, losses, optimizers, and update order
remain together in this local file. SAGEflex supplies lifecycle contracts and
small tensor helpers, not a hidden MADDPG framework.

## 9. Create the formal experiment config

Download {download}`maddpg_experiment.py <examples/maddpg_experiment.py>` and
save it as `projects/maddpg/experiment.py`. The complete config is not printed
on this page.

The downloaded config imports `MADDPG_DEFINITION` and assigns it directly as
`algorithm`. Its stable artifact name is `tutorial_maddpg`. It also contains
the complete three-home fleet, data assignment, 500-update training protocol,
and validation settings described above.

Check both files before preparing data:

```bash
uv run python -c "from sageflex import load_config; c = load_config('projects/maddpg/experiment.py'); print(type(c).__name__, c.algorithm_name, c.episode_length, c.total_updates)"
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

Use `total_updates` to shorten the training run. Here `n_step` has the narrower
mathematical meaning defined above: it controls the Bellman return horizon,
not how many runner updates execute.

If you only want to check that your local implementation compiles and runs,
manually reduce these fields in `experiment.py`:

```python
total_updates=5,
num_parallel_envs=16,
gradient_steps_per_update=4,
replay_capacity=32_768,
replay_batch_size=256,
exploration_decay_updates=4,
```

Keep `hours=24`, `dt=0.25`, and `steps_per_environment_per_update=96` unchanged so
episode semantics remain valid, and keep `n_step=8` if you want the same
learning equation. This quick configuration is an integration check, not a
performance result.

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
- 500 runner updates;
- full 96-step collections;
- training/validation/test proportions;
- validation seeds and selection frequency;
- the same named soft-constraint equation.

They differ by design in action representation, policy/critic architecture,
on-policy versus replay optimization, exploration, environment sample budget,
and coefficient values (100 for MADDPG, 50 for maintained IPPO). A
publication-quality algorithm comparison must control these differences or
explicitly treat them as part of each method.
