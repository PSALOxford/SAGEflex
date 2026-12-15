# Algorithms

Choose the learner by the actions it accepts and the information it uses
during training. IPPO trains local critics. MAPPO gives the critic joint
observations or the environment’s global observation, alongside local
observations. QMIX combines discrete action values. GradMA and
GradMAP use derivatives of the environment with respect to device actions.

All use the same [training entry point](train.rst) and [evaluation
protocol](../evaluation.md). The configuration classes and algorithm
implementations are provisional.

## Select an algorithm

Import the algorithm object directly. It is an `AlgorithmDefinition` instance,
not a learner class; do not call it.

```python
from sageflex.algorithms.ippo import IPPO

config = dict(algorithm=IPPO)
```

This fragment selects the algorithm; use a maintained `conf/` file for a
complete experiment configuration.

| Module | Fixed penalties | Primal-dual |
| --- | --- | --- |
| `sageflex.algorithms.ippo` | `IPPO` | `PRDL_IPPO` |
| `sageflex.algorithms.mappo` | `MAPPO` | `PRDL_MAPPO` |
| `sageflex.algorithms.qmix` | `QMIX` | `PRDL_QMIX` |
| `sageflex.algorithms.gradma` | `GRADMA` | `PRDL_GRADMA` |
| `sageflex.algorithms.gradmap` | `GRADMAP` | `PRDL_GRADMAP` |

Project-local algorithms follow the same convention, for example
`from maddpg import MADDPG`. The object type and extension contract remain
`AlgorithmDefinition`; see {doc}`../custom-algorithm`.

| Name | Actions | Learning signal | Constraint method |
| --- | --- | --- | --- |
| `ippo` | continuous or discrete | clipped policy gradient, local critic | fixed penalties |
| `mappo` | continuous or discrete | clipped policy gradient, centralized critic | fixed penalties |
| `qmix` | discrete | replayed TD error and monotonic mixer | fixed penalties |
| `prdl-ippo`, `prdl-mappo`, `prdl-qmix` | as base method | as base method | projected dual ascent |
| `gradma` | continuous | fresh differentiable-environment action gradient | fixed penalties |
| `gradmap` | continuous | cached action gradient with proximal policy updates | fixed penalties |
| `prdl-gradma`, `prdl-gradmap` | continuous | as base method | projected dual ascent |

No algorithm is a formal safety mechanism. A learned multiplier or a low
sample violation rate is empirical evidence under the recorded test protocol,
not a hard guarantee.

## Neural-network layers

Every built-in algorithm requires `hidden_dims`, a tuple of hidden-layer widths:

```python
hidden_dims=(128, 64, 32),  # three hidden layers, in input-to-output order
```

IPPO, MAPPO, and the downloadable MADDPG example accept separate overrides:

```python
hidden_dims=(128, 64, 32),
actor_hidden_dims=(64, 32),
critic_hidden_dims=(256, 128, 64),
```

An override set to `None` uses `hidden_dims`. An empty tuple `()` omits hidden
layers. Output dimensions still come from the action space or value function;
do not include the output layer in these tuples.

GradMA and GradMAP have only an actor: `hidden_dims` sets its layers, with an
optional `actor_hidden_dims` override. QMIX uses `hidden_dims` for each agent's
Q-network; its mixer dimensions remain separate. Primal-dual variants use the
same architecture settings as their fixed-penalty counterparts.

These are build-time choices shared across execution groups, not per-agent
architectures or parameter-sharing labels. Saved policies record the widths
needed for inference; resume reconstructs the learner from its saved config.
The old scalar `hidden_dim` option is removed, with no compatibility fallback.

## Heterogeneous agents and parameter sharing

IPPO, MAPPO, and QMIX accept `agent_parameter_groups: dict[str, str]`, default
`{}`. Omitted agents retain independent parameters. Agents with the same
explicit label share a parameter set within a compatible execution group.
This field is static and belongs in the Python experiment config.

Execution groups retain exact observation/action shapes, dtypes, and action
cardinalities. They do not depend on device type and do not pad all agents to
one size. Each learner uses its configured actor/critic or Q-network
architecture across groups; this is not arbitrary per-agent architecture
selection. Compatible execution does not imply scientifically appropriate
parameter sharing: feature positions and action meanings also matter.

In IPPO, a label shares the full actor-critic parameter set. GradMA and GradMAP
currently use independent parameters only. Profile assignment such as
`profile_assignments` with `shared` data is separate from neural parameter
sharing. See [the MAPPO example](../tutorials/2_09_training_distnet_mappo_heterogeneous.ipynb)
to compare independent and shared parameters on the same feeder.

## Short rollouts

IPPO, MAPPO, QMIX, and their primal-dual variants can update before an episode
ends. Set `steps_per_environment_per_update` to the maximum rollout length.
For example, a 96-step episode with 32-step rollouts takes three learner updates.
Each update uses the current policy and continues from the stored physical
state, observation, profile time, and collection RNG. `sageflex.train` retains
the same profile batch until the episode ends, then reads the next batch and
resets the environments. Checkpoints retain this position within the episode.

The final rollout can be shorter when the lengths do not divide evenly.
Fixed-shape tail entries are masked out of the losses and excluded from
`sample_count`. Environments that terminate early remain inactive until the
batch reaches its episode boundary; their scheduled positions still count
toward `sample_count`. A collection boundary retains bootstrap. Environment
termination or truncation removes it. Short rollouts report
`rollout_return_mean`; full-episode rollouts report `episode_return_mean`.
These metrics and `cost` describe the collected segment, not a running sum
over all segments of the episode.

When calling `learner.update(state, profiles)` directly, pass the same complete
profile batch for `ceil(episode_length / steps_per_environment_per_update)`
updates. Then supply the next batch. This preserves chronological data within
each episode; it does not carry physical state between different episodes.

## IPPO and MAPPO

The independent-agent formulation follows
[Schroeder de Witt et al. (2020)](#ippo-paper);
the centralized-critic formulation follows [Yu et al. (2022)](#mappo-paper).
Both methods collect a fresh rollout and optimize the clipped objective from
[Schulman et al. (2017)](#ppo-paper).
For agent $i$, let $\rho_{i,t}$ be the new-to-rollout action probability ratio
and $\widehat A_{i,t}$ the standardized advantage. The actor loss is

$$
L_i^{actor}=-\mathrm{E}_t\left[
\min\left(\rho_{i,t}\widehat A_{i,t},
\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\widehat A_{i,t}\right)
\right].
$$

Each update adds the clipped squared value loss weighted by
`value_loss_coefficient` and subtracts policy entropy weighted by
`entropy_coefficient`. `clip_epsilon` controls both probability-ratio and
value-prediction clipping. Invalid post-termination rollout rows do not
contribute to losses or advantage standardization.

Generalized advantage estimation ([Schulman et al., 2015](#gae-paper)) uses the
environment discount $d_t$:

$$
\delta_t=r_t+\gamma d_t V_{t+1}-V_t,\qquad
A_t=\delta_t+\gamma\lambda_{GAE}d_t A_{t+1}.
$$

Here $r_t$ includes the algorithm's constraint penalties, `gamma` is $\gamma$,
and `gae_lambda` is $\lambda_{GAE}$. Before computing the actor loss, PPO
standardizes $A_t$ over valid samples in each agent's minibatch to obtain
$\widehat A_t$. Termination and fixed-horizon truncation both set $d_t=0$.
IPPO's critic reads local observations. MAPPO uses the
centralized input below; both actors remain decentralized.

### MAPPO critic inputs

`critic_input_mode="joint_obs_plus_local"` uses
`concat(o_1, ..., o_A, o_i)`; `"global_state_plus_local"` uses
`concat(global_observation, o_i)`. Built-in grid environments currently define
`global_observation` as the concatenated local observations, so these two modes
provide the **same central information**. Selecting the second mode alone does
not add privileged physical state. A custom environment may expose a different
central observation by overriding `get_global_state(state, observations)`.
Its fixed float32 vector width is independent of the sum of local widths;
MAPPO uses that declared width when building the centralized critic.

## QMIX replay targets

QMIX follows [Rashid et al. (2018)](#qmix-paper). SAGEflex uses feed-forward
agent networks; the paper's StarCraft experiments use recurrent agent networks.
Each agent learns a local discrete action-value function. A state-conditioned
mixer combines chosen local values with non-negative weights:

$$
Q_{tot}=w_2(s)^\top\operatorname{ELU}
\left(W_1(s)^\top\mathbf Q+b_1(s)\right)+b_2(s),
\qquad W_1(s),w_2(s)\ge0.
$$

The implementation takes absolute values of hypernetwork outputs to construct
these weights and applies `tanh` to global-observation features. Monotonicity
allows decentralized greedy action selection. Training samples replay and
updates the target networks according to `target_update_interval` and
`target_tau`.

`n_step` is the maximum number of transitions in a Bellman target. With a
short rollout, its tail uses the remaining
transitions and bootstraps from the last available next observation. For
{math}`m` available transitions, the target is
{math}`\sum_{k=0}^{m-1}\gamma^k r_{t+k}+\gamma^m Q_{\mathrm{target}}(s_{t+m})`.
Environment termination or truncation stops this sum and removes the bootstrap;
the end of collection alone does not. Constraint penalty features follow the
same discounted sum, so primal-dual replay can apply the current multipliers.

Replay can contain masked positions after episode termination or in a short
final segment. `replay_size` counts occupied slots, not valid transitions.

## GradMA

GradMA is described in Section III of [Zhou et al. (2026)](#gradmap-paper).
It uses independent, exact-shape Gaussian policies. For agent {math}`i`,

```{math}
a_i = \operatorname{clip}(\mu_i(o_i) + \sigma_i\epsilon_i, -1, 1),
\qquad \epsilon_i \sim \mathrm{N}(0,I).
```

Every learner update resets a batch of complete episodes, differentiates the
constrained environment objective with respect to the sampled action sequence,
and makes one policy update. If {math}`g_a=\partial L/\partial a`, reparameterisation
gives {math}`g_\mu=g_a` and {math}`g_\sigma=g_a\epsilon`. There is no padded
learner state and no parameter sharing: agents with compatible tensor
signatures execute together, but retain independent parameter rows.

`GridEnv` presents each agent's normalized operating cost in reward units as
`-cost / 1000`. GradMA and GradMAP reverse that presentation scale before
forming their physical objective, so their operating-cost gradient,
constraint gradient, and entropy coefficient retain the intended relative
magnitudes. This does not change the environment's public reward.

The constraint penalty matches the summed independent-agent PPO objective.
Agent-specific violations are summed over applicable agents; a global network
violation is broadcast to all agents. `gradma` and `gradmap` use fixed
`constraint_penalties`; `prdl-gradma` and `prdl-gradmap` use the current dual
multipliers. Dual ascent uses the mean violation for each agent constraint and
one copy of each global violation.

## GradMAP

GradMAP is described in Section IV of [Zhou et al. (2026)](#gradmap-paper).
It differentiates a rollout as GradMA does, then reuses the resulting
output-space gradients for `proximal_updates` policy steps. For
new and rollout policy outputs, its local surrogate is

```{math}
\widehat L =
g_\mu^\top(\mu-\mu_0)
+g_\sigma^\top(\sigma-\sigma_0)
+\frac{\beta}{2}
\left(\lVert\mu-\mu_0\rVert^2+
\lVert\sigma-\sigma_0\rVert^2\right)
-\alpha_H\,H(\pi).
```

The reported `trust_region_rms` is derived from the mean output displacement
across the cached-gradient update sequence. The proximal coefficient increases
when this exceeds `trust_region_radius`, decreases below half the radius, and
stays within its configured bounds. The cached derivative is an explicit
approximation; a new environment gradient is computed on the next learner
update.

The paper uses primal-dual learning. SAGEflex also exposes fixed-penalty
`gradma` and `gradmap` variants. The maintained IEEE-13 configs adapt the paper's
experimental structure to the current SAGEflex data, artifact, and evaluation
contracts. They do not by themselves reproduce the paper's dataset or
published numbers.

For the original implementation's continuous Gaussian/action-noise mode with
quadratic output proximity, the GradMAP learning core is equivalent: one
action-gradient evaluation, cached mean/noise gradients, repeated proximal
updates and adaptive proximity weight. Subtracting the cached outputs in the
surrogate changes its value by a constant, not its parameter gradient.
Use `PRDL_GRADMAP` for the original primal-dual formulation; plain `GRADMAP`
uses fixed penalties. Data, PRNG ordering, invalid-gradient filtering and loss
logging differ. Optional branches in the original scripts are not all exposed
here, and default configs are not an exact paper reproduction.

### Episode batches and gradient accumulation

GradMA and GradMAP accept `episode_batch_size` independently of
`num_parallel_envs`. For example:

```python
num_parallel_envs=5,
episode_batch_size=10,
```

This update uses ten complete episodes in two parallel groups of five.
`episode_batch_size=None` uses `num_parallel_envs` and keeps the single-group
path. Specify a positive integer multiple of `num_parallel_envs`; episodes are
not padded or discarded.

The policy stays fixed while the groups produce their environment gradients.
GradMA sums policy gradients over all groups, divides by the total valid
agent-steps, then clips and applies Adam once. GradMAP caches the group
trajectories and action gradients. Each proximal step accumulates a gradient
over that entire cache before clipping and applying Adam. It does not update
the policy separately on each group.

Dual ascent uses the mean violations across the complete episode batch. The
dual schedule and GradMAP's proximal-coefficient adjustment advance once per
learner update. Episode order, reset keys and action noise do not depend on
how the batch is partitioned. Floating-point reduction order can still cause
small numerical differences.

Smaller parallel groups reduce the physical replay's working memory but require
more sequential work. GradMAP still stores policy trajectories and action
gradients for the full episode batch. This setting does not change evaluation
batching or the number of agents.

### Optional gradient checkpointing

GradMA and GradMAP accept `checkpoint_environment_step=False`, also in their
primal-dual variants. Set it to `True` to recompute physical-step intermediates
during reverse mode instead of retaining them for the full episode. This can
reduce gradient memory at the cost of extra work, including power-flow solves.
It does not change the objective, random keys, or parameter-sharing rules.

The policy rollout and action-gradient caches remain allocated. GradMAP still
reuses one action gradient for its `proximal_updates`; it does not replay physics
for each proximal update. Measure both memory and time on your workload before
enabling this option. It is unrelated to checkpoints saved to disk.

## Primal-dual variants

The `prdl-*` algorithms replace fixed constraint-penalty coefficients with
non-negative multipliers. At each configured dual boundary,

$$
\lambda_k\leftarrow\max(0,\lambda_k+\eta_k\overline c_k).
$$

`dual_learning_rates` sets $\eta_k$ for each named constraint.
`policy_updates_per_dual_update` sets the number of learner updates between
dual updates; `dual_updates` sets the number of dual cycles. Here
$\overline c_k$ is the normalized episode violation, not a signed margin.
The projection keeps multipliers non-negative; it does not project actions
or guarantee feasible dispatch.

The `prdl-*` names identify SAGEflex combinations of the base algorithms above
with this multiplier update, not separate algorithms introduced by the PPO,
IPPO, MAPPO, or QMIX papers.

## Differentiability boundary

GradMA and GradMAP differentiate from decoded requested physical power through
the ordinary environment transition. This coordinate does not depend on
whether another policy exposes continuous or discrete action IDs;
GradMA/GradMAP themselves currently require continuous policy actions. The
learner differentiates the complete
`Gaussian sample -> [-1, 1] clip -> action decode -> requested kW -> environment`
composition. The learner accepts an environment row only when every active
forward network solve reported by
`step_arrays()` converged and every implicit
action gradient is finite. Constraint names do not encode solver status.
It reports rejected rows through `rejected_environment_gradient_fraction` and
does not treat a failed forward solve as a usable physics gradient.

`invalid_environment_gradient_fraction` separately counts rollouts with any
raw NaN/Inf network-adjoint component before clearing. Those components become
zero; other finite components remain available for learning. This metric is
not the fraction of rejected rollouts. Its warning reports component clearing
and possible gradient inaccuracy, even when every rollout was affected.
Earlier versions used this same metric name for rejected rollouts. For those
saved results, compare it with the current `rejected_environment_gradient_fraction`,
not with the new pre-clearing anomaly rate.

Fixed-shape rollouts include the terminal transition, then freeze the physical
state and mask later contributions to the objective and metrics. Vectorized
stepping still evaluates candidate transitions for ended rows. Custom model
equations and their derivatives must remain finite on these masked inputs;
masking does not repair undefined arithmetic. Non-finite action gradients are
handled by the same row-rejection diagnostic above.

`policy_std_mean` and `entropy` describe the policy on **all active rollout
observations**, including rows whose environment gradient was rejected. The
entropy term in the optimization objective still excludes rejected rows.
`environment_gradient_norm` describes the **accepted, filtered** gradient:
zero with a rejection fraction of one means no usable gradient was available,
not that the physical objective was flat or the policy had zero variance.

The numerical evidence pages compare the implicit VJP with finite differences,
readable unrolled equations, and independent forward equations at representative
operating points. They validate implementations but are not runtime topology
allowlists or formal guarantees over every operating point. See
{doc}`../architecture/certifications/distnet-implicit-action-v1`.

Configuration defaults and field documentation are generated in
{doc}`configuration`. The maintained comparison configs select the
primal-dual identities used by the reference implementation:

- `conf/distnet/prdl_gradmap_ieee13.py`;
- `conf/distnet/prdl_gradma_ieee13.py`;
- `conf/distnet/prdl_ippo_ieee13.py`.

## Run and extend

Use {doc}`configuration` for source-derived fields and defaults,
{doc}`../training` for update budgets and checkpoint selection, and
{doc}`../how-to/maddpg` to implement a project-local learner.
Numerical and policy results retain their full protocol in
{doc}`../reproducibility/index`.

## References

(ppo-paper)=
### PPO

Schulman, J., et al. (2017).
[Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
arXiv:1707.06347.

(gae-paper)=
### GAE

Schulman, J., et al. (2015).
[High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438).
arXiv:1506.02438.

(ippo-paper)=
### IPPO

Schroeder de Witt, C., et al. (2020).
[Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?](https://arxiv.org/abs/2011.09533).
arXiv:2011.09533.

(mappo-paper)=
### MAPPO

Yu, C., et al. (2022).
[The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://proceedings.neurips.cc/paper_files/paper/2022/hash/9c1535a02f0ce079433344e14d910597-Abstract-Datasets_and_Benchmarks.html).
NeurIPS 2022, Datasets and Benchmarks.

(qmix-paper)=
### QMIX

Rashid, T., et al. (2018).
[QMIX: Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning](https://proceedings.mlr.press/v80/rashid18a.html).
ICML 2018, PMLR 80, pp. 4295–4304.

(maddpg-paper)=
### MADDPG (tutorial)

Lowe, R., et al. (2017).
[Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://proceedings.neurips.cc/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html).
NeurIPS 2017. The project-local implementation and its adaptations are described
in {doc}`../how-to/maddpg`; MADDPG is not a built-in algorithm.

(gradmap-paper)=
### GradMA and GradMAP

Zhou, Y., Zeng, H., and Morstyn, T. (2026).
[GradMAP: Gradient-Based Multi-Agent Proximal Learning for Grid-Edge Flexibility](https://arxiv.org/abs/2604.24549v2).
arXiv:2604.24549v2. Section III defines GradMA; Section IV defines GradMAP.

```{toctree}
:maxdepth: 1
:hidden:

../custom-algorithm
../how-to/add-algorithm
../how-to/maddpg
```
