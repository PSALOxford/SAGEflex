# The coordination problem

At each step, agent $i$ uses its policy to select power commands for its
devices based on its observation. The power network couples the decisions
of agents at different locations. For example, charging several batteries
when electricity is cheap can exceed a shared import limit or cause a
voltage drop elsewhere in the network.

The agents cooperate to minimise their expected total cost over the
decision steps $\mathcal T$.

$$
\min_\pi\ \mathbb E_\pi\!\left[
  \sum_{t\in\mathcal T}\sum_i C_i(\mathbf p_{i,t},d_{i,t},\boldsymbol\tau_{i,t})
\right].
$$

Here $\mathbf p_{i,t}$ gives the actual powers of the controlled devices,
$d_{i,t}$ is the uncontrollable net load and $\boldsymbol\tau_{i,t}$ gives
the tariffs. Device dynamics determine the actual power and next state
from the current state, the command and external inputs such as outdoor
temperature. Both device and network constraints apply.

## From device power to operating cost

The built-in environments apply the tariff once to each agent's net
meter power $P_{i,t}=d_{i,t}+\sum_j p_{i,j,t}$. Import is positive and
export is negative. With power in kW, step duration $\Delta t$ in hours
and prices in GBP/kWh, the energy cost in GBP is

$$
C^{\mathrm{energy}}_{i,t}=\Delta t\left[
\max(P_{i,t},0)c^{\mathrm{import}}_{i,t}
-\max(-P_{i,t},0)c^{\mathrm{export}}_{i,t}
\right].
$$

Battery degradation and generator fuel costs enter separately.
`TimeStep.costs.raw_agent` records operating costs in physical units.

## Rewards and constraints

`GridEnv` scales costs for learning. Let $\bar P$ be the mean configured
maximum power of the controllable devices, with a lower bound of
$10^{-6}$ kW. The scaled cost and environment reward are

$$
\widetilde C_{i,t}=200\,C_{i,t}/\bar P,\qquad
r_{i,t}=-\widetilde C_{i,t}/1000-C^{\mathrm{failure}}_t.
$$

The last term is the configured penalty for a failed power flow solve.
Constraint signals remain separate. Standard algorithms apply fixed
penalties and primal-dual algorithms update multipliers. Ranking policies
by constraint violations on validation episodes does not guarantee
physical feasibility.

For a signed margin $m$, the violation is $\max(m,0)$. If several devices
of one agent have the same constraint, their violations add and the largest
margin determines the agent's margin. A feasible device cannot cancel
another device's violation. Use raw violations for physical interpretation.

[Device constraints](../reference/devices.md#constraint-equations-and-learner-scales) ·
[Network constraints](../reference/environments.md#global-constraint-scales) ·
[Evaluation metrics](../evaluation.md#constraint-magnitudes)

## Time and observations

Each episode lasts `hours / dt` steps, where `dt` is the profile interval
in hours. At step $t$, an agent observes the current state and profile
values. Its action determines power over the interval and the state at
the next boundary. The [environment step](../reference/environment-contract.md#reset-and-step)
never resets the episode automatically.

Training and validation use successive periods of the training dataset.
Only training data enter the normalisation statistics. For evaluation,
specify the [dataset](../reference/data.md) with `data_path`.
