# Add an algorithm or policy network

A project-local algorithm provides one `AlgorithmDefinition` containing its
config class, learning loop, learner builder and inference-policy loader.
The run shell never branches
on the algorithm name.

## Boundaries to implement

Learner
: Owns the mathematical update, JAX learner state, policy export, exact
  serialization/restoration, and tracking metrics. It must not own run
  directories, validation cadence, or W&B.

Policy
: Inference-only action application plus artifact serialization. Evaluation
  does not rebuild trainer internals.

AlgorithmDefinition
: Names the method and config class, selects its local `learn` function, builds the learner, and
  reconstructs policies from saved artifacts.

Keep the module reading order close to the mathematics: networks, rollout,
targets/advantages, losses, update, learn, definition. Reuse only genuinely common
exact-shape and probability primitives from `sageflex.algorithm_tools`.

Use `env.reset_env` and `env.step_arrays` inside numerical rollouts. They
return flat, unpadded observations and `(num_agents,)` rewards; gather local
neural batches with the static indices in `sageflex.agents.batching`.
Inference policies still accept public `TimeStep` dictionaries. See the
{ref}`numerical training interface <numerical-training-interface>`.

## MADDPG in the EV charging project

Follow {doc}`../tutorials/4_customisation` to train the two charging agents.
The project defines the learner and policy in
{download}`algorithms/maddpg.py <../../demonstration_projects/ev_charging/algorithms/maddpg.py>`.
The last definition connects them to the training and evaluation APIs.

```{literalinclude} ../../demonstration_projects/ev_charging/algorithms/maddpg.py
:language: python
:start-at: MADDPG = AlgorithmDefinition(
```

The experiment selects this definition in `conf/maddpg.py`. When changing
the learner, check that an exported policy reproduces the same actions
and that resuming a checkpoint preserves the next update.
