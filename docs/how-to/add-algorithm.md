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

## Complete MADDPG example

Download {download}`maddpg.py <../../demonstration_projects/ev_charging/algorithms/maddpg.py>` and
{download}`hems_maddpg.py <../../docs/tutorials/examples/hems_maddpg.py>`.
Copy them into `projects/maddpg/`, then initialise data, verify it, and train:

```shell
mkdir -p projects/maddpg
cp demonstration_projects/ev_charging/algorithms/maddpg.py projects/maddpg/maddpg.py
cp docs/tutorials/examples/hems_maddpg.py projects/maddpg/experiment.py
uv run sageflex init-data --config projects/maddpg/experiment.py
uv run sageflex verify-data data/tutorial_maddpg_24h \
  --config projects/maddpg/experiment.py
uv run sageflex train projects/maddpg/experiment.py
```

Test the real boundaries: one eager update, one jitted update, policy artifact
round-trip, exact checkpoint resume, and common evaluator action shapes. Avoid
testing every private helper.

See {doc}`../how-to/maddpg` for the equations and walkthrough, and
{doc}`../custom-algorithm` for the provisional interface details.
