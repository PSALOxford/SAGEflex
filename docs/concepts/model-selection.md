# Model selection and held-out evaluation

SAGEflex separates training, validation selection, and final test evaluation.
This is an experimental protocol, not merely a logging convention.

## Chronological membership

Complete episodes are assigned chronologically to train, validation, and test
splits. Seeds do not reshuffle split membership. Training may change the order
of complete training episodes; validation and test traverse their held-out
episodes chronologically.

Normalization and learned preprocessing fit training data only.

## Selection strategies

`selection_strategy="validation"`
: Evaluates update zero and configured validation boundaries using the declared
  validation seeds. Soft-constrained learners select by mean episode return.
  Hard-constrained learners first apply the configured feasibility rule, then
  use economic cost; if no candidate is feasible, the recorded fallback ranks
  violation before cost.

`selection_strategy="final"`
: Publishes the final policy without a validation split. This is appropriate
  for smoke tests or a final fit after a protocol has already been fixed. It is
  not silently substituted for validation selection.

Test data is opened only by the separate evaluation workflow. Repeating test
evaluation to tune a method turns the test set into development data and must
be reported as such.

## Independent and chronological-carry evaluation

Independent mode resets physical state for every test episode. Chronological
carry is allowed only when the artifact proves source-ID adjacency and timeline
continuity. The requested mode is recorded in the evaluation protocol ID.

## Statistical interpretation

One deterministic rollout is useful for diagnosing dispatch but is not an
estimate of algorithm variance. Report the training seeds, evaluation seeds,
episode membership, aggregation, hardware/backend, and selection rule. Avoid
presenting the best of several test runs as an untouched held-out result.

See {doc}`../evaluation` for commands and {doc}`../reference/run-artifacts` for
the records that bind a selected policy to its evidence.
