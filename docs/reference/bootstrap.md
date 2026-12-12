# Bootstrap loop

Bootstrap training teaches a model to guide a search using the search's own solutions. At
first the model is random and only easy problems are solved within the budget. Their solutions
become training data, the model improves, and harder problems come within reach.

## One round

```text
for each round:
    shuffle the training problems and split them into batches
    for each batch:
        search every problem in the batch   (concurrently, all with the same model weights)
        learn from the solutions found      (updates the model)
    search the validation problems          (never used for learning)
    pick the next round's expansion budget
```

The model is fixed while a batch is searched, so the searches of a batch are independent and
can run [in parallel](parallel.md). `bootstrap.training_batch_size` therefore sets both how
many searches can run at once and how often the model is updated.

## Learning from solutions

Each step of a solution trajectory becomes one supervised example:

| Field | Value | Trains |
|---|---|---|
| observation | the encoded state | |
| action | the move the solution took there | policy head, cross-entropy |
| cost-to-go | the solution's remaining cost from there | value head, squared error |

Only the heads the model has are trained. Unsolved searches contribute nothing.

| `learner` option | Default | Meaning |
|---|---|---|
| `epochs` | 1 | Passes over the batch's examples per learning step |
| `batch_size` | 32 | Minibatch size |
| `policy_loss_weight` | 1.0 | Weight of the policy loss |
| `value_loss_weight` | 1.0 | Weight of the value loss |
| `scale_loss_by_expansions` | true | Weight each trajectory's policy loss by the expansions its search needed, so hard-won solutions count for more (the LTS loss) |

## Expansion budget

Every search in a round is allowed the same number of node expansions. The budget starts at
`initial_budget` and never exceeds `maximum_budget`. `budget_policy` decides how it changes
between rounds:

| Policy | Rule |
|---|---|
| `fixed` | Never changes |
| `multiply_each_round` | Multiplied by `budget_multiplier` after every round |
| `multiply_when_training_stalls` | Multiplied when a round solves no more training problems than the round before |
| `adaptive_solved_progress` | The LTS+CM schedule, below |

`adaptive_solved_progress` keeps the budget while training is making progress, meaning both:

- the share of training problems solved *for the first time* this round exceeds
  `minimum_training_progress`, and
- the round solved more than `1 + minimum_training_progress` times as many as the last.

Otherwise the budget is multiplied by `budget_multiplier`, plus the average effort the new
solutions needed: the expansions spent on first-time solutions divided by the number of
problems still never solved.

## Stopping

Training ends at the first of:

- a round solves at least `validation_solved_ratio` of the validation problems, and
  `extra_rounds_after_validation` further rounds have run;
- `max_rounds` rounds have run;
- `time_limit_seconds` of wall-clock time has passed (0 means no limit);
- a stop is requested with Ctrl-C.

When time runs out or a stop is requested, running searches are cancelled and the result is
marked `stopped`.

## Evaluation

`evaluate` is the held-out counterpart used by
[`bootstrap-test`](../apps/bootstrap-test.md): no learning, and only unsolved problems are
retried, each round with `budget_multiplier` times the budget.

## Using the loop directly

`research.bootstrap.loop` knows nothing about environments, algorithms, models, or
parallelism. It deals in problem indices and two callables:

```python
from random import Random
from research.bootstrap import TrainOptions, train

result = train(
    training_indices,
    validation_indices,
    search,  # search(jobs) -> one Attempt per Job; typically WorkerPool.map
    learn,  # learn(attempts) -> a FitReport; typically a TrajectoryLearner
    TrainOptions(max_rounds=10, training_batch_size=32, initial_budget=2000),
    rng=Random(0),
)
```

This is what makes the loop easy to test: the test suite drives it with fake searches to check
ordering, budgets, stopping, and checkpoint cadence. `apps/bootstrap_train.py` shows the full
wiring in about a hundred lines.
