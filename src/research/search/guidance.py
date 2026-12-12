"""How a search asks for guidance, independent of what produces it.

Policy-guided searches call a `Guide` with a batch of `Request`s and get one `Evaluation` back
per request. A guide can be handwritten (see `examples/sokoban_guided.py`) or backed by a model
through `EncodedGuidance`, which handles observation encoding and action indexing.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Request[S, A]:
    state: S
    actions: tuple[A, ...]  # The legal actions the search wants weights for, in this order


@dataclass(frozen=True, slots=True)
class Evaluation:
    weights: Sequence[float]  # Nonnegative, one per requested action; need not be normalised
    heuristic: float = 0.0  # Estimated cost-to-go; ignored by purely policy-guided searches


type Guide[S, A] = Callable[[Sequence[Request[S, A]]], Sequence[Evaluation]]
type Heuristic[S] = Callable[[Sequence[S]], Sequence[float]]

# What a model predictor returns for a batch: per-action probabilities and values. Either is
# None when the model has no such head
type Predictions = tuple[Sequence[Sequence[float]] | None, Sequence[float] | None]


@dataclass(frozen=True, slots=True)
class EncodedGuidance[S, A, O]:
    """Adapt a batched observation predictor to the search-facing guidance interfaces.

    `predict` covers the model's full action vocabulary; `action_index` picks out the entries
    for the legal actions a search actually asked about.
    """

    encode: Callable[[S], O]
    predict: Callable[[Sequence[O]], Predictions]
    action_index: Callable[[A], int]

    def policy(self, requests: Sequence[Request[S, A]]) -> list[Evaluation]:
        """A `Guide`: policy weights plus the value head's estimate when there is one."""
        weights, values = self.predict([self.encode(r.state) for r in requests])
        if weights is None:
            raise ValueError("policy-guided search needs a policy prediction")
        if values is None:
            values = (0.0,) * len(requests)
        return [
            Evaluation([row[self.action_index(a)] for a in r.actions], value)
            for r, row, value in zip(requests, weights, values, strict=True)
        ]

    def heuristic(self, states: Sequence[S]) -> Sequence[float]:
        """A `Heuristic`: cost-to-go estimates from the value head."""
        _, values = self.predict([self.encode(state) for state in states])
        if values is None:
            raise ValueError("heuristic search needs a cost-to-go prediction")
        return values
