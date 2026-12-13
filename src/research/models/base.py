"""Model and optimizer registries, plus checkpoints that remember how to rebuild their model.

Every registered model follows one contract so search, RL, and training code can share them:

    model = MODELS.build(cfg.model, shape=observation_shape, num_actions=n)
    logits, value = model(batch)     # either is None if the model lacks that head
    model.heads                      # e.g. ("policy", "value")

"policy" is a distribution over actions (as logits). "value" is one scalar per observation; what
it means is up to the training signal: cost-to-go for heuristic search, return for RL.
"""

from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from research.registry import Registry
from research.runs import write_atomic

HEADS = ("policy", "value")

MODELS: Registry[type[nn.Module]] = Registry("model")

OPTIMIZERS: Registry[type[torch.optim.Optimizer]] = Registry("optimizer")
OPTIMIZERS.add("adam", torch.optim.Adam)
OPTIMIZERS.add("adamw", torch.optim.AdamW)
OPTIMIZERS.add("sgd", torch.optim.SGD)


def heads_of(model: nn.Module) -> tuple[str, ...]:
    """The heads a registered model declares (`model.heads`), typed for the checker.

    `nn.Module` resolves unknown attributes through `__getattr__`, so a type checker cannot see
    the plain `heads` attribute every registered model sets.
    """
    return cast(tuple[str, ...], model.heads)


def check_heads(heads: tuple[str, ...]) -> tuple[str, ...]:
    heads = tuple(heads)
    if not heads or set(heads) - set(HEADS):
        raise ValueError(f"model heads must be a nonempty subset of {HEADS}, got {heads}")
    return heads


def save_checkpoint(path: Path, model: nn.Module, spec: dict[str, Any], **meta: Any) -> None:
    """Save weights together with the full model spec (name, shape, options) that built them.

    `meta` records what the weights were trained for (environment, encoder, ...), so a loader
    can refuse a mismatched use.
    """
    payload = {"model": spec, "state_dict": model.state_dict(), "meta": meta}
    write_atomic(path, lambda p: torch.save(payload, p))


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model a checkpoint describes and load its weights. Returns (model, meta)."""
    payload = torch.load(path, weights_only=True, map_location=device)
    model = MODELS.build(payload["model"]).to(device)
    model.load_state_dict(payload["state_dict"])
    return model, payload["meta"]
