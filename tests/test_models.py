import numpy as np
import pytest
import torch

from research.models import MODELS, OPTIMIZERS, Predictor, fit_minibatches
from research.models.base import load_checkpoint, save_checkpoint


@pytest.mark.parametrize("name,shape", [("conv_net", (3, 4, 5)), ("mlp", (6,))])
@pytest.mark.parametrize("heads", [("policy",), ("value",), ("policy", "value")])
def test_models_return_only_the_heads_they_were_built_with(name, shape, heads):
    model = MODELS.build({"name": name, "heads": list(heads)}, shape=shape, num_actions=4)
    logits, value = model(torch.zeros(2, *shape))
    assert model.heads == heads
    assert (logits.shape == (2, 4)) if "policy" in heads else logits is None
    assert (value.shape == (2,)) if "value" in heads else value is None


def test_conv_net_takes_separate_options_per_head_and_rejects_unknown_heads():
    spec = {
        "name": "conv_net",
        "heads": ["policy", "value"],
        "body": {"channels": 4, "blocks": 0, "batch_norm": True},
        "policy_head": {"channels": 1, "hidden_layers": []},
        "value_head": {"channels": 2, "hidden_layers": [8, 8]},
    }
    model = MODELS.build(spec, shape=(3, 4, 4), num_actions=4)
    linear = lambda head: [m for m in head if isinstance(m, torch.nn.Linear)]  # noqa: E731
    assert len(linear(model.policy)) == 1 and len(linear(model.value)) == 3
    with pytest.raises(ValueError, match="heads"):
        MODELS.build({"name": "mlp", "heads": ["reward"]}, shape=(2,), num_actions=2)


@pytest.mark.parametrize("head", ["policy", "value"])
def test_conv_net_still_learns_when_every_plane_of_a_head_is_negative(head):
    """A ReLU on a head's few planes would let it die: constant output, no gradient to the body."""
    torch.manual_seed(0)
    model = MODELS.build({"name": "conv_net", "heads": [head]}, shape=(3, 4, 4), num_actions=4)
    reduction = next(m for m in getattr(model, head).modules() if isinstance(m, torch.nn.Conv2d))
    with torch.no_grad():
        reduction.bias.fill_(-100.0)
    logits, value = model(torch.rand(2, 3, 4, 4))
    output = logits if head == "policy" else value
    assert not torch.equal(output[0], output[1])
    output.square().sum().backward()
    assert all(p.grad is not None and p.grad.any() for p in model.body.parameters())


def test_predictor_returns_probabilities_and_values_as_plain_lists():
    model = MODELS.build({"name": "mlp"}, shape=(3,), num_actions=2)
    probabilities, values = Predictor(model)([np.zeros(3, np.float32), np.ones(3, np.float32)])
    assert probabilities is not None and values is not None
    assert len(probabilities) == len(values) == 2
    assert sum(probabilities[0]) == pytest.approx(1.0) and isinstance(values[0], float)


def test_fit_minibatches_reduces_loss_and_counts_steps():
    torch.manual_seed(0)
    model = torch.nn.Linear(1, 1)
    optimizer = OPTIMIZERS.build({"name": "sgd", "lr": 0.1}, model.parameters())
    examples = [(np.array([x], np.float32), np.array([2 * x], np.float32)) for x in range(5)]

    def loss_fn(model, inputs, targets):
        return torch.nn.functional.mse_loss(model(inputs), targets)

    fit = lambda epochs: fit_minibatches(  # noqa: E731
        model, optimizer, examples, loss_fn, epochs=epochs, batch_size=2,
        generator=torch.Generator().manual_seed(0),
    )  # fmt: skip
    first = fit(1)
    # 5 examples in batches of 2 -> 3 steps per epoch
    assert (first.optimizer_steps, first.training_examples) == (3, 5)
    later = fit(20)
    assert (later.optimizer_steps, later.training_examples) == (60, 100)
    assert later.mean_loss is not None and first.mean_loss is not None
    assert later.mean_loss < first.mean_loss
    assert fit_minibatches(model, optimizer, [], loss_fn).mean_loss is None


def test_checkpoint_rebuilds_the_model_from_its_own_spec(tmp_path):
    spec = {
        "name": "mlp",
        "heads": ["policy"],
        "hidden_layers": [5],
        "shape": [3],
        "num_actions": 2,
    }
    model = MODELS.build(spec)
    save_checkpoint(tmp_path / "checkpoint.pt", model, spec, env="cart_pole")
    loaded, meta = load_checkpoint(tmp_path / "checkpoint.pt")
    assert meta == {"env": "cart_pole"} and loaded.heads == ("policy",)
    x = torch.ones(1, 3)
    torch.testing.assert_close(loaded(x)[0], model(x)[0])
