import pytest

from research.config import load_config, to_dict
from research.registry import Registry


def test_registry_builds_named_entries_with_config_and_runtime_arguments():
    shapes = Registry("shape")

    @shapes.register("box")
    def box(width, height=1, *, unit="m"):
        return f"{width}x{height}{unit}"

    assert shapes.get("box") is box and "box" in shapes and shapes.names() == ["box"]
    # `name` selects the entry, the other keys are its options, extras come from the caller
    assert shapes.build({"name": "box", "height": 3}, 2, unit="cm") == "2x3cm"
    with pytest.raises(KeyError, match="unknown shape 'disc'; available: box"):
        shapes.get("disc")
    with pytest.raises(ValueError, match="already registered"):
        shapes.add("box", box)


def test_config_inherits_from_base_then_applies_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 1\nsearch: {name: levin, epsilon: 0.1}\n")
    (tmp_path / "variant.yaml").write_text(
        "base: base.yaml\nsearch: {epsilon: 0.5, seed: '${seed}'}\n"
    )
    config = load_config(tmp_path / "variant.yaml", ["seed=7", "search.batch=4"])
    # The variant overrides one key of `search`, keeps the rest, and interpolation sees the
    # command-line seed
    assert to_dict(config) == {
        "seed": 7,
        "search": {"name": "levin", "epsilon": 0.5, "seed": 7, "batch": 4},
    }
    with pytest.raises(ValueError, match="key.path=value"):
        load_config(tmp_path / "variant.yaml", ["seed"])


def test_every_shipped_config_loads_and_names_registered_components():
    from pathlib import Path

    from research.envs import ENVS
    from research.models import MODELS, OPTIMIZERS
    from research.rl import ALGORITHMS
    from research.search import SEARCHERS

    registries = {
        "env": ENVS,
        "search": SEARCHERS,
        "model": MODELS,
        "optimizer": OPTIMIZERS,
        "algorithm": ALGORITHMS,
    }
    paths = sorted(Path(__file__).parents[1].glob("configs/*/*.yaml"))
    assert len(paths) >= 7
    for path in paths:
        config = to_dict(load_config(path))
        for section, registry in registries.items():
            if section in config:
                assert config[section]["name"] in registry, f"{path}: {section}"
