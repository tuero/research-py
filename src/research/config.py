"""YAML experiment configs with inheritance and command-line overrides.

A config is a plain YAML mapping. Two conveniences sit on top of that:

* `base: other.yaml` (a path relative to the file, or a list of them) loads the named files
  first and merges this file over them, so a variant only states what it changes.
* `key.path=value` overrides from the command line are merged last.

`${...}` interpolation (for example `seed: ${seed}`) is OmegaConf's and is resolved when the
config is converted to plain containers with `to_dict`.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def _load_file(path: Path) -> DictConfig:
    config = OmegaConf.load(path)
    if not isinstance(config, DictConfig):
        raise ValueError(f"{path}: a config must be a YAML mapping")
    # Merge parents first so this file's values win
    bases = config.pop("base", None) or []
    if isinstance(bases, str):
        bases = [bases]
    parents = [_load_file(path.parent / base) for base in bases]
    return _mapping(OmegaConf.merge(*parents, config))


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> DictConfig:
    """Load `path`, apply its `base` chain, then apply `key=value` overrides."""
    config = _load_file(Path(path))
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"override {override!r} must look like key.path=value")
    return _mapping(OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides))))


def _mapping(config: Any) -> DictConfig:
    """Narrow a merge result to DictConfig; merging mappings always produces one."""
    if not isinstance(config, DictConfig):
        raise TypeError(f"expected a mapping config, got {type(config).__name__}")
    return config


def to_dict(config: Any) -> Any:
    """Resolve interpolations and return plain dicts/lists (for kwargs, JSON, and pickling)."""
    return OmegaConf.to_container(config, resolve=True) if OmegaConf.is_config(config) else config


def save_config(config: DictConfig, path: Path) -> None:
    """Write the fully resolved config, so a run directory records exactly what ran."""
    path.write_text(OmegaConf.to_yaml(config, resolve=True))
