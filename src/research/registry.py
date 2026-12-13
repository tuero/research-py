"""Name -> object registries, so configs can select components by name.

    SEARCHERS = Registry("search algorithm")

    @SEARCHERS.register("levin")
    def search(problem, policy, *, max_expansions=1000, ...): ...

A config section then names the entry and supplies its keyword arguments:

    search:
      name: levin
      max_expansions: 500

and the app either looks it up (`SEARCHERS.get("levin")`) or builds it in one step
(`SEARCHERS.build(cfg.search, ...)`), which calls the entry with the remaining keys.
"""

from collections.abc import Callable, Iterator, Mapping
from typing import Any


class Registry[T]:
    def __init__(self, kind: str):
        self.kind = kind  # Only used to make error messages readable
        self._entries: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        """Decorator that files `entry` under `name` and returns it unchanged."""

        def decorator(entry: T) -> T:
            self.add(name, entry)
            return entry

        return decorator

    def add(self, name: str, entry: T) -> None:
        if name in self._entries:
            raise ValueError(f"{self.kind} {name!r} is already registered")
        self._entries[name] = entry

    def get(self, name: str) -> T:
        try:
            return self._entries[name]
        except KeyError:
            known = ", ".join(sorted(self._entries))
            raise KeyError(f"unknown {self.kind} {name!r}; available: {known}") from None

    def build(self, spec: Mapping[str, Any], *args: Any, **extra: Any) -> Any:
        """Call the entry named by `spec["name"]` with the spec's other keys as keyword arguments.

        `args` and `extra` carry what only the caller knows at runtime (an observation shape, a
        parameter list, ...); they are passed alongside the configured values.
        """
        options = {key: value for key, value in spec.items() if key != "name"}
        entry = self.get(spec["name"])
        if not callable(entry):
            raise TypeError(f"{self.kind} {spec['name']!r} cannot be built: it is not callable")
        return entry(*args, **options, **extra)

    def names(self) -> list[str]:
        return sorted(self._entries)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())
