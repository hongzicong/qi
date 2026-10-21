"""Explicit registries: imports of model dependencies happen only at load time."""
from __future__ import annotations

from threading import RLock
from typing import Generic, TypeVar

T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self):
        self._entries: dict[str, T] = {}
        self._lock = RLock()

    def register(self, name: str, implementation: T) -> None:
        with self._lock:
            if not name or name in self._entries:
                raise ValueError(f"Duplicate or empty registration: {name!r}")
            self._entries[name] = implementation

    def get(self, name: str) -> T:
        with self._lock:
            try:
                return self._entries[name]
            except KeyError:
                raise ValueError(f"Unknown plugin {name!r}; available: {self.names()}") from None

    def names(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._entries))


models: Registry = Registry()
hardware: Registry = Registry()
kernels: Registry = Registry()
reuse: Registry = Registry()
environments: Registry = Registry()
