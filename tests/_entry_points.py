"""Stand-ins for installed entry points, shared by every test that needs one.

The fixtures that install them, `fake_entry_points` and the autouse
`_fresh_registry`, are in conftest.py. The classes are here, in a module of
their own, because test files annotate with them and a conftest is not a module
a test should import.
"""

from __future__ import annotations

from types import SimpleNamespace

from jamjet_guardrails.detectors import ENTRY_POINT_GROUP


class FakeEntryPoint:
    """The part of `importlib.metadata.EntryPoint` the registry uses: `name`,
    `dist` and `load()`. `load()` is where third-party code would run, so it
    records that it was called."""

    def __init__(self, name: str, target: object, dist: str | None, loaded: list[str]) -> None:
        self.name = name
        self.dist = None if dist is None else SimpleNamespace(name=dist)
        self._target = target
        self._loaded = loaded

    def load(self) -> object:
        self._loaded.append(self.name)
        if isinstance(self._target, BaseException):
            raise self._target
        return self._target


class FakeEntryPoints:
    """Stands in for `importlib.metadata.entry_points`.

    Refuses any group but the documented one, so a registry that asked for the
    wrong group would find nothing and a test that expects something would fail.
    """

    def __init__(self) -> None:
        self.loaded: list[str] = []
        self.listed = 0
        self.fails_with: Exception | None = None
        self._entries: list[FakeEntryPoint] = []

    def add(self, name: str, target: object, dist: str | None = "some-dist") -> None:
        self._entries.append(FakeEntryPoint(name, target, dist, self.loaded))

    def __call__(self, *, group: str) -> list[FakeEntryPoint]:
        assert group == ENTRY_POINT_GROUP, group
        self.listed += 1
        if self.fails_with is not None:
            raise self.fails_with
        return list(self._entries)
