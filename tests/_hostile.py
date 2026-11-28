"""A `str` subclass whose every override is a lie, and a count of how often one ran.

An SDK or an enum hands code a `str` subclass all the time, and a subclass is
free to answer `str()`, `format()`, `==`, `hash()` and `len()` with something
other than the characters it holds. The data is what a caller meant to check.
A guard that reads the data, checks it, and then hands back the SUBCLASS object
has handed back something whose `f"{text}"` is whatever the subclass says.

Every override below records its name in `HostileText.calls` and returns a
value that would be a leak or a wrong answer if anything used it. A test makes
the call, then asserts `calls` is empty (nothing consulted the subclass) and
that what came back is an exact `str` holding the data.
"""

from __future__ import annotations

from collections.abc import Iterator

LEAK = "LEAKED-BY-A-SUBCLASS"


class HostileText(str):
    calls: list[str] = []  # noqa: RUF012 - one shared log is the point

    def __str__(self) -> str:
        HostileText.calls.append("__str__")
        return LEAK

    def __format__(self, format_spec: str) -> str:
        HostileText.calls.append("__format__")
        return LEAK

    def __repr__(self) -> str:
        HostileText.calls.append("__repr__")
        return LEAK

    def __eq__(self, other: object) -> bool:
        HostileText.calls.append("__eq__")
        return True

    def __ne__(self, other: object) -> bool:
        HostileText.calls.append("__ne__")
        return False

    def __hash__(self) -> int:
        HostileText.calls.append("__hash__")
        return 0

    def __len__(self) -> int:
        HostileText.calls.append("__len__")
        return 0

    def __iter__(self) -> Iterator[str]:
        HostileText.calls.append("__iter__")
        return iter(LEAK)


def fresh(data: str) -> HostileText:
    """A hostile text holding ``data``, with the log emptied first."""
    HostileText.calls.clear()
    return HostileText(data)
