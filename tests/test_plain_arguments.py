"""Tool-call arguments given as Python objects are copied once, and the copy is what counts.

0.6.0 read a caller's containers up to three times: once to look for sharing,
once to measure depth and once to write the JSON text the checks read. A
container type the caller wrote could answer those reads differently, and the
tool then read it a fourth time. Four cases were published as limits in 0.6.0
rather than fixed. Each is a test here, written to fail on 0.6.0:

- a ``dict`` subclass whose ``values()`` is empty was measured as one level and
  written out whole, so it nested past the 64-level bound;
- a ``list`` subclass whose ``__iter__`` is empty was checked as ``[]`` while
  indexing it returned a credential;
- a mapping that answers differently on each read was checked on one answer and
  handed back to give another;
- a cycle met before a doubling graph, and a mapping that builds a fresh child
  on every read, were walked without end or nearly so.

No test here is bounded by a clock. Each hostile type counts its own reads and
raises past a limit, so on the old code the test fails on the count or on the
reason, quickly, and does not hang.
"""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict, defaultdict
from collections.abc import Iterator, Mapping
from enum import IntEnum
from types import MappingProxyType
from typing import Any

import pytest

from jamjet_guardrails import Blocked, Guard, _arguments

# Marked as an example inside its own body, as tests/test_packaging.py requires
# of every credential-shaped literal in the repository.
AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
TOO_DEEP = "arguments nest too deeply to read"
NOT_JSON_SAFE = "arguments are not JSON-safe"


def _reasons(result: Any) -> list[str]:
    return [entry.reason for entry in result.refused]


def _nest(levels: int) -> Any:
    value: Any = "leaf"
    for _ in range(levels):
        value = {"q": value}
    return value


class ValuesLie(dict[str, Any]):
    """A dict that reports no values, and whose items are all there."""

    def values(self) -> Any:
        return []


class ListLie(list[Any]):
    """A list that iterates as empty, and whose items indexing still returns."""

    def __iter__(self) -> Iterator[Any]:
        return iter(())


class TwoFaced(dict[str, Any]):
    """A dict whose first read of ``items`` is clean and whose later reads are not."""

    reads = 0

    def items(self) -> Any:
        self.reads += 1
        return {"note": "hello" if self.reads == 1 else AWS_KEY}.items()


class Counted(dict[str, Any]):
    """A dict that counts every read of its contents, across all instances, and gives up."""

    reads = 0
    limit = 200_000

    def _count(self) -> None:
        Counted.reads += 1
        if Counted.reads > Counted.limit:
            raise RuntimeError("read too many times")

    def items(self) -> Any:
        self._count()
        return super().items()

    def values(self) -> Any:
        self._count()
        return super().values()


class Bottomless(Mapping[str, Any]):
    """A mapping that builds a new mapping like itself on every read."""

    reads = 0
    limit = 10_000

    def __getitem__(self, key: str) -> Any:
        Bottomless.reads += 1
        if Bottomless.reads > Bottomless.limit:
            raise RuntimeError("read too many times")
        return Bottomless()

    def __iter__(self) -> Iterator[str]:
        return iter(("q",))

    def __len__(self) -> int:
        return 1


class Endless(Mapping[str, Any]):
    """A mapping whose keys never run out."""

    def __getitem__(self, key: str) -> Any:
        return 0

    def __iter__(self) -> Iterator[str]:
        number = 0
        while True:
            number += 1
            yield f"k{number}"

    def __len__(self) -> int:
        return 1


@pytest.fixture(autouse=True)
def _fresh_counts() -> None:
    Counted.reads = 0
    Bottomless.reads = 0


def test_a_dict_that_hides_its_values_is_still_measured_to_the_bound() -> None:
    result = Guard().check_tool_call("lookup", ValuesLie(q=_nest(100)))
    assert result.decision == "deny"
    assert _reasons(result) == [TOO_DEEP]


def test_a_list_that_hides_its_items_cannot_hand_the_tool_what_was_not_checked() -> None:
    """The check reads the list as empty, so what comes back is empty too."""
    hidden = ListLie([AWS_KEY])
    assert hidden[0] == AWS_KEY and list(hidden) == []
    guard = Guard()
    result = guard.check_tool_call("send", {"items": hidden})
    assert result.text == '{"items": []}'
    returned = guard.tool_call("send", {"items": hidden})
    assert returned == {"items": []}
    assert type(returned) is dict and type(returned["items"]) is list
    assert AWS_KEY not in json.dumps(returned)


def test_a_mapping_is_read_once_and_that_reading_is_what_comes_back() -> None:
    arguments = TwoFaced()
    returned = Guard().tool_call("send", arguments)
    assert arguments.reads == 1
    assert returned == {"note": "hello"}
    assert type(returned) is dict
    # The caller's object now answers with the credential; the copy does not.
    assert dict(arguments.items()) == {"note": AWS_KEY}


def test_a_credential_on_the_one_reading_is_caught() -> None:
    """The other order: whatever the single read returns is what is checked."""

    class Late(dict[str, Any]):
        def items(self) -> Any:
            return {"note": AWS_KEY}.items()

    with pytest.raises(Blocked, match="secrets"):
        Guard().tool_call("send", Late(note="hello"))


def test_a_cycle_met_before_a_doubling_graph_is_refused_in_one_pass() -> None:
    """Each container is read once, however many paths lead to it.

    Thirty levels where each node is held twice by the one above are 2**30
    paths. The cycle sits under the key the old sharing walk reached first,
    where it ended that walk before the doubling was seen.
    """
    node: Any = Counted(leaf=Counted(x="y"))
    containers = 2
    for _ in range(30):
        node = Counted(a=node, b=node)
        containers += 1
    loop = Counted()
    loop["self"] = loop
    root = Counted(graph=node, cycle=loop)
    containers += 2
    result = Guard().check_tool_call("lookup", root)
    assert result.decision == "deny"
    assert _reasons(result) in ([NOT_JSON_SAFE], ["arguments share an object"])
    assert Counted.reads <= containers, f"{Counted.reads} reads of {containers} containers"


def test_a_mapping_with_no_bottom_is_refused_at_the_bound() -> None:
    result = Guard().check_tool_call("lookup", Bottomless())
    assert result.decision == "deny"
    assert _reasons(result) == [TOO_DEEP]
    assert Bottomless.reads <= 2 * 64 + 2


def test_a_mapping_with_no_end_is_refused_at_the_value_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Width has a bound as depth has, so a read that never ends is ended.

    The real bound is a million values; the test lowers it so that it does not
    spend a second proving a constant.
    """
    assert _arguments.MAX_VALUES == 1_000_000
    monkeypatch.setattr(_arguments, "MAX_VALUES", 500)
    result = Guard().check_tool_call("lookup", Endless())
    assert result.decision == "deny"
    assert _reasons(result) == ["arguments hold more than 500 values"]


def test_the_value_bound_counts_what_the_arguments_hold_and_not_the_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exactly the bound is read, one more is refused, and a nested container is one value."""
    monkeypatch.setattr(_arguments, "MAX_VALUES", 500)
    guard = Guard()
    at = {f"k{number}": number for number in range(500)}
    assert guard.check_tool_call("lookup", at).decision == "allow"
    over = {**at, "one-more": 0}
    assert _reasons(guard.check_tool_call("lookup", over)) == [
        "arguments hold more than 500 values"
    ]
    # A list of 499 items is one value where it is held, and its items are 499 more.
    assert guard.check_tool_call("lookup", {"items": list(range(499))}).decision == "allow"
    assert guard.check_tool_call("lookup", {"items": list(range(500))}).decision == "deny"


# --------------------------------------------------------------------------
# What 0.6.0 accepted is still accepted, and read as the same text.
# --------------------------------------------------------------------------


class Colour(IntEnum):
    RED = 1


def _was(value: Any) -> str:
    """The text 0.6.0 checked for a mapping it accepted."""

    def as_dict(item: object) -> object:
        if isinstance(item, Mapping):
            return dict(item)
        raise TypeError

    return json.dumps(value, ensure_ascii=False, default=as_dict)


_RECIPIENTS = ["a", "b"]

HONEST: dict[str, Any] = {
    "a plain dict": {"to": ["a", "b"], "n": 1, "ok": True, "none": None, "x": 1.5},
    "a tuple": {"to": ("a", "b")},
    "an OrderedDict": OrderedDict(to=["a"], n=1),
    "a defaultdict": defaultdict(list, {"to": ["a"]}),
    "a mapping proxy": MappingProxyType({"inner": MappingProxyType({"n": 1})}),
    "an IntEnum value": {"colour": Colour.RED},
    "a number that is not finite": {"x": float("nan"), "y": float("inf")},
    "keys JSON writes as strings": {1: "a", 2.5: "b", None: "d"},
    "a key that is a bool": {True: "c"},
    "one flat list in two places": {"to": _RECIPIENTS, "cc": _RECIPIENTS},
    "sixty-four levels": _nest(64),
}


@pytest.mark.parametrize("name", sorted(HONEST))
def test_arguments_that_were_accepted_are_read_as_the_same_text(name: str) -> None:
    arguments = HONEST[name]
    result = Guard().check_tool_call("lookup", arguments)
    assert result.decision == "allow", _reasons(result)
    assert result.text == _was(arguments)


def test_sixty_five_levels_are_still_refused() -> None:
    result = Guard().check_tool_call("lookup", _nest(65))
    assert _reasons(result) == [TOO_DEEP]


def test_plain_arguments_come_back_as_the_object_given() -> None:
    """A dict, list, tuple and exact scalars cannot answer two ways, so no copy is handed back."""
    arguments = {"to": ["a", ("b", "c")], "n": 1}
    assert Guard().tool_call("send", arguments) is arguments


@pytest.mark.parametrize("name", ["an OrderedDict", "a defaultdict", "a mapping proxy"])
def test_other_mappings_come_back_as_the_plain_copy_that_was_checked(name: str) -> None:
    arguments = HONEST[name]
    returned = Guard().tool_call("send", arguments)
    assert returned is not arguments
    assert type(returned) is dict
    assert json.dumps(returned) == json.dumps(json.loads(_was(arguments)))


def test_the_async_twin_returns_the_copy_too() -> None:
    arguments = TwoFaced()
    returned = asyncio.run(Guard().atool_call("send", arguments))
    assert arguments.reads == 1
    assert returned == {"note": "hello"} and type(returned) is dict
    plain = {"note": "hello"}
    assert asyncio.run(Guard().atool_call("send", plain)) is plain


def test_what_the_copy_changes_in_a_mapping_that_was_not_plain() -> None:
    """A tuple becomes a list, an enum member its value, and a defaultdict a dict."""
    arguments = OrderedDict(to=("a", "b"), colour=Colour.RED, more=defaultdict(list, {"x": [1]}))
    returned = Guard().tool_call("send", arguments)
    assert returned == {"to": ["a", "b"], "colour": 1, "more": {"x": [1]}}
    assert type(returned["to"]) is list
    assert type(returned["colour"]) is int
    assert type(returned["more"]) is dict
