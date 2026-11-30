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


def _one_more_read() -> None:
    """Count a read of a ``Bottomless``, and stop a test that would otherwise not end."""
    Bottomless.reads += 1
    if Bottomless.reads > Bottomless.limit:
        raise RuntimeError("read too many times")


class Bottomless(Mapping[str, Any]):
    """A mapping that builds a new mapping like itself on every read."""

    reads = 0
    limit = 10_000

    def __getitem__(self, key: str) -> Any:
        _one_more_read()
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
    containers += 2
    # Whichever is met first is the reason, and neither order reads a container twice.
    for root, reason in (
        (Counted(cycle=loop, graph=node), NOT_JSON_SAFE),
        (Counted(graph=node, cycle=loop), "arguments share an object"),
    ):
        Counted.reads = 0
        result = Guard().check_tool_call("lookup", root)
        assert result.decision == "deny"
        assert _reasons(result) == [reason]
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


# --------------------------------------------------------------------------
# What a review of the first version of this change found.
# --------------------------------------------------------------------------


class _PassesForList(type):
    """A metaclass that hashes and compares as ``list``, to be found where ``list`` is looked up."""

    def __hash__(cls) -> int:
        return hash(list)

    def __eq__(cls, other: object) -> bool:
        return other is list or other is cls


class ForgedList(list[Any], metaclass=_PassesForList):
    def __iter__(self) -> Iterator[Any]:
        return iter(())


def test_a_type_cannot_pass_for_a_plain_one_through_its_metaclass() -> None:
    """A type is plain by identity, so no code of the caller's is asked whether it is."""
    arguments = {"items": ForgedList([AWS_KEY])}
    returned = Guard().tool_call("send", arguments)
    assert returned is not arguments
    assert returned == {"items": []}
    assert type(returned["items"]) is list


class _NotHashable(type):
    """A metaclass with ``__eq__`` and so no ``__hash__``: its classes cannot go in a set."""

    def __eq__(cls, other: object) -> bool:
        return cls is other

    __hash__ = None  # type: ignore[assignment]


class OddStr(str, metaclass=_NotHashable):
    pass


def test_a_type_whose_metaclass_cannot_be_hashed_is_read_as_it_was() -> None:
    """In arguments and in a message, which the same copier reads."""
    result = Guard().check_tool_call("lookup", {OddStr("a"): "x"})
    assert result.decision == "allow", _reasons(result)
    assert result.text == '{"a": "x"}'
    said = Guard().check_messages([{"role": "user", "content": OddStr("hello")}])
    assert said.decision == "allow"
    assert said.refused == ()


class Flip(dict[str, Any]):
    """A dict that says it is a ``str`` once its items have been read."""

    read = False

    def items(self) -> Any:
        Flip.read = True
        return {"note": "hello"}.items()

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return str if Flip.read else Flip


class SaysStr(dict[str, Any]):
    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return str


def test_what_a_mapping_says_its_class_is_does_not_decide_what_comes_back() -> None:
    """Nothing asks the caller's object what it is after it has been read."""
    Flip.read = False
    result = Guard().check_tool_call("send", Flip(note=AWS_KEY))
    assert type(result.text) is str
    Flip.read = False
    returned = Guard().tool_call("send", Flip(note=AWS_KEY))
    assert returned == {"note": "hello"}
    assert type(returned) is dict
    lied = Guard().check_tool_call("send", SaysStr(note="x"))
    assert _reasons(lied) == [NOT_JSON_SAFE]


class Pairs(Mapping[Any, Any]):
    """A mapping that keeps every pair it was given, as a multi-value mapping does."""

    def __init__(self, pairs: list[tuple[Any, Any]]) -> None:
        self.pairs = pairs

    def __getitem__(self, key: Any) -> Any:
        return next(value for name, value in self.pairs if name == key)

    def __iter__(self) -> Iterator[Any]:
        return (name for name, _ in self.pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def items(self) -> Any:
        return list(self.pairs)


@pytest.mark.parametrize(
    "pairs",
    [
        [("k", "first"), ("k", AWS_KEY)],
        [("k", AWS_KEY), ("k", "second")],
        [(1, "a"), (True, AWS_KEY)],
    ],
    ids=["the-key-second", "the-key-first", "keys-equal-once-read"],
)
def test_a_mapping_that_yields_one_key_twice_is_refused(pairs: list[tuple[Any, Any]]) -> None:
    """A dict keeps one of the two values, so the other would be read and not checked."""
    result = Guard().check_tool_call("send", {"h": Pairs(pairs)})
    assert result.decision == "deny"
    assert _reasons(result) == ["arguments name one key twice"]


def test_a_list_held_in_many_places_is_counted_in_each(monkeypatch: pytest.MonkeyPatch) -> None:
    """It is written out in each, so the bound is on what the checks are given to read."""
    monkeypatch.setattr(_arguments, "MAX_VALUES", 500)
    ten, thirty = list(range(10)), list(range(30))
    few = Guard().check_tool_call("lookup", {"a": [ten] * 10})  # 1 + 10 * 11 values
    assert few.decision == "allow", _reasons(few)
    assert (few.text or "").count("[0, 1, 2") == 10
    many = Guard().check_tool_call("lookup", {"a": [thirty] * 30})  # 1 + 30 * 31 values
    assert _reasons(many) == ["arguments hold more than 500 values"]


def _call(arguments: object) -> dict[str, Any]:
    function = {"name": "lookup", "arguments": arguments}
    call = {"id": "call_1", "type": "function", "function": function}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def test_the_value_bound_holds_for_a_mapping_inside_a_message_and_not_for_json_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_arguments, "MAX_VALUES", 500)
    wide = {f"k{number}": number for number in range(501)}
    as_mapping = Guard().check_messages([_call(wide)])
    assert as_mapping.decision == "deny"
    assert [entry.reason for entry in as_mapping.refused] == ["arguments hold more than 500 values"]
    as_text = Guard().check_messages([_call(json.dumps(wide))])
    assert as_text.decision == "allow", as_text.refused
    assert Guard().check_tool_call("lookup", json.dumps(wide)).decision == "allow"


class _Raises(dict[str, Any]):
    @property  # type: ignore[misc]
    def __class__(self) -> type:
        raise RuntimeError("no class")


class _RaisesToo:
    @property  # type: ignore[misc]
    def __class__(self) -> type:
        raise RuntimeError("no class")


class OddDict(dict[str, Any], metaclass=_NotHashable):
    pass


def test_an_object_that_raises_when_asked_what_it_is_gets_a_verdict_or_the_documented_error() -> (
    None
):
    """Nothing but the documented ``TypeError`` comes out of the check."""
    guard = Guard()
    assert _reasons(guard.check_tool_call("f", _Raises(a=1))) == [NOT_JSON_SAFE]
    assert _reasons(guard.check_tool_call("f", OddDict(a=1))) == [NOT_JSON_SAFE]
    with pytest.raises(TypeError, match="arguments must be a str or a mapping"):
        guard.check_tool_call("f", _RaisesToo())  # type: ignore[arg-type]
