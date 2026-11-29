"""Tool-call arguments as the text the checks read, and a rewrite going back.

A mapping is checked as its JSON text. A string that parses as JSON is checked
as that value written out again with ``ensure_ascii=False``, so a ``\\u``
escape reaches the checks as the character it stands for. Any other string is
checked as it is. ``encode_rewrite`` turns a rewritten text back into the form
the arguments came in, or refuses one that no longer parses.

Arguments that nest deeper than ``MAX_LEVELS``, as a mapping or as a string,
are refused before they are parsed or written out, a string whether or not it
is JSON. Without that bound the answer was the interpreter's and the stack's:
Python 3.14 reads 100,000 levels that 3.13 refuses, and 3.12 and 3.13 end the
process at a few thousand levels in a thread with a small stack, such as a
default thread on Alpine Linux, where they should refuse.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, Literal

from jamjet_guardrails._messages import MAX_LEVELS

Form = Literal["raw", "json", "mapping"]


@dataclass(frozen=True, slots=True)
class Refusal:
    reason: str


@dataclass(frozen=True, slots=True)
class Arguments:
    """Tool-call arguments as the text the checks read.

    ``form`` says how a rewrite goes back: ``raw`` (a string that is not JSON,
    returned as rewritten), ``json`` (a JSON string, rewritten as JSON text),
    ``mapping`` (a mapping, rewritten text parsed back into a ``dict``).
    """

    text: str
    form: Form


class _RepeatedKey(Exception):
    pass


def _refuse_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # JSON keeps the last of two equal keys and a tool's parser may keep the
    # first, so the value the checks read would not be the one the tool runs on.
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise _RepeatedKey
    return dict(pairs)


_NOT_JSON = object()


_TOO_DEEP = "arguments nest too deeply to read"

# A JSON string from its opening quote to its closing one, or to the end of the
# text when it has none, so no quote is read twice. The two parts of the loop
# cannot match the same character, so it cannot backtrack. `.` takes a newline,
# which `strict=False` reads inside a string.
_STRING = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"?', re.DOTALL)
_BRACKET = re.compile(r"[\[\]{}]")
_STEP = {"[": 1, "{": 1, "]": -1, "}": -1}


def _text_nests_too_deeply(text: str) -> bool:
    """True if the brackets outside strings open more than ``MAX_LEVELS`` at once.

    On the part of a text that is JSON this is the depth the parser reaches, and
    on the rest it is an upper bound, which is what refusing needs. The running
    depth is summed by ``accumulate``, so no line of Python runs per bracket.
    """
    brackets = _BRACKET.findall(_STRING.sub("", text))
    return max(accumulate(map(_STEP.__getitem__, brackets)), default=0) > MAX_LEVELS


def _nests_too_deeply(value: object) -> bool:
    """True if containers hold containers more than ``MAX_LEVELS`` deep, short of a cycle.

    A cycle is not followed round, and is left for ``_dump`` to name. Sharing is
    refused before this runs, so the walk is over a tree.
    """
    open_: set[int] = set()
    pending: list[tuple[object, int]] = [(value, 1)]
    while pending:
        node, level = pending.pop()
        if level == 0:
            open_.discard(id(node))
            continue
        if isinstance(node, Mapping):
            children = list(node.values())
        elif isinstance(node, (list, tuple)):
            children = list(node)
        else:
            continue
        if level > MAX_LEVELS:
            return True
        if id(node) in open_:
            continue
        open_.add(id(node))
        pending.append((node, 0))
        pending.extend((child, level + 1) for child in children)
    return False


def _parse(text: str) -> object:
    """The JSON value of ``text``, ``_NOT_JSON`` for a syntax error, or a ``Refusal``."""
    if _text_nests_too_deeply(text):
        return Refusal(_TOO_DEEP)
    try:
        # `strict=False` reads a literal newline or tab inside a string, which a
        # model can write. Strict, that is a syntax error, and the raw string
        # would be checked with every escape in it undone.
        return json.loads(text, object_pairs_hook=_refuse_repeated_keys, strict=False)
    except _RepeatedKey:
        return Refusal("arguments name one key twice")
    except json.JSONDecodeError:
        return _NOT_JSON
    except RecursionError:
        # Not reached under the bound above, and kept in case it is.
        return Refusal(_TOO_DEEP)
    except ValueError:
        # Not a syntax error: an integer too long to convert, for one. Checking
        # the raw string instead would leave every escape in it undone.
        return Refusal("arguments hold a value JSON cannot read")


def _as_dict(value: object) -> object:
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError


def _dump(value: object) -> str | Refusal:
    try:
        # `ensure_ascii=False`: a hidden character reaches the checks as itself,
        # not as a `\u` escape no check reads.
        return json.dumps(value, ensure_ascii=False, default=_as_dict)
    except Exception:  # noqa: BLE001 - any failure to serialise is a refusal
        return Refusal("arguments are not JSON-safe")


def _shares(value: object) -> bool:
    """True if a container that holds a container is reached twice, other than around a cycle.

    JSON cannot say that two places hold one object, and writing it out
    repeats the object at every place, which doubles at every level of a
    DAG. An empty container holds nothing to repeat, and ``()`` is one object
    in Python wherever it appears. A container that holds no containers, such
    as one list of recipients under both ``to`` and ``cc``, is written out
    once per place it is reached from and doubles nothing, so reaching it
    again is not sharing; the walk goes no further into it. A cycle is left
    for ``_dump`` to name.
    """
    seen: set[int] = set()
    open_: set[int] = set()
    pending: list[tuple[object, bool]] = [(value, False)]
    while pending:
        node, leaving = pending.pop()
        if leaving:
            open_.discard(id(node))
            continue
        if isinstance(node, Mapping):
            children = list(node.values())
        elif isinstance(node, (list, tuple)):
            children = list(node)
        else:
            continue
        if not children:
            continue
        if id(node) in open_:
            return False
        if id(node) in seen:
            if any(isinstance(child, (Mapping, list, tuple)) for child in children):
                return True
            continue
        seen.add(id(node))
        open_.add(id(node))
        pending.append((node, True))
        pending.extend((child, False) for child in children)
    return False


def decode_arguments(arguments: object) -> Arguments | Refusal:
    """The text to check for a ``str`` or ``Mapping`` of tool-call arguments."""
    if not isinstance(arguments, str):
        try:
            shared = _shares(arguments)
        except Exception:  # noqa: BLE001 - a mapping that cannot be read is not JSON
            return Refusal("arguments are not JSON-safe")
        if shared:
            return Refusal("arguments share an object")
        try:
            too_deep = _nests_too_deeply(arguments)
        except Exception:  # noqa: BLE001 - as for `_shares`
            return Refusal("arguments are not JSON-safe")
        if too_deep:
            return Refusal(_TOO_DEEP)
    if isinstance(arguments, str):
        value = _parse(arguments)
        if value is _NOT_JSON:
            return Arguments(arguments, "raw")
        if isinstance(value, Refusal):
            return value
        text = _dump(value)
        return text if isinstance(text, Refusal) else Arguments(text, "json")
    text = _dump(arguments)
    return text if isinstance(text, Refusal) else Arguments(text, "mapping")


def encode_rewrite(form: Form, text: str) -> object:
    """The rewritten arguments in their original form, or a ``Refusal``.

    ``raw`` and ``json`` give the text; ``mapping`` gives the ``dict`` parsed
    here, which a caller returns as it is rather than parsing again.
    """
    if form == "raw":
        return text
    value = _parse(text)
    if value is _NOT_JSON or isinstance(value, Refusal):
        return Refusal("redacted arguments no longer parse as JSON")
    if form == "json":
        return text
    if not isinstance(value, dict):
        return Refusal("redacted arguments no longer parse as a JSON object")
    return value
