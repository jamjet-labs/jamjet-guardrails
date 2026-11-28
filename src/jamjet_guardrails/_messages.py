"""Where the text is in a list of chat messages, and how a rewrite goes back.

``walk`` copies the messages once and walks the copy, so what ``Guard`` checks
is exactly what it returns, and nothing it writes can reach the caller's
objects. Every position the walk reaches ends in exactly one of three lists:

- ``positions``: text to check, with the slot and origin to check it under and
  the place in the copy a rewrite is written to;
- ``skipped``: seen, not text, passed through unchecked on purpose (an image,
  a file, a system message when system messages are not checked);
- ``refused``: a shape the walk cannot read, which denies the whole call.

Both vendor shapes are read. OpenAI: ``content`` as a string or a list of
parts, ``tool_calls[*].function.arguments``, the legacy ``function_call``.
Anthropic: ``text`` parts, ``tool_use`` parts (their ``input``), and
``tool_result`` parts (their ``content``, a string or a list of parts).

No reason this module writes quotes content. A role or a part type is named
only when it is a short plain identifier; anything else is described by its
Python type.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from jamjet_guardrails.chain import _TYPE_NAME
from jamjet_guardrails.types import Origin

Slot = Literal["input", "output", "tool_call"]
Form = Literal["raw", "json", "mapping"]
# (index, part, role, reason): the four fields of a skipped or refused entry.
Note = tuple[int | None, int | None, str | None, str]

_PLAIN = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,39}")
_ORIGIN_OF: Mapping[str, Origin] = {
    "user": "user",
    "tool": "tool",
    "function": "tool",
    "assistant": "model",
    "system": "user",
    "developer": "user",
}
_SYSTEM = ("system", "developer")
_TEXT_TYPES = ("text", "input_text", "output_text")


def plain(value: object) -> str | None:
    """``value`` when it is safe to write into a record: a short plain identifier."""
    if type(value) is str and _PLAIN.fullmatch(value):
        return value
    return None


def type_name(value: object) -> str:
    """The type of ``value``, read without running its code, or ``object``."""
    return plain(_TYPE_NAME(type(value))) or "object"


@dataclass(frozen=True, slots=True)
class Refusal:
    reason: str


# --- tool-call arguments ----------------------------------------------------------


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


def _parse(text: str) -> object:
    """The JSON value of ``text``, ``_NOT_JSON`` for a syntax error, or a ``Refusal``."""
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
        return Refusal("arguments nest too deeply to read")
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


def decode_arguments(arguments: object) -> Arguments | Refusal:
    """The text to check for a ``str`` or ``Mapping`` of tool-call arguments."""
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
    """The rewritten arguments in their original form, or a ``Refusal``."""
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


# --- the copy ---------------------------------------------------------------------

_IMMUTABLE = (str, int, float, bool, type(None))


def owned(value: object, memo: dict[int, Any]) -> Any:
    """A deep copy in which every mapping is a ``dict`` and every list or tuple a ``list``.

    So every place a rewrite is written to can take it. ``memo`` is shared
    with ``copy.deepcopy`` for everything else, so an object reached twice is
    copied once and a cycle is copied as a cycle.
    """
    if type(value) in _IMMUTABLE:
        return value
    found = memo.get(id(value))
    if found is not None:
        return found
    if isinstance(value, Mapping):
        as_dict: dict[Any, Any] = {}
        memo[id(value)] = as_dict
        for key, item in value.items():
            as_dict[key] = owned(item, memo)
        return as_dict
    if isinstance(value, (list, tuple)):
        as_list: list[Any] = []
        memo[id(value)] = as_list
        as_list.extend(owned(item, memo) for item in value)
        return as_list
    return copy.deepcopy(value, memo)


# --- the walk ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Position:
    """One text to check, and where in the copy its rewrite goes."""

    index: int
    part: int | None
    role: str
    slot: Slot
    origin: Origin
    holder: Any
    key: Any
    arguments: bool


@dataclass(slots=True)
class Walk:
    messages: list[Any] = field(default_factory=list)
    positions: list[Position] = field(default_factory=list)
    skipped: list[Note] = field(default_factory=list)
    refused: list[Note] = field(default_factory=list)


def walk(messages: object, *, check_system: bool) -> Walk:
    """Copy ``messages`` once and find every text in the copy.

    Raises ``TypeError`` for anything that is not a sequence of messages: a
    single message passed by mistake must not be walked key by key.
    """
    if isinstance(messages, (str, bytes, bytearray, Mapping)) or not isinstance(messages, Sequence):
        raise TypeError(f"messages must be a list of messages, not a {type_name(messages)}")
    found = Walk()
    memo: dict[int, Any] = {}
    for index, given in enumerate(messages):
        if not isinstance(given, Mapping):
            found.refused.append((index, None, None, f"not a mapping, a {type_name(given)}"))
            found.messages.append(None)
            continue
        try:
            message = owned(given, memo)
        except Exception as exc:  # noqa: BLE001 - a message that cannot be read is refused
            reason = f"could not be read: {type_name(exc)} raised"
            found.refused.append((index, None, None, reason))
            found.messages.append(None)
            continue
        found.messages.append(message)
        _Message(found, index, message, check_system).walk()
    return found


class _Message:
    def __init__(self, found: Walk, index: int, message: dict[Any, Any], check_system: bool):
        self.found = found
        self.index = index
        self.message = message
        self.check_system = check_system
        self.role = ""
        self.origin: Origin = "user"
        self.checked = True

    def walk(self) -> None:
        given = self.message.get("role")
        role = plain(given)
        if role is None or role not in _ORIGIN_OF:
            if given is None:
                reason = "no role"
            elif role is not None:
                reason = f"unknown role {role!r}"
            elif type(given) is str:
                reason = "unknown role, a str that is not a short plain identifier"
            else:
                reason = f"unknown role, a {type_name(given)}"
            self.found.refused.append((self.index, None, role, reason))
            return
        self.role = role
        self.origin = _ORIGIN_OF[role]
        self.checked = role not in _SYSTEM or self.check_system
        self._content()
        self._tool_calls()
        function_call = self.message.get("function_call")
        if function_call is None:
            return
        if not isinstance(function_call, dict):
            self._refuse(None, f"function_call is a {type_name(function_call)}")
            return
        self._arguments(None, function_call, "arguments", "arguments are")

    def _refuse(self, part: int | None, reason: str) -> None:
        self.found.refused.append((self.index, part, self.role, reason))

    def _skip(self, part: int | None, reason: str) -> None:
        self.found.skipped.append((self.index, part, self.role, reason))

    def _text(
        self,
        part: int | None,
        holder: Any,
        key: Any,
        origin: Origin | None = None,
        slot: Slot = "input",
        arguments: bool = False,
    ) -> None:
        if not self.checked:
            self._skip(part, "system")
            return
        self.found.positions.append(
            Position(
                index=self.index,
                part=part,
                role=self.role,
                slot=slot,
                origin=origin or self.origin,
                holder=holder,
                key=key,
                arguments=arguments,
            )
        )

    def _content(self) -> None:
        content = self.message.get("content")
        if content is None:
            return
        if type(content) is str:
            self._text(None, self.message, "content")
        elif type(content) is list:
            for part, value in enumerate(content):
                self._part(part, content, part, value, self.origin, nested=False)
        else:
            self._refuse(None, f"content is a {type_name(content)}")

    def _part(
        self, part: int, holder: Any, key: Any, value: object, origin: Origin, nested: bool
    ) -> None:
        if type(value) is str:
            self._text(part, holder, key, origin)
            return
        if not isinstance(value, dict):
            self._refuse(part, f"part is a {type_name(value)}")
            return
        given = value.get("type")
        kind = plain(given)
        if kind in ("tool_result", "tool_use"):
            if nested:
                self._refuse(part, f"{kind} inside a tool_result")
                return
            if kind == "tool_result":
                self._tool_result(part, value)
            else:
                self._arguments(part, value, "input", "tool_use input is")
            # Its own `text`, if it carries one, is text like any other part's.
            self._carried_text(part, value, origin, kind)
            return
        if self._carried_text(part, value, origin, kind):
            return
        if kind is not None:
            self._skip(part, kind)
        else:
            self._skip(
                part, "part of an unnamed type" if isinstance(given, str) else "untyped part"
            )

    def _carried_text(
        self, part: int, value: dict[Any, Any], origin: Origin, kind: str | None
    ) -> bool:
        """Check a part's ``text``, whatever its type. False if it carries none."""
        text = value.get("text")
        if type(text) is str:
            # Any type, listed or not: a part does not get a pass for text it carries.
            self._text(part, value, "text", origin)
        elif kind in _TEXT_TYPES or isinstance(text, str):
            self._refuse(part, f"text part whose text is a {type_name(text)}")
        else:
            return False
        return True

    def _tool_result(self, part: int, value: dict[Any, Any]) -> None:
        content = value.get("content")
        if content is None:
            return
        if type(content) is str:
            self._text(part, value, "content", "tool")
        elif type(content) is list:
            # Placed by the tool result's own index: an inner index would
            # collide with the message's own parts.
            for inner, each in enumerate(content):
                self._part(part, content, inner, each, "tool", nested=True)
        else:
            self._refuse(part, f"tool_result content is a {type_name(content)}")

    def _tool_calls(self) -> None:
        calls = self.message.get("tool_calls")
        if calls is None:
            return
        if type(calls) is not list:
            self._refuse(None, f"tool_calls is a {type_name(calls)}")
            return
        for number, call in enumerate(calls):
            if not isinstance(call, dict):
                self._refuse(number, f"tool call is a {type_name(call)}")
                continue
            function = call.get("function")
            if function is None:
                # A `custom` tool call, for one, carries free text elsewhere.
                self._refuse(number, "tool call has no function")
            elif not isinstance(function, dict):
                self._refuse(number, f"function is a {type_name(function)}")
            else:
                self._arguments(number, function, "arguments", "arguments are")

    def _arguments(self, part: int | None, holder: dict[Any, Any], key: str, what: str) -> None:
        value = holder.get(key)
        if value is None:
            return
        if type(value) is str or isinstance(value, dict):
            self._text(part, holder, key, "model", "tool_call", arguments=True)
        else:
            self._refuse(part, f"{what} a {type_name(value)}")
