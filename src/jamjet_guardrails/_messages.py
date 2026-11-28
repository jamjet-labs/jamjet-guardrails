"""Where the text is in a list of chat messages, and how a rewrite goes back.

``walk`` copies the messages once and walks the copy, so what ``Guard`` checks
is exactly what it returns, and nothing it writes can reach the caller's
objects. Every position the walk reaches ends in exactly one of three lists:

- ``positions``: text to check, with the slot and origin to check it under and
  the place in the copy a rewrite is written to;
- ``skipped``: seen and passed through unchecked on purpose: a media part, and
  every text of a system message when system messages are not checked;
- ``refused``: a shape the walk cannot read, which denies the whole call.

Every key of every mapping is one of three kinds, and there is no fourth:

1. A known text carrier, read with its own slot and origin. OpenAI chat
   ``content``, ``tool_calls`` and ``function_call``, ``refusal`` and
   ``reasoning_content``; Responses ``function_call``, ``function_call_output``
   and ``reasoning`` items; Anthropic ``text``, ``thinking``, ``refusal``,
   ``tool_use``, ``tool_result`` and ``document`` parts, and citations.
2. A key on the opaque table: ``OPAQUE_KEYS`` anywhere, and ``MEDIA_KEYS``
   inside a part or source of a ``MEDIA_TYPES`` type. Never text, not checked,
   no entry. A ``None``, ``bool``, ``int`` or ``float`` is opaque under any key.
3. Anything else. Every string under it, through mappings and lists, is checked
   as text: under a message, with that role's origin; under ``arguments`` or
   ``input`` of a tool call, in the ``tool_call`` slot; under a role-less item
   or a result-like part, with origin ``tool``. A shape this module has never
   seen is checked, not skipped and not refused.

A ``name`` (of a message or a tool) and a mapping key are not text when they
are a plain identifier; any other is checked where it stands. A key's
redaction cannot be written back, so it is refused.

What is refused: a message that is not a mapping, a role-less item with no
usable type, an unknown role, a known carrier holding a type it cannot hold,
a value that is not JSON-like where text may sit, nesting deeper than 64
levels, and a cycle. A shared object is walked once per slot and origin, so a
walk is linear in the size of the copy.

No reason this module writes quotes content. A role or a part type is named
only when it is a short plain identifier; anything else is described by its
Python type. A ``field`` path is built from the keys and indices the walker
chose, a key appearing as itself only when it is path-safe and as ``?<n>``,
its position in its mapping, otherwise.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

from jamjet_guardrails.chain import _TYPE_NAME
from jamjet_guardrails.types import Origin

Slot = Literal["input", "output", "tool_call"]
# How a position's text is read: as text, as tool-call arguments to decode, or
# as a mapping key (checked, but a rewrite cannot be written back).
Kind = Literal["text", "arguments", "key"]
# (index, part, role, reason, field): the five fields of a skipped or refused entry.
Note = tuple[int | None, int | None, str | None, str, str | None]

# --- what is not text -------------------------------------------------------------
#
# The one table. A key added here is never checked anywhere, so
# tests/test_guard_messages.py pins these four entries exactly.

#: Keys whose value is never text, wherever they sit.
OPAQUE_KEYS = frozenset(
    {
        "role",
        "type",
        "id",
        "tool_call_id",
        "call_id",
        "tool_use_id",
        "status",
        "index",
        "signature",
        "encrypted_content",
        "cache_control",
        "is_error",
        "phase",
    }
)
#: Keys holding a media payload: opaque inside a part or source of a media type.
MEDIA_KEYS = frozenset({"data", "url", "file_id", "media_type", "detail", "format"})
#: Part and source types that hold an image, audio, video or a file.
MEDIA_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "audio",
        "input_audio",
        "video",
        "video_url",
        "input_video",
        "file",
        "input_file",
    }
)
#: Known parts whose payload key is opaque, listed in ``skipped`` with the type.
#: Encrypted thinking, opaque like a ``signature``; kept as it was walked before.
OPAQUE_PARTS: Mapping[str, str] = {"redacted_thinking": "data"}

MAX_LEVELS = 64

_PLAIN = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,39}")
# A tool name, a message name or a key that is a plain identifier is not text.
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
# A key a `field` path names as itself. Narrower than an identifier: a `.`,
# `:` or `/` in a key would make two paths read alike.
_PATH_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,63}")
_ORIGIN_OF: Mapping[str, Origin] = {
    "user": "user",
    "tool": "tool",
    "function": "tool",
    "assistant": "model",
    "system": "user",
    "developer": "user",
}
_SYSTEM = ("system", "developer")
_TEXT_TYPES = ("text", "input_text", "output_text", "summary_text", "reasoning_text")
# Document sources a check cannot read as text.
_OPAQUE_SOURCES = ("base64", "url", "file")
# A part or item type ending so is a tool's result, read with origin `tool`
# (`search_result`, `web_search_tool_result`, `custom_tool_call_output`), or a
# tool call, whose `arguments`, `input` and `name` are the call's
# (`custom_tool_call`, `mcp_call`, `server_tool_use`, `mcp_tool_use`).
_RESULT_SUFFIXES = ("_result", "_output")
_CALL_SUFFIXES = ("_call", "_tool_use")
_CALL_KEYS = ("arguments", "input")
_TOO_DEEP = f"nests deeper than {MAX_LEVELS} levels"


def plain(value: object) -> str | None:
    """``value`` when it is safe to write into a record: a short plain identifier."""
    if type(value) is str and _PLAIN.fullmatch(value):
        return value
    return None


def is_identifier(value: object) -> bool:
    """True for a name or key that is a plain identifier, which is not text."""
    return type(value) is str and _IDENTIFIER.fullmatch(value) is not None


def type_name(value: object) -> str:
    """The type of ``value``, read without running its code, or ``object``."""
    return plain(_TYPE_NAME(type(value))) or "object"


# --- the copy ---------------------------------------------------------------------

_IMMUTABLE = (str, int, float, bool, type(None))


class _Unreadable(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Copy:
    """Deep copies in which every mapping is a ``dict`` and every list or tuple a ``list``.

    So every place a rewrite is written to can take it. A ``str`` subclass
    (an SDK enum, for one) becomes the plain ``str`` it holds, read with
    ``str.__str__`` and not ``str()``: ``str()`` of a str-mixin ``Enum`` is
    ``"Role.USER"``, while what it sends is ``"user"``. So the walk reads
    only exact strings, and what it checked is what it returns.

    One ``_Copy`` serves a whole call. An object reached twice is copied once,
    and the memo keeps every original alive, as ``copy.deepcopy`` does: a
    mapping that builds its values fresh on each read would otherwise free
    them, and a later value reusing the id would be given an earlier copy. A
    cycle, or nesting deeper than ``MAX_LEVELS`` counted through objects
    already copied, is refused, so the walk and any later copy of the copy
    recurse at most that far.
    """

    def __init__(self) -> None:
        self.memo: dict[int, Any] = {}
        self.levels: dict[int, int] = {}
        self.open: set[int] = set()

    def __call__(self, value: object) -> Any:
        try:
            return self._copy(value, 0)[0]
        finally:
            self.open.clear()

    def _copy(self, value: object, level: int) -> tuple[Any, int]:
        """The copy, and how many levels of containers it holds at and below it."""
        if isinstance(value, str):
            return str.__str__(value), 0
        if type(value) in _IMMUTABLE:
            return value, 0
        key = id(value)
        if key in self.open:
            raise _Unreadable("holds a cycle")
        if key in self.memo:
            found = self.memo[key]
            below = self.levels.get(id(found), 0)
            if level + below - 1 > MAX_LEVELS:
                raise _Unreadable(_TOO_DEEP)
            return found, below
        if isinstance(value, Mapping):
            if level > MAX_LEVELS:
                raise _Unreadable(_TOO_DEEP)
            as_dict: dict[Any, Any] = {}
            self._start(value, as_dict)
            below = 0
            for name, item in value.items():
                copied, levels = self._copy(item, level + 1)
                as_dict[str.__str__(name) if isinstance(name, str) else name] = copied
                below = max(below, levels)
            return as_dict, self._finish(value, as_dict, below)
        if isinstance(value, (list, tuple)):
            if level > MAX_LEVELS:
                raise _Unreadable(_TOO_DEEP)
            as_list: list[Any] = []
            self._start(value, as_list)
            below = 0
            for item in value:
                copied, levels = self._copy(item, level + 1)
                as_list.append(copied)
                below = max(below, levels)
            return as_list, self._finish(value, as_list, below)
        return copy.deepcopy(value, self.memo), 0

    def _start(self, value: object, copied: object) -> None:
        self.memo[id(value)] = copied
        self.memo.setdefault(id(self.memo), []).append(value)
        self.open.add(id(value))

    def _finish(self, value: object, copied: object, below: int) -> int:
        self.open.discard(id(value))
        self.levels[id(copied)] = below + 1
        return below + 1


def fresh(messages: Sequence[Any]) -> list[Any]:
    """New containers over the same leaves, sharing kept, for ``Guard.messages``.

    The copy ``walk`` made has no cycle and is at most ``MAX_LEVELS`` deep, so
    this recurses at most that far and cannot fail.
    """
    memo: dict[int, Any] = {}

    def again(value: Any) -> Any:
        if type(value) is dict:
            if id(value) not in memo:
                copied: dict[Any, Any] = {}
                memo[id(value)] = copied
                for key, item in value.items():
                    copied[key] = again(item)
            return memo[id(value)]
        if type(value) is list:
            if id(value) not in memo:
                listed: list[Any] = []
                memo[id(value)] = listed
                listed.extend(again(item) for item in value)
            return memo[id(value)]
        return value

    return [again(message) for message in messages]


# --- the walk ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Position:
    """One text to check, and where in the copy its rewrite goes."""

    index: int
    part: int | None
    role: str | None
    field: str
    slot: Slot
    origin: Origin
    holder: Any
    key: Any
    kind: Kind


@dataclass(slots=True)
class Walk:
    messages: list[Any] = field(default_factory=list)
    positions: list[Position] = field(default_factory=list)
    skipped: list[Note] = field(default_factory=list)
    refused: list[Note] = field(default_factory=list)


def _unreadable(exc: BaseException) -> str:
    return f"could not be read: {type_name(exc)} raised"


def walk(messages: object, *, check_system: bool) -> Walk:
    """Copy ``messages`` once and find every text in the copy.

    Raises ``TypeError`` for anything that is not a sequence of messages: a
    single message passed by mistake must not be walked key by key. Any other
    exception, from a caller's object or from this module, becomes a refused
    entry naming only its type.
    """
    if isinstance(messages, (str, bytes, bytearray, Mapping)) or not isinstance(messages, Sequence):
        raise TypeError(f"messages must be a list of messages, not a {type_name(messages)}")
    found = Walk()
    try:
        given_messages = list(messages)
    except Exception as exc:  # noqa: BLE001 - a sequence that cannot be read is refused
        found.refused.append((None, None, None, _unreadable(exc), None))
        return found
    copier = _Copy()
    walker = _Walker(found, check_system)
    for index, given in enumerate(given_messages):
        if not isinstance(given, Mapping):
            found.refused.append((index, None, None, f"not a mapping, a {type_name(given)}", None))
            found.messages.append(None)
            continue
        try:
            message = copier(given)
        except _Unreadable as exc:
            found.refused.append((index, None, None, exc.reason, None))
            found.messages.append(None)
            continue
        except Exception as exc:  # noqa: BLE001 - a message that cannot be read is refused
            found.refused.append((index, None, None, _unreadable(exc), None))
            found.messages.append(None)
            continue
        found.messages.append(message)
        try:
            walker.message(index, message)
        except Exception as exc:  # noqa: BLE001 - no walker failure may escape as an error
            found.refused.append((index, None, None, _unreadable(exc), None))
    return found


class _Ctx(NamedTuple):
    """How the text under a position is checked, inherited down the tree."""

    slot: Slot
    origin: Origin
    # False inside a system message when system messages are not checked.
    checked: bool
    # Inside a media part or source, where `MEDIA_KEYS` are opaque.
    media: bool
    # Inside a tool call, where `arguments` and `input` are its arguments.
    call: bool
    # Inside a tool_result, function_call_output, reasoning item or document,
    # where a tool_use or tool_result part is refused.
    inside: str | None


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _step(path: str, key: object, ordinal: int) -> str:
    """The path of ``key``, named as itself only when it is path-safe."""
    name = key if type(key) is str and _PATH_KEY.fullmatch(key) else f"?{ordinal}"
    return _join(path, name)


def _tool(ctx: _Ctx) -> _Ctx:
    return ctx._replace(slot="tool_call", origin="model")


# The keys each handler reads itself; `_sweep` reads every other key.
_MESSAGE = frozenset({"content", "tool_calls", "function_call", "refusal", "reasoning_content"})
_CITED_KEYS = ("citations", "annotations")
_CITED = frozenset(_CITED_KEYS)
_ARGUMENTS = frozenset({"arguments"})
_NONE: frozenset[str] = frozenset()


class _Walker:
    def __init__(self, found: Walk, check_system: bool) -> None:
        self.found = found
        self.check_system = check_system
        # (id of a container in the copy, context): the copy keeps the ids alive.
        self.seen: set[tuple[int, _Ctx]] = set()
        # Ids of the messages walked as messages. Kept apart from `seen`: a
        # message also reached as a value inside another was read there by
        # the generic rule, where `tool_calls` is not a call, so that visit
        # must not stand in for reading it as a message.
        self.walked: set[int] = set()
        self.index = 0
        self.role: str | None = None

    # --- messages and items ---------------------------------------------------

    def message(self, index: int, message: dict[Any, Any]) -> None:
        if id(message) in self.walked:
            return
        self.walked.add(id(message))
        self.index = index
        self.role = None
        given = message.get("role")
        if given is None:
            self._item(message)
            return
        role = plain(given)
        if role is None or role not in _ORIGIN_OF:
            if role is not None:
                reason = f"unknown role {role!r}"
            elif type(given) is str:
                reason = "unknown role, a str that is not a short plain identifier"
            else:
                reason = f"unknown role, a {type_name(given)}"
            self.found.refused.append((index, None, role, reason, None))
            return
        self.role = role
        checked = role not in _SYSTEM or self.check_system
        ctx = _Ctx("input", _ORIGIN_OF[role], checked, False, False, None)
        self._text_or_parts(None, "content", message, "content", ctx, "content")
        self._tool_calls(message, ctx)
        model = ctx._replace(origin="model")
        for key in ("refusal", "reasoning_content"):
            self._optional(None, key, message, key, model, key)
        function_call = message.get("function_call")
        if type(function_call) is dict:
            self._function(None, "function_call", function_call, ctx._replace(call=True))
        elif function_call is not None:
            self._refuse(None, f"function_call is a {type_name(function_call)}", "function_call")
        self._sweep(None, "", message, ctx, _MESSAGE)

    def _item(self, item: dict[Any, Any]) -> None:
        """A Responses API or Agents SDK item: a ``type`` and no ``role``."""
        kind = plain(item.get("type"))
        if kind is None or kind == "message":
            self._refuse(None, "no role", None)
            return
        ctx = _Ctx("input", "tool", True, False, False, None)
        if kind == "function_call":
            ctx = ctx._replace(call=True)
            self._arguments(None, "arguments", item, "arguments", ctx, "arguments are")
            self._sweep(None, "", item, ctx, _ARGUMENTS)
        elif kind == "function_call_output":
            output = ctx._replace(inside=kind)
            self._text_or_parts(None, "output", item, "output", output, "output")
            self._sweep(None, "", item, ctx, frozenset({"output"}))
        elif kind == "reasoning":
            self._reasoning(item, ctx._replace(origin="model", inside=kind))
            self._sweep(None, "", item, ctx, frozenset({"summary", "content"}))
        else:
            self._dict(None, "", item, ctx, entered=True)

    def _reasoning(self, item: dict[Any, Any], ctx: _Ctx) -> None:
        for key in ("summary", "content"):
            parts = item.get(key)
            if parts is None:
                continue
            if type(parts) is not list:
                self._refuse(None, f"reasoning {key} is a {type_name(parts)}", key)
            elif self._enter(parts, ctx):
                for part, value in enumerate(parts):
                    self._part(part, f"{key}[{part}]", parts, part, value, ctx)

    # --- parts --------------------------------------------------------------------

    def _text_or_parts(
        self, part: int | None, where: str, holder: Any, key: str, ctx: _Ctx, what: str
    ) -> None:
        """``holder[key]`` as a string, a list of parts or one part; nothing if absent.

        With ``part`` given, every inner part is placed at that index: an
        inner index would collide with the message's own parts.
        """
        value = holder.get(key)
        if value is None:
            return
        if type(value) is str:
            self._text(part, where, holder, key, ctx)
        elif type(value) is list:
            if self._enter(value, ctx):
                for inner, each in enumerate(value):
                    at = inner if part is None else part
                    self._part(at, f"{where}[{inner}]", value, inner, each, ctx)
        elif type(value) is dict:
            self._dict(part, where, value, ctx)
        else:
            self._refuse(part, f"{what} is a {type_name(value)}", where)

    def _part(
        self, part: int | None, where: str, holder: Any, key: Any, value: object, ctx: _Ctx
    ) -> None:
        if type(value) is str:
            self._text(part, where, holder, key, ctx)
        elif type(value) is dict:
            self._dict(part, where, value, ctx)
        else:
            self._refuse(part, f"part is a {type_name(value)}", where)

    def _dict(
        self, part: int | None, where: str, value: dict[Any, Any], ctx: _Ctx, entered: bool = False
    ) -> None:
        """A part, an item, or any mapping reached generically: its known keys, then the rest.

        ``entered`` is True for a role-less item, which ``message`` has already
        marked as walked.
        """
        if not entered and not self._enter(value, ctx):
            return
        kind = plain(value.get("type"))
        if kind in MEDIA_TYPES and not ctx.media:
            # Listed once, at the part: its source is part of the same media.
            self._skip(part, kind, where)
            ctx = ctx._replace(media=True)
        if kind in ("tool_result", "tool_use") and ctx.inside is not None:
            self._refuse(part, f"{kind} inside a {ctx.inside}", where)
            return
        claimed: frozenset[str] = _NONE
        if kind == "tool_result":
            inner = ctx._replace(origin="tool", inside=kind)
            content = _join(where, "content")
            self._text_or_parts(part, content, value, "content", inner, "tool_result content")
            claimed = frozenset({"content"})
        elif kind == "tool_use":
            ctx = ctx._replace(call=True)
            self._arguments(part, _join(where, "input"), value, "input", ctx, "tool_use input is")
            claimed = frozenset({"input"})
        elif kind in _TEXT_TYPES:
            self._required(part, _join(where, "text"), value, "text", ctx, "text part whose text")
            claimed = frozenset({"text"})
        elif kind in ("refusal", "thinking"):
            model = ctx._replace(origin="model")
            self._required(
                part, _join(where, kind), value, kind, model, f"{kind} part whose {kind}"
            )
            claimed = frozenset({kind})
        elif kind is not None and kind in OPAQUE_PARTS:
            self._skip(part, kind, where)
            claimed = frozenset({OPAQUE_PARTS[kind]})
        elif kind == "document":
            self._document(part, where, value, ctx)
            claimed = frozenset({"source", "title", "context"})
        elif kind is not None:
            if kind.endswith(_RESULT_SUFFIXES):
                ctx = ctx._replace(origin="tool")
            if kind.endswith(_CALL_SUFFIXES):
                ctx = ctx._replace(call=True)
        self._citations(part, where, value, ctx)
        self._sweep(part, where, value, ctx, claimed | _CITED)

    def _document(self, part: int | None, where: str, value: dict[Any, Any], ctx: _Ctx) -> None:
        retrieved = ctx._replace(origin="retrieved")
        for key in ("title", "context"):
            self._optional(part, _join(where, key), value, key, retrieved, f"document {key}")
        at = _join(where, "source")
        source = value.get("source")
        if type(source) is not dict:
            self._refuse(part, f"document source is a {type_name(source)}", at)
            return
        kind = plain(source.get("type"))
        if kind == "text":
            if self._enter(source, retrieved):
                data = _join(at, "data")
                self._required(part, data, source, "data", retrieved, "text source data")
                self._sweep(part, at, source, retrieved, frozenset({"data"}))
        elif kind == "content":
            if self._enter(source, retrieved):
                content = _join(at, "content")
                if source.get("content") is None:
                    self._refuse(part, "content source content is a NoneType", content)
                else:
                    inner = retrieved._replace(inside="document")
                    what = "content source content"
                    self._text_or_parts(part, content, source, "content", inner, what)
                self._sweep(part, at, source, retrieved, frozenset({"content"}))
        elif kind in _OPAQUE_SOURCES:
            media = retrieved._replace(media=True)
            if self._enter(source, media):
                self._skip(part, f"{kind} document", at)
                self._sweep(part, at, source, media, _NONE)
        else:
            self._dict(part, at, source, retrieved)

    def _citations(self, part: int | None, where: str, value: dict[Any, Any], ctx: _Ctx) -> None:
        """Anthropic ``citations`` and OpenAI ``annotations``: quoted, retrieved text."""
        retrieved = ctx._replace(origin="retrieved")
        for key in _CITED_KEYS:
            found = value.get(key)
            at = _join(where, key)
            if found is None:
                continue
            if type(found) is dict:
                # A document's `{"enabled": true}` setting is all opaque; any
                # string in a mapping here is read like any other.
                self._dict(part, at, found, retrieved)
            elif type(found) is not list:
                self._refuse(part, f"{key} is a {type_name(found)}", at)
            elif self._enter(found, retrieved):
                for number, each in enumerate(found):
                    if type(each) is dict:
                        self._dict(part, f"{at}[{number}]", each, retrieved)
                    else:
                        self._refuse(part, f"citation is a {type_name(each)}", f"{at}[{number}]")

    # --- tool calls ---------------------------------------------------------------

    def _tool_calls(self, message: dict[Any, Any], ctx: _Ctx) -> None:
        calls = message.get("tool_calls")
        if calls is None:
            return
        if type(calls) is not list:
            self._refuse(None, f"tool_calls is a {type_name(calls)}", "tool_calls")
            return
        ctx = ctx._replace(call=True)
        if not self._enter(calls, ctx):
            return
        for number, call in enumerate(calls):
            where = f"tool_calls[{number}]"
            if type(call) is not dict:
                self._refuse(number, f"tool call is a {type_name(call)}", where)
                continue
            if not self._enter(call, ctx):
                continue
            # No `function` (an OpenAI `custom` call, for one) is read like any
            # other shape: its `input` is the call's.
            function = call.get("function")
            if type(function) is dict:
                self._function(number, _join(where, "function"), function, ctx)
            elif function is not None:
                self._refuse(
                    number, f"function is a {type_name(function)}", _join(where, "function")
                )
            self._sweep(number, where, call, ctx, frozenset({"function"}))

    def _function(self, part: int | None, where: str, function: dict[Any, Any], ctx: _Ctx) -> None:
        if self._enter(function, ctx):
            at = _join(where, "arguments")
            self._arguments(part, at, function, "arguments", ctx, "arguments are")
            self._sweep(part, where, function, ctx, _ARGUMENTS)

    def _arguments(
        self, part: int | None, where: str, holder: Any, key: str, ctx: _Ctx, what: str
    ) -> None:
        value = holder.get(key)
        if value is None:
            return
        if type(value) is str or type(value) is dict:
            self._text(part, where, holder, key, _tool(ctx), "arguments")
        else:
            self._refuse(part, f"{what} a {type_name(value)}", where)

    # --- the rest of every mapping ------------------------------------------------

    def _sweep(
        self,
        part: int | None,
        where: str,
        holder: dict[Any, Any],
        ctx: _Ctx,
        claimed: frozenset[str],
    ) -> None:
        """Every key a handler did not read: opaque, or checked generically."""
        for ordinal, (key, value) in enumerate(holder.items()):
            if key in claimed:
                continue
            at = _step(where, key, ordinal)
            if type(key) is str:
                if key in OPAQUE_KEYS or (ctx.media and key in MEDIA_KEYS):
                    continue
                if not is_identifier(key):
                    self._text(part, f"{at}(key)", holder, key, ctx, "key")
            elif not (key is None or isinstance(key, (int, float))):
                self._refuse(part, f"a key is a {type_name(key)}", at)
                continue
            if key == "name" and is_identifier(value):
                continue
            if ctx.call and key == "name":
                self._value(part, at, holder, key, value, _tool(ctx))
            elif ctx.call and key in _CALL_KEYS and (type(value) is str or type(value) is dict):
                self._text(part, at, holder, key, _tool(ctx), "arguments")
            elif ctx.call and key in _CALL_KEYS:
                self._value(part, at, holder, key, value, _tool(ctx))
            else:
                self._value(part, at, holder, key, value, ctx)

    def _value(
        self, part: int | None, where: str, holder: Any, key: Any, value: object, ctx: _Ctx
    ) -> None:
        """Any value under a key no handler reads: every string in it is text."""
        if type(value) is str:
            self._text(part, where, holder, key, ctx)
        elif value is None or isinstance(value, (int, float)):
            return
        elif type(value) is dict:
            self._dict(part, where, value, ctx)
        elif type(value) is list:
            if self._enter(value, ctx):
                for number, each in enumerate(value):
                    self._value(part, f"{where}[{number}]", value, number, each, ctx)
        else:
            self._refuse(part, f"a {type_name(value)} where text may sit", where)

    # --- entries ------------------------------------------------------------------

    def _enter(self, container: object, ctx: _Ctx) -> bool:
        """False if ``container`` was already walked in this context.

        A shared object is checked once per slot and origin, not once overall:
        the policy's lists differ by origin.
        """
        seen = (id(container), ctx)
        if seen in self.seen:
            return False
        self.seen.add(seen)
        return True

    def _refuse(self, part: int | None, reason: str, where: str | None) -> None:
        self.found.refused.append((self.index, part, self.role, reason, where))

    def _skip(self, part: int | None, reason: str, where: str | None) -> None:
        self.found.skipped.append((self.index, part, self.role, reason, where))

    def _text(
        self, part: int | None, where: str, holder: Any, key: Any, ctx: _Ctx, kind: Kind = "text"
    ) -> None:
        if not ctx.checked:
            self._skip(part, "system", where)
            return
        self.found.positions.append(
            Position(
                index=self.index,
                part=part,
                role=self.role,
                field=where,
                slot=ctx.slot,
                origin=ctx.origin,
                holder=holder,
                key=key,
                kind=kind,
            )
        )

    def _optional(
        self, part: int | None, where: str, holder: Any, key: str, ctx: _Ctx, what: str
    ) -> None:
        """Check ``holder[key]`` if it is a string; nothing if it is absent."""
        if holder.get(key) is not None:
            self._required(part, where, holder, key, ctx, what)

    def _required(
        self, part: int | None, where: str, holder: Any, key: str, ctx: _Ctx, what: str
    ) -> None:
        """Check ``holder[key]``, which must be a string."""
        value = holder.get(key)
        if type(value) is str:
            self._text(part, where, holder, key, ctx)
        else:
            self._refuse(part, f"{what} is a {type_name(value)}", where)
