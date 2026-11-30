"""Where the text is in a list of chat messages, and how a rewrite goes back.

``walk`` copies the messages once and walks the copy, so what ``Guard`` checks
is exactly what it returns, and nothing it writes can reach the caller's
objects. Every position the walk reaches ends in exactly one of three lists:

- ``positions``: text to check, with the slot and origin to check it under and
  the place in the copy a rewrite is written to;
- ``skipped``: seen and passed through unchecked on purpose: a media part, and
  every text of a system message when system messages are not checked;
- ``refused``: a shape the walk cannot read, which denies the whole call.

The copy holds only what JSON holds: ``dict``, ``list``, exact ``str``,
``int``, ``float`` and ``bool``, and ``None``. Anything else, under any key, is
refused, as are a number that is not finite, a cycle, and nesting deeper than
64 levels.

Every key of every mapping is one of three kinds, and there is no fourth:

1. A known text carrier, read with its own slot and origin. OpenAI chat
   ``content``, ``tool_calls`` and ``function_call``, ``refusal`` and
   ``reasoning_content``; Responses ``function_call``, ``function_call_output``
   and ``reasoning`` items; Anthropic ``text``, ``thinking``, ``refusal``,
   ``tool_use``, ``tool_result`` and ``document`` parts, and citations.
2. A key on the opaque table, in two tiers. Tier one is never read: a
   signature or encrypted content that is one string (a dict or a list under
   either key is read like case 3), a media payload (``data``, ``url``,
   ``file_id``, ``file_data``, ``file_url``) directly in a media part or one of
   its holders (``source``, ``image_url``, ``input_audio``, ``audio``,
   ``file``, ``video_url``), the string ``image_url`` of an ``input_image``,
   and encrypted thinking in text the model wrote. Tier two,
   labels such as ids, types and statuses, and every string under
   ``cache_control``, is passed over only when the value is identifier-shaped
   or a scalar; any other value is read like case 3.
3. Anything else. Every string under it, through mappings and lists, is checked
   as text: under a message, with that role's origin; under a role-less item
   or a result-like part, with origin ``tool``. A shape this module has never
   seen is checked, not skipped and not refused.

Call text (the arguments, input and name of a tool call) runs in the
``tool_call`` slot only in a message the model wrote: an assistant message or
a role-less call item, and not inside a result there, whose text a tool
wrote. Anywhere else it runs in the input slot, with the origin its position
has, so text a user wrote does not get the tool-call lists by looking like a
call. Text inside a result is tool text, with origin ``tool``: in a result
part, and under a call's own result keys (an ``mcp_call``'s ``output``, a
``file_search_call``'s ``results``), the keys of the call itself only. A
``refusal`` or ``thinking`` part there keeps origin ``model``, and a
``document`` part or a citation there takes origin ``retrieved``. Under those
keys an ``input`` or ``arguments`` mapping is walked like any other mapping,
not read whole as a call's arguments. The same key names deeper in a call,
inside a ``computer_call``'s ``action`` say, are the call's own.

A ``name`` and a mapping key are not text when they are a plain identifier;
any other is checked where it stands. A key's redaction cannot be written
back, so it is refused.

A shared object is walked once per context, so a walk is linear in the size
of the copy; a visit that reads less than the generic rule (a media source, a
settings tree) never stands in for one that reads more.

No reason this module writes quotes content. A role or a part type is named
only when it is a short plain identifier; anything else is described by its
Python type. A ``field`` path is built from the keys and indices the walker
chose, a key appearing as itself only when it is path-safe and as ``?<n>``,
its position in its mapping, otherwise.
"""

from __future__ import annotations

import math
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
# The one table, in two tiers. Every entry reads less text, so
# tests/test_guard_messages.py pins them all exactly.

# Tier one: never read as text.
#: Keys whose value, when it is one string, is never text, wherever they sit. A
#: signature or encrypted reasoning is one string; a dict or a list under one of
#: these keys is not that, and is read like any other value.
OPAQUE_KEYS = frozenset({"signature", "encrypted_content"})
#: Media payload keys: never text directly in a media holder.
MEDIA_KEYS = frozenset({"data", "url", "file_id", "file_data", "file_url"})
#: A media holder is the media part itself, or the mapping under one of these
#: keys of it: Anthropic's `source`, and the key each vendor names for the payload.
MEDIA_HOLDERS = ("source", "image_url", "input_audio", "audio", "file", "video_url")
#: A part type whose payload is a string directly under a holder key: the
#: Responses `input_image`, whose `image_url` is a URL or a `data:` URL.
MEDIA_STRINGS: Mapping[str, str] = {"input_image": "image_url"}
#: Part types that hold an image, audio, video or a file.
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
#: A known part's payload key, never text in a message the model wrote (an
#: assistant message or a reasoning item), where the part is listed as skipped.
OPAQUE_PARTS: Mapping[str, str] = {"redacted_thinking": "data"}

# Tier two: passed over only when identifier-shaped or a scalar.
#: Label keys: their value is text unless it is identifier-shaped or a scalar.
LABEL_KEYS = frozenset(
    {
        "role",
        "type",
        "id",
        "tool_call_id",
        "call_id",
        "tool_use_id",
        "status",
        "phase",
        "index",
        "is_error",
        "media_type",
        "detail",
        "format",
    }
)
#: Settings trees: every string anywhere under them is held to the label rule.
LABEL_TREES = frozenset({"cache_control"})
LABEL_LENGTH = 256

MAX_LEVELS = 64

_PLAIN = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,39}")
# A tool name, a message name or a key that is a plain identifier is not text.
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.:/-]{1,128}")
_LABEL = re.compile(rf"[A-Za-z0-9_.:/-]{{1,{LABEL_LENGTH}}}")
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
# What a call returned, under these keys of the call itself (an `mcp_call`'s
# `output`, a `file_search_call`'s `results`): a tool wrote it. The reply
# side's `RESULT_KEYS`, kept equal by a test, since `integrations._proxy`
# imports this module.
_CALL_RESULT_KEYS = frozenset(
    {"output", "outputs", "result", "results", "error", "logs", "content"}
)
_TOO_DEEP = f"nests deeper than {MAX_LEVELS} levels"
_NOT_FINITE = "holds a number that is not finite"
_NONE_TYPE = type(None)


def plain(value: object) -> str | None:
    """``value`` when it is safe to write into a record: a short plain identifier."""
    if type(value) is str and _PLAIN.fullmatch(value):
        return value
    return None


def is_identifier(value: object) -> bool:
    """True for a name or key that is a plain identifier, which is not text."""
    return type(value) is str and _IDENTIFIER.fullmatch(value) is not None


def _is_label(value: object) -> bool:
    return type(value) is str and _LABEL.fullmatch(value) is not None


def type_name(value: object) -> str:
    """The type of ``value``, read without running its code, or ``object``."""
    return plain(_TYPE_NAME(type(value))) or "object"


# --- the copy ---------------------------------------------------------------------


def _exact(kind: type) -> bool:
    """True for a type that cannot answer two readers differently.

    No code of the caller's runs when one of these is read. Compared by
    identity: looking the type up in a set would hash it, and that runs a
    metaclass's ``__hash__`` and ``__eq__``, which the caller can write.
    """
    return (
        kind is str
        or kind is int
        or kind is float
        or kind is bool
        or kind is _NONE_TYPE
        or kind is dict
        or kind is list
        or kind is tuple
    )


class _Unreadable(Exception):
    """A value the copy refuses.

    ``kind`` is ``deep``, ``many``, ``twice``, ``shared`` or ``other``.
    """

    def __init__(self, reason: str, kind: str = "other") -> None:
        super().__init__(reason)
        self.reason = reason
        self.kind = kind


def _number(value: object, finite: bool = True) -> object:
    """An exact ``bool``, ``int`` or ``float``, or ``None`` passed through.

    A subclass is read through the base type, never its own ``__str__``, so
    the copy's text is the number's. ``bool`` first: it is an ``int`` too.
    ``finite`` refuses a NaN or an infinity, which a message cannot hold.
    """
    if value is None or type(value) is bool:
        return value
    if isinstance(value, int):
        return int.__int__(value)
    number = float.__float__(value)  # type: ignore[arg-type]
    if finite and not math.isfinite(number):
        raise _Unreadable(_NOT_FINITE)
    return number


def _key(name: object, finite: bool = True) -> object:
    if isinstance(name, str):
        return str.__str__(name)
    if name is None or isinstance(name, (bool, int, float)):
        return _number(name, finite)
    raise _Unreadable(f"holds a key JSON cannot hold, a {type_name(name)}")


class _Copy:
    """Copies in which every mapping is a ``dict`` and every list or tuple a ``list``.

    So every place a rewrite is written to can take it. A ``str`` subclass
    (an SDK enum, for one) becomes the plain ``str`` it holds, read with
    ``str.__str__`` and not ``str()``: ``str()`` of a str-mixin ``Enum`` is
    ``"Role.USER"``, while what it sends is ``"user"``. A number becomes an
    exact one. So the walk reads only exact values, and what it checked is
    what it returns.

    Only what JSON holds is copied; any other object, under any key, is
    refused, so nothing enters the memo without passing the checks here. One
    ``_Copy`` serves a whole call. An object reached twice is copied once,
    and every original is kept alive: a mapping that builds its values fresh
    on each read would otherwise free them, and a later value reusing the id
    would be given an earlier copy. A cycle, or nesting deeper than
    ``MAX_LEVELS`` counted through objects already copied, is refused, as is
    an object whose copy failed in an earlier message.

    Each container is read once, through ``items()`` or by iterating, and
    never again, so a type that answers differently on a second read has no
    second read. ``exact`` stays true while everything copied was a plain
    ``dict``, ``list``, ``tuple`` or scalar already.

    ``values`` is given for tool-call arguments, which are written out as
    JSON text and handed to a tool, and changes four things. A NaN or an
    infinity is copied, as ``json.dumps`` writes one. At most ``values``
    values are copied, the one the copy is called on included and keys not,
    so a container that never runs out is refused; a list or mapping reached
    a second time is counted again with everything in it, because it is
    written out again. A container that holds containers and is reached a
    second time is refused, because writing it out doubles it. A mapping
    that yields one key twice is refused, because a ``dict`` keeps one of
    the two values and the other would go unchecked.
    """

    def __init__(self, *, values: int | None = None) -> None:
        self.memo: dict[int, Any] = {}
        self.kept: list[object] = []
        self.levels: dict[int, int] = {}
        self.open: set[int] = set()
        self.values = values
        self.left = values
        self.finite = values is None
        self.exact = True

    def __call__(self, value: object, level: int = 0) -> Any:
        try:
            return self._copy(value, level)[0]
        finally:
            self.open.clear()

    def _count(self, values: int) -> None:
        if self.left is None:
            return
        self.left -= values
        if self.left < 0:
            raise _Unreadable(f"holds more than {self.values} values", "many")

    def _copy(self, value: object, level: int) -> tuple[Any, int]:
        """The copy, and how many levels of containers it holds at and below it."""
        self._count(1)
        if not _exact(type(value)):
            self.exact = False
        if isinstance(value, str):
            return str.__str__(value), 0
        if value is None or isinstance(value, (bool, int, float)):
            return _number(value, self.finite), 0
        key = id(value)
        if key in self.open:
            raise _Unreadable("holds a cycle")
        if key in self.memo:
            found = self.memo[key]
            below = self.levels.get(id(found))
            if below is None:
                raise _Unreadable("holds an object that could not be read")
            if self.left is not None:
                if below > 1:
                    raise _Unreadable("holds a container of containers twice", "shared")
                self._count(len(found))
            if level + below - 1 > MAX_LEVELS:
                raise _Unreadable(_TOO_DEEP, "deep")
            return found, below
        if isinstance(value, Mapping):
            if level > MAX_LEVELS:
                raise _Unreadable(_TOO_DEEP, "deep")
            as_dict: dict[Any, Any] = {}
            self._start(value, as_dict)
            below = 0
            for name, item in value.items():
                copied, levels = self._copy(item, level + 1)
                if not _exact(type(name)):
                    self.exact = False
                named = _key(name, self.finite)
                if self.left is not None and named in as_dict:
                    raise _Unreadable("holds one key twice", "twice")
                as_dict[named] = copied
                below = max(below, levels)
            return as_dict, self._finish(value, as_dict, below)
        if isinstance(value, (list, tuple)):
            if level > MAX_LEVELS:
                raise _Unreadable(_TOO_DEEP, "deep")
            as_list: list[Any] = []
            self._start(value, as_list)
            below = 0
            for item in value:
                copied, levels = self._copy(item, level + 1)
                as_list.append(copied)
                below = max(below, levels)
            return as_list, self._finish(value, as_list, below)
        raise _Unreadable(f"holds a value JSON cannot hold, a {type_name(value)}")

    def _start(self, value: object, copied: object) -> None:
        self.memo[id(value)] = copied
        self.kept.append(value)
        self.open.add(id(value))

    def _finish(self, value: object, copied: object, below: int) -> int:
        self.open.discard(id(value))
        self.levels[id(copied)] = below + 1
        return below + 1


def fresh(messages: Sequence[Any]) -> list[Any]:
    """New containers over the same leaves, sharing kept, for ``Guard.messages``.

    Iterative, so it cannot run out of stack however little the caller left.
    """
    memo: dict[int, Any] = {}
    pending: list[tuple[Any, Any]] = []

    def shell(value: Any) -> Any:
        if type(value) is not dict and type(value) is not list:
            return value
        if id(value) not in memo:
            memo[id(value)] = {} if type(value) is dict else []
            pending.append((value, memo[id(value)]))
        return memo[id(value)]

    copies = [shell(message) for message in messages]
    while pending:
        source, target = pending.pop()
        if type(source) is dict:
            for key, item in source.items():
                target[key] = shell(item)
        else:
            target.extend(shell(item) for item in source)
    return copies


def overwrite(old: Any, new: Any) -> bool:
    """Write ``new``'s strings into ``old`` in place, keeping every container.

    So a rewrite reaches every holder of a shared object, and no position is
    left writing into a container nothing holds any more. False, and nothing
    written, when the two differ in anything but string content.
    """
    writes: list[tuple[Any, Any, str]] = []
    pending = [(old, new)]
    while pending:
        before, after = pending.pop()
        pairs: list[tuple[Any, Any, Any, Any]]
        if type(before) is dict and type(after) is dict and list(before) == list(after):
            pairs = [(before, key, before[key], after[key]) for key in before]
        elif type(before) is list and type(after) is list and len(before) == len(after):
            pairs = [(before, i, before[i], after[i]) for i in range(len(before))]
        else:
            return False
        for holder, key, was, now in pairs:
            if type(was) is str and type(now) is str:
                if was != now:
                    writes.append((holder, key, now))
            elif type(was) is dict or type(was) is list:
                pending.append((was, now))
            elif type(was) is not type(now) or was != now:
                return False
    for holder, key, text in writes:
        holder[key] = text
    return True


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
    # In a system or developer message. `Guard` checks such text that has
    # origin `user` under the policy's system list.
    system: bool = False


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
    # Inside a tool call, where `arguments` and `input` are its arguments.
    call: bool
    # Inside a tool_result, function_call_output, reasoning item or document,
    # where a tool_use or tool_result part is refused.
    inside: str | None
    # In a message the model wrote (assistant, or a role-less call item):
    # call text runs in the tool_call slot. Anywhere else, in the input slot,
    # and inside a result part or under a call's own result keys, whose text a
    # tool wrote, wherever the result sits.
    by_model: bool
    # In an assistant message or a reasoning item, where encrypted thinking
    # (`OPAQUE_PARTS`) is opaque.
    thinking: bool
    # In a system or developer message. Part of the context, so an object
    # shared with a user message is walked once for each list, not once.
    system: bool = False


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _step(path: str, key: object, ordinal: int) -> str:
    """The path of ``key``, named as itself only when it is path-safe."""
    name = key if type(key) is str and _PATH_KEY.fullmatch(key) else f"?{ordinal}"
    return _join(path, name)


def _tool(ctx: _Ctx) -> _Ctx:
    """The context for call text: the tool_call slot only for the model's own."""
    if ctx.by_model:
        return ctx._replace(slot="tool_call", origin="model")
    return ctx._replace(slot="input")


# The keys each handler reads itself; `_sweep` reads every other key.
_MESSAGE = frozenset({"content", "tool_calls", "function_call", "refusal", "reasoning_content"})
_CITED_KEYS = ("citations", "annotations")
_CITED = frozenset(_CITED_KEYS)
_ARGUMENTS = frozenset({"arguments"})
_HOLDERS = frozenset(MEDIA_HOLDERS)
_NONE: frozenset[str] = frozenset()
# How a container is read, part of its visited key: a visit that reads less
# than the generic walk (a media source, a settings tree) never stands in for it.
How = Literal["walk", "media", "labels"]


class _Walker:
    def __init__(self, found: Walk, check_system: bool) -> None:
        self.found = found
        self.check_system = check_system
        # (id of a container in the copy, context, how it is read): the copy
        # keeps the ids alive.
        self.seen: set[tuple[int, _Ctx, How]] = set()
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
        by_model = role == "assistant"
        system = role in _SYSTEM
        ctx = _Ctx("input", _ORIGIN_OF[role], checked, False, None, by_model, by_model, system)
        self._text_or_parts(None, "content", message, "content", ctx, "content")
        self._tool_calls(message, ctx)
        model = ctx._replace(origin="model")
        for key in ("refusal", "reasoning_content"):
            self._optional(None, key, message, key, model, key)
        function_call = message.get("function_call")
        if type(function_call) is dict:
            self._function(None, "function_call", function_call, ctx._replace(call=True), own=True)
        elif function_call is not None:
            self._refuse(None, f"function_call is a {type_name(function_call)}", "function_call")
        self._sweep(None, "", message, ctx, _MESSAGE)

    def _item(self, item: dict[Any, Any]) -> None:
        """A Responses API or Agents SDK item: a ``type`` and no ``role``."""
        kind = plain(item.get("type"))
        if kind is None or kind == "message":
            self._refuse(None, "no role", None)
            return
        by_model = kind == "function_call" or kind.endswith(_CALL_SUFFIXES)
        ctx = _Ctx("input", "tool", True, False, None, by_model, kind == "reasoning")
        if kind == "function_call":
            ctx = ctx._replace(call=True)
            self._arguments(None, "arguments", item, "arguments", ctx, "arguments are")
            self._sweep(None, "", item, ctx, _ARGUMENTS, own=True)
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
        if kind in ("tool_result", "tool_use") and ctx.inside is not None:
            self._refuse(part, f"{kind} inside a {ctx.inside}", where)
            return
        claimed: frozenset[str] = _NONE
        media = False
        # A call entered from outside call text: its own result keys are a tool's.
        own = (
            not ctx.call
            and kind is not None
            and (kind == "tool_use" or kind.endswith(_CALL_SUFFIXES))
        )
        if kind in MEDIA_TYPES:
            # Opaque only for the media keys of its holders.
            self._skip(part, kind, where)
            self._holders(part, where, value, ctx, kind)
            claimed, media = _HOLDERS, True
        elif kind == "tool_result":
            # What a tool returned is the tool's text, even in an assistant
            # message: call-shaped text inside it is not the model's own call.
            inner = ctx._replace(origin="tool", inside=kind, by_model=False)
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
        elif kind is not None and kind in OPAQUE_PARTS and ctx.thinking:
            self._skip(part, kind, where)
            claimed = frozenset({OPAQUE_PARTS[kind]})
        elif kind == "document":
            self._document(part, where, value, ctx)
            claimed = frozenset({"source", "title", "context"})
        elif kind is not None:
            if kind.endswith(_RESULT_SUFFIXES):
                ctx = ctx._replace(origin="tool", by_model=False)
            if kind.endswith(_CALL_SUFFIXES):
                ctx = ctx._replace(call=True)
        self._citations(part, where, value, ctx)
        self._sweep(part, where, value, ctx, claimed | _CITED, media, own)

    def _holders(
        self, part: int | None, where: str, value: dict[Any, Any], ctx: _Ctx, kind: str
    ) -> None:
        """A media part's holders: their media keys are opaque, nothing below them is."""
        for key in MEDIA_HOLDERS:
            holder = value.get(key)
            at = _join(where, key)
            if type(holder) is dict:
                if self._enter(holder, ctx, "media"):
                    self._sweep(part, at, holder, ctx, _NONE, media=True)
            elif type(holder) is str and MEDIA_STRINGS.get(kind) == key:
                continue
            else:
                self._value(part, at, value, key, holder, ctx)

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
            if self._enter(source, retrieved, "media"):
                self._skip(part, f"{kind} document", at)
                self._sweep(part, at, source, retrieved, _NONE, media=True)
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
            self._sweep(number, where, call, ctx, frozenset({"function"}), own=True)

    def _function(
        self, part: int | None, where: str, function: dict[Any, Any], ctx: _Ctx, own: bool = False
    ) -> None:
        if self._enter(function, ctx):
            at = _join(where, "arguments")
            self._arguments(part, at, function, "arguments", ctx, "arguments are")
            self._sweep(part, where, function, ctx, _ARGUMENTS, own=own)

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
        media: bool = False,
        own: bool = False,
    ) -> None:
        """Every key a handler did not read: opaque, a label, or checked generically.

        ``media`` makes ``MEDIA_KEYS`` of this mapping opaque, and of no other.
        ``own`` says this mapping is a call itself: under its ``_CALL_RESULT_KEYS``
        is what a tool returned, read as a result part is.
        The copy holds only JSON keys: a str, a number, a bool or None.
        """
        for ordinal, (key, value) in enumerate(holder.items()):
            if key in claimed:
                continue
            at = _step(where, key, ordinal)
            if type(key) is str:
                if (key in OPAQUE_KEYS and type(value) is str) or (media and key in MEDIA_KEYS):
                    continue
                if not is_identifier(key):
                    self._text(part, f"{at}(key)", holder, key, ctx, "key")
            if key in LABEL_TREES:
                self._labels(part, at, holder, key, value, ctx)
                continue
            if key in LABEL_KEYS and _is_label(value):
                continue
            if key == "name" and is_identifier(value):
                continue
            if ctx.call and key == "name":
                self._value(part, at, holder, key, value, _tool(ctx))
            elif ctx.call and key in _CALL_KEYS and (type(value) is str or type(value) is dict):
                self._text(part, at, holder, key, _tool(ctx), "arguments")
            elif ctx.call and key in _CALL_KEYS:
                self._value(part, at, holder, key, value, _tool(ctx))
            elif own and key in _CALL_RESULT_KEYS:
                returned = ctx._replace(origin="tool", call=False, by_model=False)
                self._value(part, at, holder, key, value, returned)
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
            # Unreachable, since the copy holds only JSON values; kept closed.
            self._refuse(part, f"a {type_name(value)} where text may sit", where)

    def _labels(
        self, part: int | None, where: str, holder: Any, key: Any, value: object, ctx: _Ctx
    ) -> None:
        """A settings tree such as ``cache_control``: every string under the label rule."""
        if type(value) is str:
            if not _is_label(value):
                self._text(part, where, holder, key, ctx)
        elif type(value) is dict:
            if self._enter(value, ctx, "labels"):
                for ordinal, (name, item) in enumerate(value.items()):
                    at = _step(where, name, ordinal)
                    if type(name) is str and not is_identifier(name):
                        self._text(part, f"{at}(key)", value, name, ctx, "key")
                    self._labels(part, at, value, name, item, ctx)
        elif type(value) is list and self._enter(value, ctx, "labels"):
            for number, item in enumerate(value):
                self._labels(part, f"{where}[{number}]", value, number, item, ctx)

    # --- entries ------------------------------------------------------------------

    def _enter(self, container: object, ctx: _Ctx, how: How = "walk") -> bool:
        """False if ``container`` was already read this way in this context.

        A shared object is checked once per context, not once overall: the
        policy's lists differ by origin and slot.
        """
        seen = (id(container), ctx, how)
        if seen in self.seen:
            return False
        self.seen.add(seen)
        return True

    def _refuse(self, part: int | None, reason: str, where: str | None) -> None:
        # A whole message or item is placed by its index alone: no field.
        self.found.refused.append((self.index, part, self.role, reason, where or None))

    def _skip(self, part: int | None, reason: str, where: str | None) -> None:
        self.found.skipped.append((self.index, part, self.role, reason, where or None))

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
                system=ctx.system,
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
