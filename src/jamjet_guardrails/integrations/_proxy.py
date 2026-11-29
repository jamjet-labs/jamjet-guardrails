"""What the OpenAI and Anthropic proxies share.

A proxy is a tree of nodes. Each node answers the names it has and refuses
every other with ``GuardrailUnavailableError``, at every level. A node has no
state an attribute can read: its class is made for it, with empty slots, and
its children live in a closure. A pass-through (``models``, ``files``,
``embeddings``) is a node too, whose only names are the resource's listed
public methods, each a plain function that calls through, so ``_client``,
``_post`` and ``with_raw_response`` raise like any other unguarded path.

What is promised is exactly that: the proxy refuses every attribute path that
is not a dunder and that it does not guard. Objects the SDK returns (a page
from ``models.list()``, a file object) are the SDK's own and still carry its
client. ``object.__getattribute__``, closures and the SDK's returned objects
are outside what the proxy can promise; a caller who goes through them has
left it on purpose.

A guarded ``create`` runs one ``Api``:

1. Bind the call to the SDK method's own signature. A call that does not fit is
   a ``TypeError`` with a fixed message, raised before any request.
2. Lift a checked or refused parameter given inside ``extra_body`` out to the
   parameter when the call does not also pass it (a ``TypeError`` when it
   does), so it is checked or refused as that parameter is.
3. Refuse ``stream=True`` unless streaming was allowed.
4. Hand the API's text to ``Guard.messages`` (``amessages`` for an async
   client) as one list of messages, with system text in front as a system
   message and every other string of ``extra_body`` behind as user text, and
   send the checked copies, never the caller's objects.
5. Read every string of the reply (``Reader``), whatever its shape and role,
   as model output, except labels under label keys and one base64 token
   under an opaque key (``OPAQUE_KEYS``, ``OPAQUE_PARTS``); a call's text
   takes the ``tool_call`` list, all but a ``program`` item's ``fingerprint``
   token (``OPAQUE_IN_CALL``), and what the call returned (``RESULT_KEYS``)
   the output list. On redact the caller gets a rebuilt copy.

For an async client the event loop does this, each in time linear in the size
of what it handles. Before the request (``_prepare``, ``_Call.send``): it binds
the call, dumps and copies what it sends, locates the strings of
``extra_body``, and after the check puts the checked copies in the call's
arguments and writes the checked strings of ``extra_body`` back into its copy.
After the request (``sent_body``, ``_read``): it copies the body that was sent
again, dumps and copies the reply, compares its top-level fields with what was
sent, locates its strings, and searches it for logprobs and audio. A worker
thread runs every check, both ways, with the walk of the messages and their
rewriting (``Guard.amessages``), and the write-back of a redaction into the
reply and the rebuild of the reply (``Guard._check_reply``).

Each direction writes one record through the guard's own sink, a reply that
cannot be read included. A redaction that cannot be applied is refused inside
the check, so its record is a deny, as the caller sees. In the output record an
item's ``field`` is the path of its string in the reply's own shape, such as
``choices[1].message.content``.

Every message raised here names an attribute path, a parameter or a type, and
never a value a caller or a model supplied.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from jamjet_guardrails._messages import (
    LABEL_KEYS,
    LABEL_TREES,
    _Copy,
    _step,
    fresh,
    is_identifier,
    type_name,
)
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.guard import Blocked, Guard, GuardResult

# A name an error message may show as itself.
_SAFE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
# Deeper than the walk reads, so a value too deep is left for the walk to refuse.
_DEPTH = 80
# Attributes the SDKs set on the reply object itself, which a rebuilt copy keeps.
_KEPT = ("_request_id", "_workspace_id")

#: Reply metadata keys whose value is left unread when it is only labels (see
#: ``labels_only``); any other value under them is read. With the walker's own
#: label keys they make ``REPLY_LABELS``, held to that one rule everywhere in a
#: reply.
NEVER_READ: Mapping[str, str] = {
    "id": "an identifier the provider assigns",
    "object": "the name of the object's type",
    "type": "a type discriminator",
    "created": "a timestamp",
    "created_at": "a timestamp",
    "completed_at": "a timestamp",
    "model": "the name of the model that answered",
    "system_fingerprint": "the backend configuration's fingerprint",
    "service_tier": "the tier that served the call",
    "usage": "token counters",
    "finish_reason": "why generation stopped",
    "stop_reason": "why generation stopped",
    "index": "the choice's position",
    "status": "a status label",
}

# A label: no whitespace, at most 128 characters, ASCII letters, digits and
# `_ . -` only. The one rule for what a never-read key may hold unread. Reading
# a value costs nothing when it is an identifier, and skipping one is the
# dangerous side: with `@` an email would be unread, with `:` and `/` a URL.
_LABEL = re.compile(r"[A-Za-z0-9_.-]{0,128}")

#: Every key under which a reply's value is left unread while it holds only
#: labels, at any depth: the never-read metadata, the keys the walker treats as
#: labels (``id``, ``type``, ``status``, ``call_id``, ``tool_use_id`` and the
#: rest), its settings trees, and ``name``, which it reads only when it is not
#: an identifier. One rule for all of them, ``labels_only``; a mapping key is
#: held to it too.
REPLY_LABELS = frozenset(NEVER_READ) | LABEL_KEYS | LABEL_TREES | frozenset({"name"})

# Where a reply carries a call: under chat `tool_calls` and `function_call`, and
# in an item or block whose type is `tool_use` or `program` (JavaScript a
# hosted tool runs) or ends in one of the suffixes (`function_call`,
# `shell_call`, `server_tool_use`, `mcp_approval_request`). Every string of a
# call is tool-call text and takes the tool_call list, whatever key it sits
# under and whatever its type, except under a result key.
_CALL_FIELDS = frozenset({"tool_calls", "function_call"})
_CALL_TYPES = frozenset({"tool_use", "program"})
_CALL_SUFFIXES = ("_call", "_tool_use", "_approval_request")
_ARGUMENTS = frozenset({"arguments", "input"})

#: What a call returned. Under one of these keys of the call itself (a key of
#: the item or block, or of a call under ``tool_calls`` or ``function_call``)
#: strings are model output and take the output list. The same name deeper in
#: a call, inside ``action`` or ``operation`` or a list of inputs, is the
#: call's own text. When in doubt a key is not a result key: a result read as
#: a call is checked more strictly, a call read as a result misses the
#: ``tool_call`` list.
RESULT_KEYS = frozenset({"output", "outputs", "result", "results", "error", "logs", "content"})

#: Keys whose value a provider signs or encrypts and the caller must send back
#: unchanged; the caller's program neither displays nor runs it. Left unread
#: while the value is one base64 token (``_TOKEN``), read otherwise. That holds
#: in model output, what a call returned included. In what a call asks for,
#: these keys are read like any other: every string there is the call's.
OPAQUE_KEYS = frozenset({"encrypted_content", "signature", "encrypted_index"})
#: The same for one key of one part type: a ``redacted_thinking`` block's ``data``.
OPAQUE_PARTS: Mapping[str, str] = {"redacted_thinking": "data"}
#: The one value of a call that is left unread, under the same token rule: a
#: ``program`` item's own ``fingerprint``, which the SDK documents as opaque
#: and to be sent back unchanged. A redaction of it would block the reply
#: under the default ``on_redact``, and under ``rewrite`` would change a value
#: the provider has to get back as it sent it. Anything else under it is read.
OPAQUE_IN_CALL: Mapping[str, str] = {"program": "fingerprint"}
# One base64 or url-safe base64 token: ASCII letters, digits and `+ / - _`,
# `=` padding at the end, no whitespace and nothing else. A redaction inside
# one would hand the provider a blob it can no longer verify or decrypt.
_TOKEN = re.compile(r"[A-Za-z0-9+/_-]*={0,2}")

# How the strings under a position are read: as model output, as a call's own
# keys (where a result key turns back to model output), as anything deeper in
# a call, or as a call's arguments, checked whole.
_TEXT, _CALL, _INSIDE, _WHOLE = "", "call", "inside", "arguments"

_LOGPROBS = "a redaction cannot reach the logprobs, which repeat the reply's tokens"
_AUDIO = "a redaction cannot reach the audio the reply carries"
_COLLISION = "a redacted key would replace another key"
_REBUILD = "the redacted reply could not be rebuilt"


def shown(name: object) -> str:
    """``name`` when it is safe to put in a message, else a description of it."""
    if type(name) is str and _SAFE.fullmatch(name):
        return name
    return "<a name that is not a plain identifier>"


def a_type(value: object) -> str:
    """``value``'s type name with its article: "a Stream", "an APIResponse"."""
    name = type_name(value)
    return f"{'an' if name[:1] in 'AEIOUaeiou' else 'a'} {name}"


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def node(
    label: str,
    path: str,
    children: Mapping[str, Callable[[], object]],
    refusal: str,
    reasons: Mapping[str, str] | None = None,
) -> Any:
    """One level of a guarded client: the names it has, and a refusal for any other.

    A dunder that is not defined here raises ``AttributeError``, so ``copy``,
    ``pickle`` and other protocol probes behave as they do for any object; no
    dunder is forwarded to the client. ``reasons`` gives a name its own
    refusal in place of ``refusal``.
    """
    table = dict(children)
    why = dict(reasons or {})

    def __getattr__(self: object, name: str) -> object:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        child = table.get(name) if type(name) is str else None
        if child is not None:
            return child()
        reason = why.get(name, refusal) if type(name) is str else refusal
        raise GuardrailUnavailableError(f"{_join(path, shown(name))} is not guarded: {reason}")

    def __dir__(self: object) -> list[str]:
        return sorted(table)

    def __repr__(self: object) -> str:
        return f"<{label} {path or 'client'}>"

    namespace = {
        "__slots__": (),
        "__getattr__": __getattr__,
        "__dir__": __dir__,
        "__repr__": __repr__,
        "__module__": __name__,
    }
    return type("GuardedClient" if not path else "GuardedResource", (), namespace)()


def pass_through(
    label: str, client: Any, resource: str, methods: tuple[str, ...], refusal: str
) -> Callable[[], object] | None:
    """A node for ``client.<resource>`` with only the listed methods it has, or None.

    Each method is a plain function that looks the resource up and calls it:
    no bound method (it carries ``__self__``) and no ``__wrapped__``.
    """
    try:
        found = getattr(client, resource)
    except Exception:  # noqa: BLE001 - a resource the client lacks is not passed through
        return None
    present = tuple(name for name in methods if callable(getattr(found, name, None)))
    if not present:
        return None

    def method(name: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            return getattr(getattr(client, resource), name)(*args, **kwargs)

        call.__name__ = call.__qualname__ = name
        return call

    children: dict[str, Callable[[], object]] = {}
    for name in present:
        function = method(name)
        children[name] = lambda function=function: function  # type: ignore[misc]
    built = node(label, resource, children, refusal)
    return lambda: built


# --- the SDK's method -----------------------------------------------------------


def is_async(method: object) -> bool:
    """True for an async SDK method. Both SDKs wrap ``create`` in a plain function."""
    try:
        return inspect.iscoroutinefunction(inspect.unwrap(method))  # type: ignore[arg-type]
    except ValueError:
        raise GuardrailUnavailableError("the client's create method cannot be read") from None


def bool_option(value: object, name: str) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be True or False, not a {type_name(value)}")
    return value


# --- typed objects at the boundary ------------------------------------------------


def plain(value: object) -> object:
    """``value`` with every SDK model in it dumped as the request body carries it.

    A model is anything whose type has ``model_dump`` and that is not itself a
    mapping or list; it is dumped once, as JSON, by API name, with only the
    fields that were set (and none the SDK excludes from requests). Mappings and
    lists are rebuilt, each read once; a shared one is rebuilt once. A cycle, or
    nesting deeper than the walk reads, is left as it is for ``Guard.messages``
    to refuse, as is a model whose dump fails. Nothing given is changed.
    """
    memo: dict[int, object] = {}
    kept: list[object] = []
    open_: set[int] = set()

    def convert(item: object, depth: int) -> object:
        if item is None or isinstance(item, (str, int, float)):
            return item
        dump = getattr(type(item), "model_dump", None)
        if callable(dump) and not isinstance(item, (Mapping, list, tuple)):
            try:
                exclude = getattr(item, "__api_exclude__", None)
                return dump(
                    item,
                    mode="json",
                    by_alias=True,
                    exclude_unset=True,
                    exclude=exclude,
                    warnings=False,
                )
            except Exception:  # noqa: BLE001 - a model that cannot be dumped is refused later
                return item
        if not isinstance(item, (Mapping, list, tuple)):
            return item
        key = id(item)
        if key in memo:
            return memo[key]
        if key in open_ or depth > _DEPTH:
            return item
        open_.add(key)
        kept.append(item)
        try:
            built: object
            if isinstance(item, Mapping):
                built = {name: convert(each, depth + 1) for name, each in item.items()}
            else:
                built = [convert(each, depth + 1) for each in item]
        finally:
            open_.discard(key)
        memo[key] = built
        return built

    return convert(value, 0)


def message_list(path: str, value: object) -> list[Any]:
    converted = plain(value)
    if type(converted) is not list:
        raise TypeError(f"{path} messages must be a list of messages, not a {type_name(value)}")
    return converted


# --- one guarded create -----------------------------------------------------------

#: Fills the request from the checked copies: parameter name to value.
Put = Callable[[list[dict[str, Any]]], dict[str, object]]
#: The given parameters (absent ones left out) to the messages to check and a ``Put``.
Request = Callable[[dict[str, object]], tuple[list[Any], Put]]


@dataclass(frozen=True, slots=True)
class Api:
    """One guarded method: its path, the parameters it checks or refuses, its request."""

    path: str
    guarded: frozenset[str]
    request: Request


@dataclass(slots=True)
class _Call:
    bound: inspect.BoundArguments
    streaming: bool
    messages: list[Any]
    put: Put

    def send(self, checked: list[dict[str, Any]]) -> tuple[tuple[Any, ...], dict[str, Any]]:
        for name, value in self.put(checked).items():
            self.bound.arguments[name] = value
        return self.bound.args, self.bound.kwargs


def sent_body(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The body the call sent, each value in its JSON form; a value with none is left out.

    ``extra_body`` is merged over the parameters, as the SDKs merge it.
    """
    given = {k: v for k, v in kwargs.items() if k not in _NOT_BODY}
    extra = kwargs.get("extra_body")
    if type(extra) is dict:
        given.update(extra)
    body: dict[str, Any] = {}
    for name, value in given.items():
        try:
            body[name] = _Copy()(plain(value))
        except Exception:  # noqa: BLE001 - a value with no JSON form is not an echo of anything
            body.pop(name, None)
    return body


_NOT_BODY = frozenset({"extra_headers", "extra_query", "extra_body", "timeout"})


def _prepare(
    api: Api, label: str, method: Callable[..., Any], allow_streaming: bool, args: Any, kwargs: Any
) -> _Call:
    signature = inspect.signature(method)
    try:
        found: inspect.BoundArguments | None = signature.bind(*args, **kwargs)
    except TypeError:
        found = None
    if found is None:
        # Raised outside the `except`: `bind` words its error with the caller's
        # keyword names, which may be anything.
        raise TypeError(f"the arguments do not fit the signature of {api.path}")
    bound = found
    parameters = signature.parameters
    package = str(getattr(method, "__module__", "")).split(".")[0]

    def is_given(name: str) -> bool:
        if name not in parameters:
            return False
        value = bound.arguments.get(name)
        return not _not_given(value, parameters[name].default, package)

    rest: dict[str, object] | None = None
    if "extra_body" in parameters and is_given("extra_body"):
        rest = _extra_body(bound.arguments["extra_body"])
        for name in sorted(api.guarded & set(rest) & set(parameters)):
            if is_given(name):
                raise TypeError(f"{name} is given both as a parameter and in extra_body")
            bound.arguments[name] = rest.pop(name)
    if "extra_body" in bound.arguments:
        # Read above, or a not-given sentinel, which is not passed on.
        bound.arguments["extra_body"] = None
    given = {name: bound.arguments[name] for name in list(bound.arguments) if is_given(name)}
    streaming = _streaming(api, label, given.get("stream", False), allow_streaming)
    messages, put = api.request(given)
    if rest:
        # Behind the API's own messages, so their indices in the record stay put.
        message, put = _with_extra_body(plain(rest), put)
        messages = [*messages, message]
    return _Call(bound, streaming, messages, put)


def _not_given(value: object, default: object, package: str) -> bool:
    """True for None, the parameter's default, or either of the SDK's not-given sentinels.

    The SDKs have two, ``NOT_GIVEN`` and ``omit``; a signature defaults to one,
    or to None (``extra_body``). A sentinel is known by its class name in the
    package of the default or of the SDK method, ``package``, so no SDK is
    imported.
    """
    if value is None or value is default:
        return True
    kind = type(value)
    home = kind.__module__.split(".")[0]
    return kind.__name__ in ("NotGiven", "Omit") and home in (
        type(default).__module__.split(".")[0],
        package,
    )


def _with_extra_body(rest: object, put: Put) -> tuple[dict[str, Any], Put]:
    """The rest of ``extra_body`` as one user message of its leaf strings, read flat.

    Every string in it is read, under any key, and nothing is read as a part:
    ``extra_body`` is the provider's options, not a message. A key that is not
    an identifier is read as a key, as ``check_messages`` reads one, so a
    redaction of it is refused before anything is sent; a redacted value is
    sent rewritten. A value JSON cannot hold is left for the walk to refuse.
    """
    try:
        body = _Copy()(rest)
    except Exception:  # noqa: BLE001 - what cannot be copied is refused by the walk
        body = None
    if type(body) is not dict:

        def unread(checked: list[dict[str, Any]]) -> dict[str, object]:
            return put(checked[:-1])

        return {"role": "user", "extra_body": rest}, unread
    reader = Reader(reply=False)
    reader.read(body)
    message = reader.message("user")
    write = reader.write

    def filled(checked: list[dict[str, Any]]) -> dict[str, object]:
        values = put(checked[:-1])
        write(checked[-1])
        values["extra_body"] = body
        return values

    return message, filled


def _streaming(api: Api, label: str, stream: object, allow_streaming: bool) -> bool:
    if type(stream) is not bool:
        raise TypeError(f"stream must be True, False or None, not a {type_name(stream)}")
    if stream and not allow_streaming:
        raise GuardrailUnavailableError(
            f"{api.path} with stream=True is not checked: the reply would reach the caller "
            f"unread. Pass allow_streaming=True to {label} to send it with the request "
            "checked and the stream unchecked; output checks on streams come in 0.7.0"
        )
    return stream


def _extra_body(value: object) -> dict[str, object]:
    """A copy with exact string keys, so the key that is checked is the key that is sent."""
    if not isinstance(value, Mapping):
        raise TypeError(f"extra_body must be a mapping, not a {type_name(value)}")
    copied: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"extra_body keys must be strings, not a {type_name(key)}")
        copied[str.__str__(key)] = item
    return copied


# --- the reply ------------------------------------------------------------------


def labels_only(value: object) -> bool:
    """True when every leaf of ``value`` is None, a bool, a number or a label.

    A label is a string with no whitespace, at most 128 characters, of ASCII
    letters, digits and ``_ . -`` only; a mapping's keys are held to
    the same rule. Only such a value under a never-read key, or under
    ``type``, is left unread.
    """
    pending = [value]
    while pending:
        current = pending.pop()
        if current is None or isinstance(current, (bool, int, float)):
            continue
        if type(current) is str:
            if not _LABEL.fullmatch(current):
                return False
        elif type(current) is dict:
            if not all(type(k) is str and _LABEL.fullmatch(k) for k in current):
                return False
            pending.extend(current.values())
        elif type(current) is list:
            pending.extend(current)
        else:
            return False
    return True


def same(left: object, right: object) -> bool:
    """Equal as JSON, type for type: ``1`` is not ``1.0`` and not ``True``."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        assert type(right) is dict
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    if type(left) is list:
        assert type(right) is list
        return len(left) == len(right) and all(map(same, left, right))
    return left == right


def _is_call(kind: str) -> bool:
    return kind in _CALL_TYPES or kind.endswith(_CALL_SUFFIXES)


def _opaque(kind: object, name: object, value: object, in_call: bool) -> bool:
    """True for one base64 token under an opaque key, in a part of type ``kind``.

    ``in_call`` says the key is a call's own, where only ``OPAQUE_IN_CALL`` holds.
    """
    if in_call:
        named = type(kind) is str and OPAQUE_IN_CALL.get(kind) == name
    else:
        named = name in OPAQUE_KEYS or (type(kind) is str and OPAQUE_PARTS.get(kind) == name)
    return named and type(value) is str and _TOKEN.fullmatch(value) is not None


class Reader:
    """Every string of a reply, or of ``extra_body``, located for one check and written back.

    In a reply nothing depends on a message's role: every string is the
    model's and is read, in the reply's own order, except a value under a
    ``REPLY_LABELS`` key that holds only labels, one base64 token under an
    opaque key (in model output, or as a ``program`` call's ``fingerprint``),
    and an exact echo of what the call sent at the top. A mapping key that is
    not a label is read too, and a rewrite renames
    it. Every string of a call is tool-call text, its ``arguments`` or
    ``input`` checked whole when a string or a mapping (decoded, and rewritten
    in their form), except what the call returned, under a ``RESULT_KEYS`` key
    of the call itself; everything else is model output. The strings go to the
    walk as one message of plain parts, so no field is mistaken for a part of
    another kind, and each keeps the path it has in the reply for the record.
    In ``extra_body`` (``reply=False``) every string is read as user input,
    and a key that is not an identifier as a key.
    """

    def __init__(self, *, reply: bool) -> None:
        self.reply = reply
        # (holder, key, path): holder[key] is a string, or arguments (a string or mapping).
        self.texts: list[tuple[Any, Any, str]] = []
        self.calls: list[tuple[Any, Any, str]] = []
        # (mapping, key, path): a reply's keys read as text, renamed on a rewrite.
        self.text_keys: list[tuple[dict[str, Any], str, str]] = []
        self.call_keys: list[tuple[dict[str, Any], str, str]] = []
        # Keys of ``extra_body`` for the walk to read as keys: it refuses a redaction of one.
        self.keys: list[str] = []

    def read(self, root: dict[str, Any], echoes: Mapping[str, Any] | None = None) -> None:
        """Every string in ``root``; a top-level field in ``echoes`` with that value is skipped."""
        # A stack, filled in reverse, so the strings come out in the reply's own order.
        pending: list[tuple[Any, Any, str, str]] = []
        self._fields(root, _TEXT, "", echoes, pending)
        while pending:
            holder, key, mode, path = pending.pop()
            value = holder[key]
            if mode == _WHOLE:
                self.calls.append((holder, key, path))
            elif type(value) is str:
                (self.texts if mode == _TEXT else self.calls).append((holder, key, path))
            elif type(value) is dict:
                self._fields(value, mode, path, None, pending)
            elif type(value) is list:
                pending.extend(
                    (value, number, mode, f"{path}[{number}]")
                    for number in reversed(range(len(value)))
                )

    def _fields(
        self,
        container: dict[str, Any],
        mode: str,
        path: str,
        echoes: Mapping[str, Any] | None,
        pending: list[tuple[Any, Any, str, str]],
    ) -> None:
        kind = container.get("type") if self.reply else None
        if mode == _TEXT and type(kind) is str and _is_call(kind):
            mode = _CALL
        found: list[tuple[Any, Any, str, str]] = []
        for ordinal, (name, value) in enumerate(container.items()):
            if echoes is not None and name in echoes and same(echoes[name], value):
                continue
            at = _step(path, name, ordinal)
            if type(name) is str:
                self._key(container, name, mode, at)
            if self.reply and name in REPLY_LABELS and labels_only(value):
                continue
            if self.reply and mode != _INSIDE and _opaque(kind, name, value, mode == _CALL):
                continue
            if mode == _TEXT:
                inner = _CALL if self.reply and name in _CALL_FIELDS else _TEXT
            elif mode == _CALL and name in RESULT_KEYS:
                inner = _TEXT
            elif name in _ARGUMENTS and type(value) in (str, dict):
                inner = _WHOLE
            else:
                inner = _INSIDE
            found.append((container, name, inner, at))
        pending.extend(reversed(found))

    def _key(self, container: dict[str, Any], name: str, mode: str, at: str) -> None:
        if not self.reply:
            if not is_identifier(name):
                self.keys.append(name)
        elif not _LABEL.fullmatch(name):
            keys = self.text_keys if mode == _TEXT else self.call_keys
            keys.append((container, name, f"{at}(key)"))

    def message(self, role: str) -> dict[str, Any]:
        """The strings as one message: plain text parts, and tool calls of arguments."""
        content = [holder[key] for holder, key, _ in self.texts]
        content += [key for _, key, _ in self.text_keys]
        message: dict[str, Any] = {"role": role, "content": content}
        arguments = [holder[key] for holder, key, _ in self.calls]
        arguments += [key for _, key, _ in self.call_keys]
        if arguments:
            message["tool_calls"] = [{"function": {"arguments": a}} for a in arguments]
        if self.keys:
            message["keys"] = dict.fromkeys(self.keys)
        return message

    def fields(self) -> tuple[list[str], list[str]]:
        """The path of each string in what was read: the message's parts, then its calls."""
        texts = [path for *_, path in self.texts] + [path for *_, path in self.text_keys]
        calls = [path for *_, path in self.calls] + [path for *_, path in self.call_keys]
        return texts, calls

    def write(self, checked: dict[str, Any]) -> bool:
        """Each checked string back to its place, then each key renamed to its rewrite.

        A mapping is rebuilt once, in its order, however many of its keys are
        renamed. False when two of its keys would then be the same key.
        """
        content = checked["content"]
        calls = [call["function"]["arguments"] for call in checked.get("tool_calls", [])]
        texts, keys = content[: len(self.texts)], content[len(self.texts) :]
        values, call_keys = calls[: len(self.calls)], calls[len(self.calls) :]
        for (holder, key, _), text in zip(self.texts, texts, strict=True):
            holder[key] = text
        for (holder, key, _), value in zip(self.calls, values, strict=True):
            holder[key] = value
        renames: dict[int, tuple[dict[str, Any], dict[str, str]]] = {}
        for (mapping, old, _), new in [
            *zip(self.text_keys, keys, strict=True),
            *zip(self.call_keys, call_keys, strict=True),
        ]:
            if type(new) is str and new != old:
                renames.setdefault(id(mapping), (mapping, {}))[1][old] = new
        for mapping, names in renames.values():
            renamed = [(names.get(key, key), value) for key, value in mapping.items()]
            if len({key for key, _ in renamed}) != len(renamed):
                return False
            mapping.clear()
            mapping.update(renamed)
        return True


class UnreadableReply:
    """Stands in, in the output record, for a reply that is not an SDK object."""


def _carries(value: object) -> bool:
    """True when ``value`` holds anything but None and empty containers."""
    pending = [value]
    while pending:
        current = pending.pop()
        if type(current) is dict:
            pending.extend(current.values())
        elif type(current) is list:
            pending.extend(current)
        elif current is not None:
            return True
    return False


def _unappliable(copy: object) -> str | None:
    """Why a redaction could not reach all the reply carries, or None."""
    pending = [copy]
    while pending:
        current = pending.pop()
        if type(current) is dict:
            for key, value in current.items():
                if key == "logprobs" and _carries(value):
                    return _LOGPROBS
                if key == "audio" and type(value) is dict and value.get("data"):
                    return _AUDIO
                pending.append(value)
        elif type(current) is list:
            pending.extend(current)
    return None


@dataclass(slots=True)
class _Read:
    copy: dict[str, Any] | None
    messages: list[Any]
    reader: Reader | None
    unappliable: str | None
    refusal: str | None
    # Set by `_check` on redact: the rebuilt reply, or why it could not be made.
    rebuilt: Any = None
    failed: str | None = None


def _read(api: Api, reply: object, sent: dict[str, Any]) -> _Read:
    """The reply's copy, split into messages to walk; or why it cannot be read."""
    if inspect.iscoroutine(reply):
        reply.close()
    dump = getattr(type(reply), "model_dump", None)
    refusal: str | None = None
    copy: object = None
    if not callable(dump):
        refusal = f"reply is {a_type(reply)}"
    else:
        try:
            dumped = dump(reply, mode="json", by_alias=True, exclude_unset=True, warnings=False)
            copy = _Copy()(dumped)
        except Exception:  # noqa: BLE001 - a reply that cannot be read is not returned
            refusal = "reply could not be read"
        if refusal is None and type(copy) is not dict:
            refusal = f"reply is {a_type(copy)}"
    if refusal is not None or type(copy) is not dict:
        # The walk refuses this stand-in, so the record says the reply was refused.
        return _Read(None, [UnreadableReply()], None, None, refusal)
    reader = Reader(reply=True)
    reader.read(copy, sent)
    return _Read(copy, [reader.message("assistant")], reader, _unappliable(copy), None)


def _check(guard: Guard, reply: Any, read: _Read) -> GuardResult:
    """Check the reply and, on redact, write the rewrites into its copy and rebuild it.

    All of it inside ``Guard._check_reply``, before the record is written: a
    redaction that cannot be applied is refused there, so the record is a deny.
    """
    reader, copy = read.reader, read.copy
    if reader is None or copy is None:
        return guard._check_reply(read.messages)

    def apply(messages: Sequence[Any]) -> str | None:
        if not reader.write(fresh(messages)[0]):
            read.failed = _COLLISION
            return read.failed
        try:
            rebuilt = type(reply).model_construct(**copy)
        except Exception:  # noqa: BLE001 - a redacted reply that cannot be rebuilt is not returned
            read.failed = _REBUILD
            return read.failed
        # The SDKs set these on the reply they built, and both call them public.
        for name in _KEPT:
            kept = getattr(reply, name, None)
            if type(kept) is str:
                setattr(rebuilt, name, kept)
        read.rebuilt = rebuilt
        return None

    return guard._check_reply(
        read.messages, unappliable=read.unappliable, fields=reader.fields(), apply=apply
    )


def _finish(api: Api, reply: Any, read: _Read, result: GuardResult) -> Any:
    if read.refusal is not None:
        raise GuardrailUnavailableError(f"{api.path} {read.refusal}; it is not returned")
    if result.decision == "deny" or result.messages is None:
        denied = any(item.result.decision == "deny" for item in result.items)
        reasons = {entry.reason for entry in result.refused}
        for reason in (read.unappliable, read.failed):
            if reason is not None and not denied and reasons == {reason}:
                raise GuardrailUnavailableError(f"{api.path} reply was not returned: {reason}")
        raise Blocked(result)
    if result.decision == "allow":
        return reply
    assert read.rebuilt is not None
    return read.rebuilt


def create(
    guard: Guard,
    label: str,
    api: Api,
    resource: Callable[[], Any],
    *,
    asynchronous: bool,
    allow_streaming: bool,
) -> Callable[..., Any]:
    """The guarded ``create`` for one API: a coroutine function for an async client."""

    def method() -> Callable[..., Any]:
        found = resource().create
        if is_async(found) is not asynchronous:
            raise GuardrailUnavailableError(f"{api.path} changed between sync and async")
        return found  # type: ignore[no-any-return]

    if asynchronous:

        async def create_async(*args: Any, **kwargs: Any) -> Any:
            real = method()
            call = _prepare(api, label, real, allow_streaming, args, kwargs)
            checked = await guard.amessages(call.messages)
            send_args, send_kwargs = call.send(checked)
            reply = await real(*send_args, **send_kwargs)
            if call.streaming:
                return reply
            read = _read(api, reply, sent_body(send_kwargs))
            result = await Guard._in_thread(_check, guard, reply, read)
            return _finish(api, reply, read, result)

        return create_async

    def create_sync(*args: Any, **kwargs: Any) -> Any:
        real = method()
        call = _prepare(api, label, real, allow_streaming, args, kwargs)
        checked = guard.messages(call.messages)
        send_args, send_kwargs = call.send(checked)
        reply = real(*send_args, **send_kwargs)
        if call.streaming:
            return reply
        read = _read(api, reply, sent_body(send_kwargs))
        return _finish(api, reply, read, _check(guard, reply, read))

    return create_sync
