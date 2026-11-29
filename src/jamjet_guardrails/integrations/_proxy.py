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
5. Read the whole reply through ``Guard._check_reply``, in a worker thread for
   an async client: the content the proxy knows (chat messages, Responses
   output items, Anthropic content) walked as messages, everything else read
   flat as leaf strings. On redact the caller gets a rebuilt copy.

Each direction writes one record through the guard's own sink, a reply that
cannot be read included.

Every message raised here names an attribute path, a parameter or a type, and
never a value a caller or a model supplied.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from jamjet_guardrails._messages import _Copy, fresh, is_identifier, type_name
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.guard import Blocked, Guard, GuardResult

# A name an error message may show as itself.
_SAFE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
# Deeper than the walk reads, so a value too deep is left for the walk to refuse.
_DEPTH = 80
# Attributes the SDKs set on the reply object itself, which a rebuilt copy keeps.
_KEPT = ("_request_id", "_workspace_id")

#: Reply metadata keys, at the top of a reply and of a chat choice, whose value
#: is left unread when it is only labels (see ``labels_only``); any other value
#: under them is read. ``type`` follows the same rule at every depth.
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
# `_ . - : / @ +` only. The one rule for what a never-read key may hold unread.
_LABEL = re.compile(r"[A-Za-z0-9_.:/@+-]{0,128}")

_LOGPROBS = "a redaction cannot reach the logprobs, which repeat the reply's tokens"
_AUDIO = "a redaction cannot reach the audio the reply carries"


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
#: Writes one walked message's checked copy back into the reply's copy.
Write = Callable[[dict[str, Any]], None]
#: The reply's copy, and what the call sent (for echoes), to the messages to
#: walk, each with its ``Write``.
Reply = Callable[[dict[str, Any], dict[str, Any]], list[tuple[dict[str, Any], Write]]]


@dataclass(frozen=True, slots=True)
class Api:
    """One guarded method: its path, the parameters it checks or refuses, its shapes."""

    path: str
    guarded: frozenset[str]
    request: Request
    reply: Reply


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

    def is_given(name: str) -> bool:
        if name not in parameters:
            return False
        value = bound.arguments.get(name)
        return value is not None and value is not parameters[name].default

    rest: dict[str, object] | None = None
    if "extra_body" in parameters and is_given("extra_body"):
        rest = _extra_body(bound.arguments["extra_body"])
        for name in sorted(api.guarded & set(rest) & set(parameters)):
            if is_given(name):
                raise TypeError(f"{name} is given both as a parameter and in extra_body")
            bound.arguments[name] = rest.pop(name)
        bound.arguments["extra_body"] = None
    given = {name: bound.arguments[name] for name in list(bound.arguments) if is_given(name)}
    streaming = _streaming(api, label, given.get("stream", False), allow_streaming)
    messages, put = api.request(given)
    if rest:
        # Behind the API's own messages, so their indices in the record stay put.
        message, put = _with_extra_body(plain(rest), put)
        messages = [*messages, message]
    return _Call(bound, streaming, messages, put)


def _with_extra_body(rest: object, put: Put) -> tuple[dict[str, Any], Put]:
    """The rest of ``extra_body`` as one user message of its leaf strings, read flat.

    Every string in it is read, under any key, and nothing is read as a part:
    ``extra_body`` is the provider's options, not a message. A value JSON
    cannot hold is left for the walk to refuse.
    """
    try:
        body = _Copy()(rest)
    except Exception:  # noqa: BLE001 - what cannot be copied is refused by the walk
        body = None
    if type(body) is not dict:

        def unread(checked: list[dict[str, Any]]) -> dict[str, object]:
            return put(checked[:-1])

        return {"role": "user", "extra_body": rest}, unread
    flat = Flat(reply=False)
    flat.fields(body)
    message, write = flat.message("user")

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
    letters, digits and ``_ . - : / @ +`` only; a mapping's keys are held to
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


class Flat:
    """The leaf strings of everything outside the content the proxy knows.

    Read as plain text parts of one message, so a key named like a message
    part (``citations``, ``content``, ``text``) is never read as one, and the
    rewrites go back to the place each string came from. A mapping key that is
    not a plain identifier is read too; a redaction of one cannot be written
    back and is refused. For a reply (``reply=True``), a never-read key at the
    level ``fields`` is told to apply the table at, and ``type`` at every
    depth, is left unread when it holds only labels.
    """

    def __init__(self, *, reply: bool) -> None:
        self.reply = reply
        self.leaves: list[tuple[Any, Any]] = []
        self.keys: list[str] = []

    def fields(
        self,
        container: dict[str, Any],
        exclude: frozenset[str] = frozenset(),
        *,
        table: bool = False,
        echoes: Mapping[str, Any] | None = None,
    ) -> None:
        """Every field of ``container`` not in ``exclude``, read unless the rules skip it.

        ``echoes`` is what the call sent: a field it sent under the same name,
        echoed back with exactly the value sent, is the caller's own and is
        not read.
        """
        for name, value in container.items():
            if name in exclude:
                continue
            if echoes is not None and name in echoes and same(echoes[name], value):
                continue
            self._key(name)
            if self._skipped(name, value, table):
                continue
            self.value(container, name)

    def value(self, holder: Any, key: Any) -> None:
        """``holder[key]`` and everything under it."""
        pending = [(holder, key)]
        while pending:
            place, at = pending.pop()
            current = place[at]
            if type(current) is str:
                self.leaves.append((place, at))
            elif type(current) is dict:
                for name, item in current.items():
                    self._key(name)
                    if not self._skipped(name, item, False):
                        pending.append((current, name))
            elif type(current) is list:
                pending.extend((current, number) for number in range(len(current)))

    def _key(self, name: object) -> None:
        if type(name) is str and not is_identifier(name):
            self.keys.append(name)

    def _skipped(self, name: object, value: object, table: bool) -> bool:
        if not self.reply:
            return False
        named = name == "type" or (table and name in NEVER_READ)
        return named and labels_only(value)

    def message(self, role: str) -> tuple[dict[str, Any], Write]:
        texts = [place[at] for place, at in self.leaves]
        message: dict[str, Any] = {"role": role, "content": texts}
        if self.keys:
            message["keys"] = dict.fromkeys(self.keys)

        def write(checked: dict[str, Any]) -> None:
            for (place, at), text in zip(self.leaves, checked["content"], strict=True):
                place[at] = text

        return message, write


def as_message(view: dict[str, Any], target: dict[str, Any]) -> tuple[dict[str, Any], Write]:
    """``view``, a part of ``target``, walked as an assistant message.

    Given that role when it has none; the checked copy's fields go back into
    ``target``.
    """
    injected = view.get("role") is None
    walked = {**view, "role": "assistant"} if injected else view

    def write(checked: dict[str, Any]) -> None:
        target.update({k: v for k, v in checked.items() if not (injected and k == "role")})

    return walked, write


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
    writes: list[Write]
    unappliable: str | None
    refusal: str | None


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
        return _Read(None, [UnreadableReply()], [], None, refusal)
    pairs = api.reply(copy, sent)
    return _Read(copy, [m for m, _ in pairs], [w for _, w in pairs], _unappliable(copy), None)


def _finish(api: Api, reply: Any, read: _Read, result: GuardResult) -> Any:
    if read.refusal is not None:
        raise GuardrailUnavailableError(f"{api.path} {read.refusal}; it is not returned")
    if result.decision == "deny" or result.messages is None:
        denied = any(item.result.decision == "deny" for item in result.items)
        reasons = {entry.reason for entry in result.refused}
        if read.unappliable is not None and not denied and reasons == {read.unappliable}:
            raise GuardrailUnavailableError(
                f"{api.path} reply was not returned: {read.unappliable}"
            )
        raise Blocked(result)
    if result.decision == "allow":
        return reply
    assert read.copy is not None
    for write, checked in zip(read.writes, fresh(result.messages), strict=True):
        write(checked)
    try:
        rebuilt = type(reply).model_construct(**read.copy)
    except Exception:  # noqa: BLE001 - a redacted reply that cannot be rebuilt is not returned
        raise GuardrailUnavailableError(
            f"{api.path} reply was redacted and could not be rebuilt; it is not returned"
        ) from None
    # The SDKs set these on the reply they built, and both call them public.
    for name in _KEPT:
        kept = getattr(reply, name, None)
        if type(kept) is str:
            setattr(rebuilt, name, kept)
    return rebuilt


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
            result = await Guard._in_thread(
                guard._check_reply, read.messages, unappliable=read.unappliable
            )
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
        result = guard._check_reply(read.messages, unappliable=read.unappliable)
        return _finish(api, reply, read, result)

    return create_sync
