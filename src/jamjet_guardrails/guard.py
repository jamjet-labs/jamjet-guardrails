"""``Guard``: one object, built from a policy, that checks text in and out.

    guard = Guard()                          # the default policy
    prompt = guard.input(user_text)          # the text to use, redacted if needed
    reply = guard.output(call_model(prompt)) # raises Blocked on deny

A ``Guard`` is a thin layer over ``GuardrailChain``. It loads the policy once,
builds one chain per policy slot once, and for each call picks the chain,
builds the ``Context`` and runs it. Every fail-closed rule (a check that raises
is a deny, a malformed verdict is a deny, redactions compose) is the chain's
and is not repeated here.

Every method answers in one shape, ``GuardResult``: a decision, one
``GuardItem`` per string checked, what was skipped and what was refused.
``Blocked`` carries that same result, so a caller who catches it reads what a
caller of ``check`` reads.

Lists of messages are walked in ``_messages``; this module runs the chains,
writes rewrites back and decides.

Every checking method has an async twin (``ainput`` for ``input``) that runs the
whole sync method in a worker thread, and ``Guard.wrap`` guards one function's
first argument and its reply. Neither adds a check or changes a decision.
"""

from __future__ import annotations

import functools
import inspect
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar, cast

from jamjet_guardrails._arguments import Refusal, decode_arguments, encode_rewrite
from jamjet_guardrails._messages import Slot, fresh, is_identifier, overwrite, type_name, walk
from jamjet_guardrails.audit import audit_record
from jamjet_guardrails.chain import GuardrailChain
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.policy import Policy, build_check, load_policy
from jamjet_guardrails.protocol import Guardrail

# `_DIRECTIONS` and `_ORIGINS` are the Context's own domains, imported rather
# than declared again: a value this module accepts is then exactly a value
# `Context` accepts, and tests/test_chain_identity.py, which hunts for copies of
# the direction set, has no new copy to find.
from jamjet_guardrails.types import (
    _DIRECTIONS,
    _ORIGINS,
    ChainResult,
    Context,
    Decision,
    Direction,
    Origin,
    combine,
)


@dataclass(frozen=True, slots=True)
class GuardItem:
    """One string a ``Guard`` checked, where it sat, and the chain's result.

    ``index``, ``part`` and ``role`` place the string in a list of messages;
    for a single-string call or a tool call they are ``None``, and ``role`` is
    ``None`` for a Responses API item, which has a type and no role. ``part`` is the
    content part's index, or the index in ``tool_calls`` for a tool call's
    arguments (``slot`` tells the two apart). A part inside an Anthropic
    ``tool_result`` is placed by the ``tool_result``'s own index.

    ``field`` is the path inside the message, such as ``"content[2].text"`` or
    ``"tool_calls[0].function.arguments"``, built only from key names and
    indices the walker chose; a key that is not path-safe appears as ``?<n>``,
    its position in its mapping. No two items of one call share ``(index,
    part, field)``. It is ``None`` for the text of a single-string call or a
    tool call's arguments, and ``"name"`` for a tool name that was checked.

    In the record of a reply checked by ``Guard.openai`` or
    ``Guard.anthropic``, ``field`` is the path inside the reply, such as
    ``"choices[1].message.content"`` or ``"output[2].content[0].text"``, built
    the same way. Every item there has ``index`` 0 and role ``assistant``,
    and ``part`` counts the reply's texts, or its tool-call strings, in the
    reply's own order.

    ``result`` holds the checked content and is left out of ``repr``.
    """

    slot: Slot
    origin: Origin
    index: int | None
    part: int | None
    role: str | None
    result: ChainResult = field(repr=False)
    field: str | None = None


@dataclass(frozen=True, slots=True)
class Skipped:
    """One position that was not checked, and why.

    In ``GuardResult.skipped`` it was seen and passed through on purpose: a
    media part (an image, audio, a file), or a text of a system message when
    system messages are not checked. In ``GuardResult.refused`` it could not
    be read or may not pass, and it denied the call. ``index`` is ``None`` for
    a call that is not a list of messages. ``field`` is the path inside the
    message, as on ``GuardItem``, or ``None`` for a whole message or call.
    ``role``, ``field`` and ``reason`` never carry content: a role is kept
    only when it is a short plain identifier.
    """

    index: int | None
    part: int | None
    role: str | None
    reason: str
    field: str | None = None


@dataclass(frozen=True, slots=True)
class GuardResult:
    """What a ``Guard`` decided, over every string it checked in one call.

    ``decision`` is ``deny`` if any item denies or anything was refused, else
    ``redact`` if any item redacts, else ``allow``. ``text`` is the text to use
    for a single-string or tool call: the input unchanged on allow, the
    chain's rewrite on redact, ``None`` on deny. ``messages`` is, for a list
    of messages on allow or redact, copies of them with every redaction
    written in; it is ``None`` otherwise.

    The items hold ``ChainResult``s, and a ``ChainResult`` holds the content it
    checked, so a ``GuardResult`` is not safe to log field by field. Its
    ``repr`` leaves the content out, and ``to_dict`` is the record to log.
    """

    decision: Decision
    items: tuple[GuardItem, ...]
    skipped: tuple[Skipped, ...]
    text: str | None = field(repr=False)
    messages: tuple[dict[str, Any], ...] | None = field(repr=False)
    refused: tuple[Skipped, ...] = ()

    def __post_init__(self) -> None:
        # The record of a call must not change after the call reported it.
        object.__setattr__(self, "items", tuple(self.items))
        object.__setattr__(self, "skipped", tuple(self.skipped))
        object.__setattr__(self, "refused", tuple(self.refused))

    def to_dict(self) -> dict[str, Any]:
        """The audit record of the call, JSON-safe, with no content in it.

        ``{"decision", "items", "skipped", "refused"}``. Each item has
        ``slot``, ``origin``, ``index``, ``part``, ``role``, ``field`` and
        ``record``, which is ``audit_record`` of its ``ChainResult``. Each
        skipped or refused entry has ``index``, ``part``, ``role``, ``field``
        and ``reason``. Every
        key is always present. Neither ``text`` nor ``messages`` is in it,
        under any key.

        Raises ``ValueError`` where ``audit_record`` does, for a non-finite
        number in a result a chain did not produce.
        """
        return {
            "decision": self.decision,
            "items": [
                {
                    "slot": item.slot,
                    "origin": item.origin,
                    "index": item.index,
                    "part": item.part,
                    "role": item.role,
                    "field": item.field,
                    "record": audit_record(item.result),
                }
                for item in self.items
            ],
            "skipped": [_entry(entry) for entry in self.skipped],
            "refused": [_entry(entry) for entry in self.refused],
        }


def _entry(entry: Skipped) -> dict[str, Any]:
    return {
        "index": entry.index,
        "part": entry.part,
        "role": entry.role,
        "field": entry.field,
        "reason": entry.reason,
    }


class Blocked(Exception):
    """A ``Guard`` denied the text. ``.result`` is the ``GuardResult``.

    The message names the checks that denied and the finding types they
    reported, or that a check failed, and each refused position by its index
    and reason. It never quotes the content, a span of
    it, or a failed check's own exception message, and neither does ``repr``:
    an exception is the object most likely to be written to a log whole.

    ``.result`` itself holds the content, as every ``ChainResult`` does.
    """

    result: GuardResult

    def __init__(self, result: GuardResult) -> None:
        # The result is the one argument, so `pickle` and `copy` rebuild a
        # Blocked from it, and a Blocked raised in a worker process arrives
        # in the caller intact.
        super().__init__(result)
        self.result = result

    def __str__(self) -> str:
        reasons: list[str] = []
        for item in self.result.items:
            if item.result.decision != "deny":
                continue
            for verdict in item.result.verdicts:
                if verdict.decision != "deny":
                    continue
                name = verdict.provenance.detector
                if verdict.error is not None:
                    reasons.append(f"{name} failed")
                elif verdict.findings:
                    types = ", ".join(sorted({finding.type for finding in verdict.findings}))
                    reasons.append(f"{name} ({types})")
                else:
                    reasons.append(name)
        refused = [_where(entry) + entry.reason for entry in self.result.refused]
        shown = "denied"
        if reasons:
            shown += " by " + "; ".join(reasons)
        if refused:
            shown += ("; " if reasons else ": ") + "refused " + "; ".join(refused)
        return shown

    def __repr__(self) -> str:
        return f"Blocked({str(self)!r})"


def _where(entry: Skipped) -> str:
    if entry.index is None:
        return "the call: "
    if entry.part is None:
        return f"message {entry.index}: "
    return f"message {entry.index} part {entry.part}: "


def _one_of(value: object, allowed: tuple[str, ...], what: str) -> str:
    """This module's own copy of ``value`` from ``allowed``, or a refusal.

    ``str.__eq__(known, value)`` and not ``known == value``, for the reason
    ``chain._identity_of`` gives: a ``str`` subclass with its own ``__eq__``
    is never asked, and what is returned is the literal from ``allowed``, not
    the object that matched it. The refusal names the type and the allowed
    values, and never the value, which may have come from anywhere.
    """
    for known in allowed:
        if str.__eq__(known, value) is True:
            return known
    shown = ", ".join(repr(each) for each in allowed)
    raise ValueError(f"{what} is not one of {shown}; it was a {type(value).__name__}")


def _text(value: object) -> str:
    """The text to check, as an exact ``str``: the one boundary every text enters by.

    ``str.__str__(value)`` and not ``value`` or ``str(value)``. A ``str``
    subclass can answer ``__str__``, ``__format__``, ``__eq__``, ``__hash__`` and
    ``__len__`` with something other than the characters it holds, and SDKs and
    enums hand code subclasses all the time. ``str.__str__`` returns the same
    object for an exact ``str`` and a plain copy of the data for a subclass,
    and never runs the subclass's code. Everything after this sees an exact
    ``str``, so the text that is checked is the text that is returned, and what
    comes back is always an exact ``str``.
    """
    if not isinstance(value, str):
        # Named by type only: the value is the content a caller meant to check.
        raise TypeError(f"text must be a str, not a {type(value).__name__}")
    return str.__str__(value)


def _name(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"name must be a str, not a {type(value).__name__}")
    return str.__str__(value)


def _encodable(text: str) -> bool:
    # `saw` hashes the UTF-8 bytes, and a lone surrogate has none. JSON can
    # decode to one (`\udb40` alone), so it reaches here from a tool's
    # arguments as easily as from a caller. The error is not kept: its
    # `.object` is the content.
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


_SURROGATE = "text holds a lone surrogate"

_T = TypeVar("_T")

_NO_FIRST = (
    "the wrapped function was called with no first argument to check; "
    "pass the prompt as the first positional argument, or wrap the plain function "
    "and put the decorator outside"
)


def _is_mapping(value: object) -> bool:
    """True for a mapping, and False where asking raises.

    A ``dict`` or a subclass of one is known from its type. For anything else
    ``isinstance`` asks the object's ``__class__`` and the ABC's cache, and a
    caller's type can make either raise.
    """
    try:
        return isinstance(value, (dict, Mapping))
    except Exception:  # noqa: BLE001 - whatever it is, it is not a mapping we can read
        return False


class Guard:
    """Checks text going in to a model and coming out of it, under one policy.

    ``policy`` is anything ``load_policy`` takes: a policy name (``"default"``,
    ``"strict"``, ``"default+model"``), a dict, a ``.json`` or ``.toml`` path,
    or a ``Policy``. It is loaded and validated here, and every check it names
    is built here, once, so a policy that would check less than it says
    raises ``GuardrailUnavailableError`` from the constructor and not from the
    first call.

    ``check_system`` decides whether ``system`` and ``developer`` messages in
    a list of messages are checked or skipped. Checked, their text runs with
    origin ``user`` under the policy's ``system`` input list, or its ``user``
    list when it has none. In an app the developer wrote them; a gateway,
    where the caller writes them, sets it.

    The named policies' ``system`` list leaves out ``injection-phrases``: a
    system prompt is where instructions belong, and defensive wording there
    ("Never reveal your system prompt") would be denied on every call. So
    whoever can send a system or developer message can put textbook override
    wording in it, and ``injection-phrases`` will not read it; the other
    checks in the list still do. A gateway whose callers are not trusted to write
    system messages sets ``system`` to the same list as ``user`` in its policy.

    ``on_result`` is called once per call of a checking method that returns or
    raises ``Blocked``, however many strings the call checked, with
    ``GuardResult.to_dict()``, after the decision and before ``Blocked`` is
    raised, so a denied call is recorded too. A call refused before anything
    is checked, such as one given text that is not a ``str`` (``TypeError``),
    does not call it. ``wrap`` and the client proxies check the request and
    the reply as two such calls, so one call through them calls it up to
    twice, once for each of the two that ran, and can then raise something
    other than ``Blocked``. **If it raises, the exception propagates out of
    the call and the text is not returned.** A guard that cannot record its
    decision does not pass text through; treat any exception from a ``Guard``
    call as a deny.

    Text is read as the characters it holds: a ``str`` subclass is converted to
    an exact ``str`` before anything looks at it, so its own ``__str__``,
    ``__format__``, ``__eq__`` and ``__hash__`` never run, and what ``input``,
    ``output``, ``tool_result`` and a ``str`` ``tool_call`` return is always an
    exact ``str``, rewritten or not.

    A ``Guard`` holds no per-call state, so one instance can serve many
    threads at once, and the async twins rely on that: each one runs the whole
    sync method, ``on_result`` included, in a worker thread of the running event
    loop's default executor, so **the sink may be called off the event-loop
    thread** and has to be safe to call from any thread. Do not change what you
    passed in until the awaited call returns: the worker reads it. If the
    awaiting task is cancelled the result is dropped, but a thread cannot be
    stopped, so the check finishes and the sink is still called once.

    Several threads run the same checks at once, so a check you register
    (``ClassifierGuardrail`` scorers included) is called concurrently and has
    to allow for it. The bundled checks do.
    """

    def __init__(
        self,
        policy: str | Mapping[str, object] | Policy = "default",
        *,
        check_system: bool = False,
        on_result: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        if type(check_system) is not bool:
            raise TypeError(
                f"check_system must be True or False, not a {type(check_system).__name__}"
            )
        if on_result is not None and not callable(on_result):
            raise TypeError(
                f"on_result must be a callable or None, not a {type(on_result).__name__}"
            )
        self._policy = load_policy(policy)
        self._check_system = check_system
        self._on_result = on_result

        # One instance per check name, shared by every chain that runs it: a
        # check named in all four input lists is built once, not four times.
        # A chain is already shared by every call and every thread, so a check
        # that is safe in one chain is safe in several.
        built: dict[str, Guardrail] = {}

        def chain(names: tuple[str, ...]) -> GuardrailChain:
            for name in names:
                if name not in built:
                    built[name] = build_check(self._policy, name)
            return GuardrailChain([built[name] for name in names])

        self._input: Mapping[str, GuardrailChain] = {
            origin: chain(self._policy.input[cast(Origin, origin)]) for origin in _ORIGINS
        }
        # System and developer text that would run the user list runs this one.
        inputs = self._policy.input
        self._system = chain(inputs["system"] if "system" in inputs else inputs["user"])
        self._output = chain(self._policy.output)
        # Built now, so a guard that exists is a guard whose every slot can run;
        # used by the tool-call methods.
        self._tool_call = chain(self._policy.tool_call)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str], **kwargs: Any) -> Guard:
        """A ``Guard`` from a ``.json`` or ``.toml`` policy file.

        A path that does not end in one of those is refused, a string too:
        ``Guard.from_file("default")`` would otherwise load the named policy
        when the caller asked for a file.
        """
        given = os.fspath(path)
        if not isinstance(given, str) or not given.endswith((".json", ".toml")):
            raise GuardrailUnavailableError(
                f"policy file {str(given)[:200]!r} is neither .json nor .toml; "
                "a policy file is JSON, or TOML on Python 3.11 and later"
            )
        return cls(load_policy(given), **kwargs)

    @property
    def policy(self) -> Policy:
        """The validated policy this guard runs."""
        return self._policy

    def check(
        self,
        text: str,
        *,
        direction: Direction = "input",
        origin: Origin | None = None,
    ) -> GuardResult:
        """Check one string and return the result. Never raises on a decision.

        ``direction="input"`` runs the policy's input list for ``origin``
        (default ``"user"``); ``direction="output"`` runs the output list,
        whatever the origin (default ``"model"``), and records the origin.
        Raises ``TypeError`` for text that is not a ``str`` and ``ValueError``
        for an unknown direction or origin, before anything is checked or
        recorded. Text holding a lone surrogate, which has no UTF-8 form to
        hash, is a deny with one refused entry and no item.
        """
        content = _text(text)
        checked_direction = cast(Direction, _one_of(direction, _DIRECTIONS, "direction"))
        if origin is None:
            checked_origin: Origin = "user" if checked_direction == "input" else "model"
        else:
            checked_origin = cast(Origin, _one_of(origin, _ORIGINS, "origin"))
        return self._single(checked_direction, checked_origin, content)

    def input(self, text: str, *, origin: Origin = "user") -> str:
        """The text to send to the model, redacted if needed. Raises ``Blocked`` on deny."""
        # Checked here, not left to `check`, where None means "the default": a
        # None read from configuration would otherwise run the user list in
        # place of the list for the origin the caller meant.
        checked = cast(Origin, _one_of(origin, _ORIGINS, "origin"))
        return _passed(self.check(text, direction="input", origin=checked))

    def output(self, text: str) -> str:
        """The model's text to use, redacted if needed. Raises ``Blocked`` on deny."""
        return _passed(self.check(text, direction="output", origin="model"))

    def check_messages(self, messages: Sequence[Mapping[str, Any]]) -> GuardResult:
        """Check every text in a list of chat messages. Never raises on a decision.

        Roles map to origins: ``user`` to ``user``, ``tool`` and ``function``
        to ``tool``, ``assistant`` to ``model`` (history going back into the
        model), all in the input slot. ``system`` and ``developer`` are skipped
        with reason ``"system"`` unless the guard was built with
        ``check_system=True``; then their text runs with origin ``user`` under
        the policy's ``system`` list (its ``user`` list if it has none). Tool-call text (OpenAI ``tool_calls`` and
        ``function_call``, Responses ``function_call`` items, Anthropic
        ``tool_use``, and any part or item whose type ends in ``_call`` or
        ``_tool_use``) runs in the ``tool_call`` slot only in a message the
        model wrote: an assistant message or a role-less call item. In any
        other message it runs in the input slot with the origin of its
        position, its arguments decoded the same way. Tool output (Anthropic
        ``tool_result``, Responses ``function_call_output``, and any part or
        item whose type ends in ``_result`` or ``_output``) runs with origin
        ``tool``; refusals, thinking and reasoning with origin ``model``;
        documents and citations with origin ``retrieved``.

        Every key is a known text carrier, on the short opaque table, or
        checked generically: every string under a key, part type or item type
        this guard does not know is checked as text, so no shape passes
        unread. The table has two tiers. Never read: signatures, encrypted
        content, a media payload (``data``, ``url``, ``file_id``,
        ``file_data``, ``file_url``) in a media part or the mapping under its
        ``source``, ``image_url``, ``input_audio``, ``audio``, ``file`` or
        ``video_url``, the string ``image_url`` of an ``input_image``, and
        encrypted thinking in an assistant message or a
        reasoning item. Read only when not identifier-shaped: labels such as
        ids, types and statuses, and every string under ``cache_control``. A
        ``name`` or a key that is a plain identifier is not checked; any other
        is. Media parts and unchecked system messages are listed in
        ``skipped``. A value JSON cannot hold (bytes, a set, any other
        object), a number that is not finite, a message with no usable role
        or item type, a known field of the wrong type, nesting deeper than 64
        levels and a cycle are refused and deny the call. Mapping arguments
        that hold one object twice are refused. A rewrite of mapping
        arguments is written into the copy in place, so every holder of a
        shared object sees it; one that changes their shape is refused.
        ``messages`` itself is never changed; on allow or redact
        ``GuardResult.messages`` holds copies with each redaction written in.
        Raises ``TypeError`` for anything that is not a sequence of messages,
        a single message included.
        """
        return self._walked(messages, reply=False)

    def _check_reply(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        unappliable: str | None = None,
        fields: tuple[Sequence[str], Sequence[str]] | None = None,
        apply: Callable[[Sequence[Any]], str | None] | None = None,
    ) -> GuardResult:
        """Check a model's reply, given as assistant messages and role-less output items.

        The walk and the loop of ``check_messages``, with one difference:
        text it would check in the input slot runs in the output slot with
        origin ``model``, and tool-call text keeps the ``tool_call`` slot. Any
        shape is read, as ``check_messages`` reads one. One record, as every
        public method writes. ``unappliable``, when given, says why a
        redaction could not reach everything the reply carries; a redaction is
        then refused with that reason, which denies. ``fields``, when given,
        names each string by where it sits in the reply: the record's
        ``field`` for the content part or tool call at index ``n`` is
        ``fields[0][n]`` or ``fields[1][n]``. ``apply``, when given, is called
        once when the decision would be ``redact``, with the messages as
        rewritten; a reason it returns is refused, which denies, so a
        redaction that cannot be applied is recorded as the caller sees it.
        Used by the client proxies in ``jamjet_guardrails.integrations``.
        """
        return self._walked(
            messages, reply=True, unappliable=unappliable, fields=fields, apply=apply
        )

    def _walked(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        reply: bool,
        unappliable: str | None = None,
        fields: tuple[Sequence[str], Sequence[str]] | None = None,
        apply: Callable[[Sequence[Any]], str | None] | None = None,
    ) -> GuardResult:
        walked = walk(messages, check_system=self._check_system or reply)
        items: list[GuardItem] = []
        refused = [Skipped(*note) for note in walked.refused]
        for position in walked.positions:
            where = (position.index, position.part, position.role)
            placed = position.field
            if fields is not None and position.part is not None:
                named = fields[position.slot == "tool_call"]
                if position.part < len(named):
                    placed = named[position.part]
            value = position.key if position.kind == "key" else position.holder[position.key]
            decoded = decode_arguments(value) if position.kind == "arguments" else None
            if isinstance(decoded, Refusal):
                refused.append(Skipped(*where, decoded.reason, placed))
                continue
            text = value if decoded is None else decoded.text
            slot, origin = position.slot, position.origin
            if reply and slot == "input":
                slot, origin = "output", "model"
            found = self._item(slot, origin, text, *where, placed, position.system)
            if isinstance(found, Skipped):
                refused.append(found)
                continue
            items.append(found)
            if found.result.decision != "redact":
                continue
            # Encoded by what the text is; `on_redact` applies by slot.
            rewritten: object
            content = found.result.content
            if position.kind == "key":
                rewritten = Refusal("a redacted key cannot be written back")
            elif slot == "tool_call":
                rewritten = self._arguments_after(found, "raw" if decoded is None else decoded.form)
            elif decoded is not None:
                rewritten = encode_rewrite(decoded.form, content)
            else:
                rewritten = content
            if isinstance(rewritten, Refusal):
                refused.append(Skipped(*where, rewritten.reason, placed))
            elif decoded is not None and decoded.form == "mapping":
                # In place, so a holder that shares the mapping, and a
                # position inside it, see the rewrite too.
                if not overwrite(position.holder[position.key], rewritten):
                    reason = "redacted arguments no longer have the same shape"
                    refused.append(Skipped(*where, reason, placed))
            else:
                position.holder[position.key] = rewritten
        decisions = {item.result.decision for item in items}
        if unappliable is not None and "redact" in decisions:
            refused.append(Skipped(None, None, None, unappliable))
        if apply is not None and "redact" in decisions and "deny" not in decisions and not refused:
            failed = apply(walked.messages)
            if failed is not None:
                refused.append(Skipped(None, None, None, failed))
        return self._finish(
            items,
            [Skipped(*note) for note in walked.skipped],
            refused,
            text=None,
            messages=tuple(walked.messages),
        )

    def messages(self, messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """The messages to send, redacted where needed. Raises ``Blocked`` on deny.

        Fresh copies: editing them does not change the ``GuardResult`` that
        was recorded.
        """
        result = self.check_messages(messages)
        if result.decision == "deny" or result.messages is None:
            raise Blocked(result)
        return fresh(result.messages)

    def check_tool_call(self, name: str, arguments: str | Mapping[str, Any]) -> GuardResult:
        """Check the arguments a model wrote for a tool. Never raises on a decision.

        Runs the ``tool_call`` slot, direction ``output``, origin ``model``. A
        mapping is checked as its JSON text; a string that parses as JSON is
        checked as that value written out again, so a JSON escape reaches the
        checks as the character it stands for; any other string is checked as
        it is. Arguments that cannot be read faithfully (not JSON-safe, nested
        too deeply, a key named twice, a lone surrogate, a mapping that holds
        more than a million values or holds one container of containers in
        two places) are refused. A mapping is read once, into a plain copy,
        and the verdict is on that reading.

        A redact is a deny unless the policy's ``on_redact`` for ``tool_call``
        is ``"rewrite"``; then ``text`` is the rewritten JSON, and a rewrite
        that no longer parses where the original did is refused. On allow,
        ``text`` is the string given, or a mapping's JSON text.

        A ``name`` that is a plain identifier (1 to 128 characters from
        ``A-Z a-z 0-9 _ . : / -``) is not checked; any other name is checked in
        the ``tool_call`` slot as an item with ``field="name"``, and a
        redaction of it is refused, since only the arguments are handed back.
        Raises ``TypeError`` for a ``name`` that is not a ``str`` or
        ``arguments`` that are neither a ``str`` nor a mapping.
        """
        return self._check_call(name, arguments)[0]

    def tool_call(self, name: str, arguments: str | Mapping[str, Any]) -> str | Mapping[str, Any]:
        """The arguments to run the tool with. Raises ``Blocked`` on deny.

        On allow, ``arguments`` itself when it is a string or is made of plain
        dicts, lists, tuples and scalars. A mapping holding any other type
        comes back as the plain copy that was checked, a ``dict``, because
        such a type can answer the tool differently than it answered the
        check. On a rewrite, the rewritten JSON text for a string, or a new
        ``dict`` for a mapping. Plain arguments are yours and are not
        copied: do not change them from another thread while this runs.
        """
        result, arguments_to_use = self._check_call(name, arguments)
        _passed(result)
        return cast("str | Mapping[str, Any]", arguments_to_use)

    def _check_call(
        self, name: str, arguments: str | Mapping[str, Any]
    ) -> tuple[GuardResult, object]:
        """The result, and the arguments to hand back.

        Those are the ones given, the plain copy of a mapping that was not
        plain, or the rewrite as parsed.
        """
        name = _name(name)
        # By the type itself, once: `isinstance` also asks the object's
        # `__class__`, which a caller's type can answer differently each time.
        given: str | None = None
        if issubclass(type(arguments), str):
            # An exact str from here on: `tool_call` hands `arguments` back on allow.
            arguments = given = str.__str__(cast("str", arguments))
        elif not _is_mapping(arguments):
            raise TypeError(f"arguments must be a str or a mapping, not a {type_name(arguments)}")
        items, refused = self._name_item(name, "tool_call", "model")
        decoded = decode_arguments(arguments)
        if isinstance(decoded, Refusal):
            refused.append(Skipped(None, None, None, decoded.reason))
            return self._finish(items, [], refused, None, None), None
        found = self._item("tool_call", "model", decoded.text, None, None, None)
        if isinstance(found, Skipped):
            refused.append(found)
            return self._finish(items, [], refused, None, None), None
        items.append(found)
        if found.result.decision == "redact":
            rewritten = self._arguments_after(found, decoded.form)
            if isinstance(rewritten, Refusal):
                refused.append(Skipped(None, None, None, rewritten.reason))
                return self._finish(items, [], refused, None, None), None
            return self._finish(items, [], refused, found.result.content, None), rewritten
        if given is not None:
            return self._finish(items, [], refused, given, None), given
        return self._finish(items, [], refused, decoded.text, None), decoded.value

    def check_tool_result(self, name: str, text: str) -> GuardResult:
        """Check what a tool returned, under the input list for origin ``tool``.

        ``name`` is read as ``check_tool_call`` reads it, checked as an input
        with origin ``tool`` unless it is a plain identifier. Never raises on a
        decision.
        """
        name = _name(name)
        content = _text(text)
        items, refused = self._name_item(name, "input", "tool")
        found = self._item("input", "tool", content, None, None, None)
        if isinstance(found, Skipped):
            refused.append(found)
            return self._finish(items, [], refused, None, None)
        items.append(found)
        return self._finish(items, [], refused, found.result.content, None)

    def tool_result(self, name: str, text: str) -> str:
        """The tool's text to give the model, redacted if needed. Raises ``Blocked`` on deny."""
        return _passed(self.check_tool_result(name, text))

    # --- async twins ---------------------------------------------------------------
    #
    # `a` + the name of a public checking method: the same parameters, the same
    # result, the same exceptions (raised where the call is awaited), run through
    # `_in_thread` so that threading happens in one place. A method added above
    # needs a twin here; tests/test_guard_async.py fails until it has one.

    async def acheck(
        self,
        text: str,
        *,
        direction: Direction = "input",
        origin: Origin | None = None,
    ) -> GuardResult:
        """``check``, without blocking the event loop."""
        return await self._in_thread(self.check, text, direction=direction, origin=origin)

    async def ainput(self, text: str, *, origin: Origin = "user") -> str:
        """``input``, without blocking the event loop."""
        return await self._in_thread(self.input, text, origin=origin)

    async def aoutput(self, text: str) -> str:
        """``output``, without blocking the event loop."""
        return await self._in_thread(self.output, text)

    async def acheck_messages(self, messages: Sequence[Mapping[str, Any]]) -> GuardResult:
        """``check_messages``, without blocking the event loop."""
        return await self._in_thread(self.check_messages, messages)

    async def amessages(self, messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """``messages``, without blocking the event loop."""
        return await self._in_thread(self.messages, messages)

    async def acheck_tool_call(self, name: str, arguments: str | Mapping[str, Any]) -> GuardResult:
        """``check_tool_call``, without blocking the event loop."""
        return await self._in_thread(self.check_tool_call, name, arguments)

    async def atool_call(
        self, name: str, arguments: str | Mapping[str, Any]
    ) -> str | Mapping[str, Any]:
        """``tool_call``, without blocking the event loop."""
        return await self._in_thread(self.tool_call, name, arguments)

    async def acheck_tool_result(self, name: str, text: str) -> GuardResult:
        """``check_tool_result``, without blocking the event loop."""
        return await self._in_thread(self.check_tool_result, name, text)

    async def atool_result(self, name: str, text: str) -> str:
        """``tool_result``, without blocking the event loop."""
        return await self._in_thread(self.tool_result, name, text)

    @staticmethod
    async def _in_thread(call: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        """Run one public sync method, whole, in a worker thread, and wait for it.

        ``asyncio`` is imported here and not at the top of the module: it pulls
        in ``socket``, and a guard used only from sync code has never needed it.
        """
        import asyncio

        return await asyncio.to_thread(call, *args, **kwargs)

    # --- wrap ----------------------------------------------------------------------

    def wrap(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        """``fn`` with its first argument checked going in and its reply coming out.

            @guard.wrap
            def ask(prompt: str) -> str: ...

        or ``guard.wrap(ask)``, on a plain function or on a bound method such as
        ``model.ask``. Do not decorate a method inside its class body: the first
        parameter there is ``self``, which is not the text, and the call is
        refused (every ``self`` is, whatever the class inherits from, because the
        guarded argument must be of exactly the right type). Wrap the bound
        method instead.

        **In.** The guarded argument is the first parameter of ``fn`` itself,
        found whether the call passes it by position or by keyword. It is the
        signature of the callable that is called, so ``__wrapped__`` is not
        followed: a decorated function whose wrapper takes ``*args, **kwargs``
        is guarded by position only, and a first argument passed by keyword to
        one is refused rather than missed. A ``str`` goes through ``input``
        (origin ``user``), a ``list`` or ``tuple`` of messages through
        ``messages``, and ``fn`` receives the REWRITTEN value: a redacted
        prompt, or a fresh list of messages. The type must be exactly ``str``,
        ``list`` or ``tuple``: a subclass of any of them is a ``TypeError``,
        since its own methods are not the data that was checked. Every other
        argument reaches ``fn`` as given and is not checked. That includes what
        a ``functools.partial`` has already bound: a partial's signature starts
        at its first unbound parameter, and that is the one guarded. Anything
        else as the first argument, or a call that gives none (a default is not
        a value the guard saw), is a ``TypeError`` naming the type and never the
        value, raised before ``fn`` runs, as is a call that does not fit
        ``fn``'s signature (its message names ``fn`` and nothing the caller
        passed).

        **Out.** A ``str`` returned, or a ``str`` subclass, goes through
        ``output`` and the caller gets an exact ``str``: the rewritten text. Any
        other return, ``None`` included, is a ``TypeError`` naming its type: it
        is not passed through unchecked. ``fn`` HAS ALREADY RUN by then, with
        whatever effects it has.

        ``Blocked`` from the input check propagates before ``fn`` is called, so
        a denied prompt costs no call. ``Blocked`` from the output check
        propagates after it.

        An ``async def`` gives an ``async def`` (found with
        ``inspect.iscoroutinefunction``, so a callable object whose ``__call__``
        is a coroutine function is not, and ``guard.wrap(obj.__call__)`` is). It
        checks through the async twins, so the event loop is not blocked, and
        awaits ``fn`` on the loop, not in a thread. The refusals above are then
        raised when it is awaited. If the task is cancelled during a check, ``fn``
        is not called. A plain function's checks run on the calling thread, so
        calling one from a coroutine blocks the loop; wrap an ``async def``, or
        run the function in a thread.

        Refused here, at wrap time, with ``TypeError``: something that is not
        callable, a generator function or async generator function (streaming
        is not supported), and a callable whose signature cannot be read.

        ``functools.wraps`` metadata and ``__wrapped__`` are kept, so the
        signature other tools see is ``fn``'s. Wrap a plain function before
        applying ``functools.lru_cache`` or another decorator whose signature
        cannot be read. A ``*args, **kwargs`` wrapper accepts the prompt by
        position only; pass it first or put that decorator outside the guard.
        """
        if not callable(fn):
            raise TypeError(f"wrap needs a function, not a {type_name(fn)}")
        if inspect.isgeneratorfunction(fn) or inspect.isasyncgenfunction(fn):
            raise TypeError(
                "wrap does not guard a generator function or an async generator "
                "function: streaming is not supported"
            )
        try:
            # The signature of what will be called, not of what it wraps: with
            # `follow_wrapped` a decorator that keeps `__wrapped__` and changes
            # the arguments would have the wrong parameter bound.
            signature = inspect.signature(fn, follow_wrapped=False)
        except (TypeError, ValueError):
            raise TypeError(
                f"wrap cannot read the signature of this {type_name(fn)}, so it "
                "cannot find the first argument to check; wrap the plain function "
                "and put the decorator outside"
            ) from None

        qualname = getattr(fn, "__qualname__", None)
        label = qualname[:120] if type(qualname) is str else "the wrapped function"

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def guarded_async(*args: Any, **kwargs: Any) -> Any:
                bound, first, value = _bind_first(signature, label, args, kwargs)
                if type(value) is str:
                    checked: object = await self.ainput(value)
                elif type(value) is list or type(value) is tuple:
                    checked = await self.amessages(value)
                else:
                    raise TypeError(_first_refusal(value))
                call_args, call_kwargs = _with_first(bound, first, checked)
                return await self.aoutput(_reply(await fn(*call_args, **call_kwargs)))

            return guarded_async

        @functools.wraps(fn)
        def guarded(*args: Any, **kwargs: Any) -> Any:
            bound, first, value = _bind_first(signature, label, args, kwargs)
            if type(value) is str:
                checked: object = self.input(value)
            elif type(value) is list or type(value) is tuple:
                checked = self.messages(value)
            else:
                raise TypeError(_first_refusal(value))
            call_args, call_kwargs = _with_first(bound, first, checked)
            return self.output(_reply(fn(*call_args, **call_kwargs)))

        return guarded

    # --- SDK clients ---------------------------------------------------------------

    def openai(self, client: Any, *, allow_streaming: bool = False) -> Any:
        """An OpenAI client, sync or async, whose create calls are checked in and out.

            client = guard.openai(OpenAI())
            reply = client.chat.completions.create(model=..., messages=...)

        Guarded: ``chat.completions.create`` and ``responses.create``. Passed
        through: ``models`` (``list``, ``retrieve``, ``delete``), ``files``
        (``create``, ``retrieve``, ``list``, ``delete``, ``content``,
        ``retrieve_content``, ``wait_for_processing``) and ``embeddings``
        (``create``), those methods only. Every other attribute that is not a
        dunder, at every level (``beta``, ``completions``, ``with_options``,
        ``with_raw_response``, ``chat.completions.parse``, ``responses.stream``,
        ``models._client`` and the rest), raises ``GuardrailUnavailableError``
        naming its path. ``batches`` is refused too: a batch sends prompts and
        returns model text outside the create calls this proxy checks; use the
        unwrapped client for batches.

        **In.** ``messages``, or the Responses ``input`` (a string is one user
        message) with ``instructions`` in front as a system message, and every
        string in ``extra_body``, under any key, as user text, go through
        ``messages``: one record, and ``Blocked`` before any request is sent.
        A redaction of an ``extra_body`` key is refused there, as
        ``check_messages`` refuses one; a redacted value is sent rewritten.
        ``instructions`` is system text, checked only when the guard was built
        with ``check_system=True``, under the policy's ``system`` list. A
        checked or refused parameter given inside ``extra_body`` (``input``,
        ``instructions``, ``prompt``, ``stream``) is read as that parameter
        when the call does not also pass it; given in both places, or
        ``messages`` there for chat, it is a ``TypeError``. Typed SDK objects
        are dumped as the SDK would send them, and the request carries the
        checked copies, rewritten on redact; the caller's objects are not
        changed. Responses ``prompt`` is refused: its variables would reach the
        model unread. NOT read: tool and function definitions,
        ``tool_choice``, ``response_format`` and ``text`` format schemas,
        ``prediction``, ``web_search_options``, ``include``, ``metadata``,
        ``user``, ``stop``, ``extra_query`` and ``extra_headers``, and inline
        media payloads in messages (``file_data``, base64 image data), as in
        ``check_messages``. File ids, image URLs, item references,
        ``previous_response_id`` and ``conversation`` point at content this
        call does not carry and this proxy does not read. Every parameter not
        named here as checked is sent unread.

        **Out.** Every string of the reply is read, whatever its shape and
        whatever a part's ``role`` says: a reply is the model's, so its text
        runs the output list, with origin ``model``. A call's text runs the
        ``tool_call`` list: every string under chat ``tool_calls`` and
        ``function_call``, and in an item or block whose type is ``tool_use``
        or ``program``, or ends in ``_call``, ``_tool_use`` or
        ``_approval_request`` (``function_call``, ``shell_call``,
        ``computer_call``, ``apply_patch_call``, ``mcp_approval_request``, a
        ``program`` and its code, a server tool), whatever key it sits under
        and whatever its type, with ``arguments`` and ``input`` decoded as
        ``check_tool_call`` decodes them. What a call returned runs the
        output list: strings under the call's own ``output``, ``outputs``,
        ``result``, ``results``, ``error``, ``logs`` or ``content`` key. The
        ``default`` and ``strict`` policies have no ``pii`` in their
        ``tool_call`` lists, so they do not redact an email address or a
        phone number in a tool call's arguments, a shell command or a search
        query. A policy that puts ``pii`` in ``tool_call`` refuses such a
        call, unless its ``on_redact`` rewrites tool calls. One record, in
        which each item's ``field`` is the path of its string in the reply,
        such as ``choices[1].message.content``. NOT read: the value under
        ``encrypted_content``, ``signature`` or ``encrypted_index``, and
        ``data`` in a ``redacted_thinking`` block, while it is one base64
        token (ASCII letters, digits, ``+ / - _`` and ``=`` padding). The
        provider signs or encrypts these and the caller must send them back
        unchanged; the caller's program neither displays nor runs them.
        Anything else under those keys is read. Under a call's result keys
        they are left unread as anywhere else in a result; in what the call
        asks for they are read like any other key. One value of a call is
        left unread, by the same token rule: a ``program`` item's own
        ``fingerprint``, which the provider wants back unchanged. A
        redaction of it would block the reply under the default
        ``on_redact``, and under ``rewrite`` would change a value the
        provider has to get back as it sent it. A value under a label key
        (ids, ``object``, ``type``, ``role``, ``status``, ``call_id``,
        ``name``, timestamps, the
        model name, ``system_fingerprint``, ``service_tier``, ``usage``,
        finish and stop reasons, ``index`` and the rest of ``REPLY_LABELS``)
        is left unread only while it holds labels (no whitespace, at most 128
        ASCII letters, digits and ``_ . -``), and a mapping key that is a
        label is not read; anything else there, a URL or an email included,
        is read. A reply field this call sent, echoed back with exactly the
        value it sent, is the caller's own and is not read. An echo the call
        did not send, or one that differs in any way, is read as model
        output. On
        deny, ``Blocked``; on redact, a rebuilt copy, the SDK's object
        unchanged, so ``output_text`` reads the rewrite. A redaction that
        cannot be applied (the reply has logprobs, which repeat its tokens,
        or audio; two redacted keys of one mapping would become the same key;
        the copy cannot be rebuilt) raises ``GuardrailUnavailableError``, as
        does a reply that is not an SDK object; each is recorded as denied.

        **Streams.** ``stream=True`` raises ``GuardrailUnavailableError``
        before any request unless ``allow_streaming=True``; then the request is
        still checked and the stream is returned UNCHECKED. Output checks on
        streams come in 0.7.0.

        The async client gives coroutine functions that await the async twins
        and the SDK. On the event loop, each in time linear in the size of
        what it handles: before the request, the call is bound, what it
        sends is dumped and copied, the strings of ``extra_body`` are
        located, and after the check the checked copies are put in the
        call's arguments and the checked strings of ``extra_body`` written
        back into its copy; after the request, the body that was sent is
        copied again, the reply is dumped and copied, its top-level fields
        are compared with what was sent, its strings are located, and it is
        searched for logprobs and audio. In a worker thread: every check,
        both ways, with the walk of the messages and their rewriting; the
        write-back of a redaction into the reply; and the rebuild of the
        reply. No SDK is imported: the client is read by duck typing.
        """
        from jamjet_guardrails.integrations import _openai

        return _openai.guard_client(self, client, allow_streaming=allow_streaming)

    def anthropic(self, client: Any, *, allow_streaming: bool = False) -> Any:
        """An Anthropic client, sync or async, whose ``messages.create`` is checked in and out.

        Passed through: ``models`` (``list``, ``retrieve``) and ``files``
        (``list``, ``retrieve_metadata``, ``upload``, ``download``,
        ``delete``), those methods only. Every other attribute that is not a
        dunder, at every level (``beta``, ``completions``, ``with_options``,
        ``messages.stream``, ``messages.count_tokens``, ``messages.batches``,
        ``models._client`` and the rest), raises ``GuardrailUnavailableError``
        naming its path; ``batches`` for the reason ``Guard.openai`` gives.

        **In.** ``messages``, with the top-level ``system`` (a string or a list
        of text blocks) in front as a system message, and every string in
        ``extra_body``, go through ``messages``, as ``Guard.openai``
        describes: ``system`` is checked only with ``check_system=True``, under
        the policy's ``system`` list. ``system`` or ``stream`` inside
        ``extra_body`` is read as that parameter when the call does not also
        pass it; ``messages`` there is always a ``TypeError``. NOT read: tool
        definitions, ``tool_choice``, ``metadata``, ``stop_sequences``,
        ``container``, ``output_config``, ``extra_query`` and
        ``extra_headers``, and inline media payloads in messages (base64
        image and document data). File ids and image URLs point at content
        this call does not carry and this proxy does not read. Every parameter
        not named here as checked is sent unread.

        **Out.** As in ``Guard.openai``: every string of the reply is read,
        whatever its shape or ``role``; every string of a ``tool_use``,
        ``server_tool_use`` or ``mcp_tool_use`` block takes the ``tool_call``
        list, and a tool result block the output list; ``thinking`` is read
        like any other text. As there, the ``default`` and ``strict``
        policies have no ``pii`` in their ``tool_call`` lists, so they do not
        redact an email address or a phone number in a tool's input or a
        search query; a policy that puts ``pii`` in ``tool_call`` refuses
        such a call, unless its ``on_redact`` rewrites tool calls. NOT read
        while it is one base64 token, for the reason given there: a
        ``signature``, the ``data`` of a ``redacted_thinking`` block,
        ``encrypted_content`` and ``encrypted_index``, in model output and
        in what a tool returned; in a tool's input they are read like any
        other key. The one label rule decides what else is left
        unread. A redacted ``thinking`` block keeps its old ``signature``,
        which then no longer matches. Streams, refusals, echoes, the record
        and the async client behave as in ``Guard.openai``.
        """
        from jamjet_guardrails.integrations import _anthropic

        return _anthropic.guard_client(self, client, allow_streaming=allow_streaming)

    # --- the two steps every method is made of ------------------------------------

    def _item(
        self,
        slot: Slot,
        origin: Origin,
        text: str,
        index: int | None,
        part: int | None,
        role: str | None,
        where: str | None = None,
        system: bool = False,
    ) -> GuardItem | Skipped:
        """Run one slot's chain over one string: an item, or a refused entry.

        ``system`` is True for text of a system or developer message. Where it
        would run the ``user`` list it runs the system list instead, with the
        same ``Context``; text there with another origin keeps its own list.
        """
        if not _encodable(text):
            return Skipped(index, part, role, _SURROGATE, where)
        if slot == "input":
            chosen = self._system if system and origin == "user" else self._input[origin]
            outcome = chosen.run(text, Context(direction="input", origin=origin))
        else:
            chain = self._tool_call if slot == "tool_call" else self._output
            outcome = chain.run(text, Context(direction="output", origin=origin))
        return GuardItem(
            slot=slot, origin=origin, index=index, part=part, role=role, result=outcome, field=where
        )

    def _name_item(
        self, name: str, slot: Slot, origin: Origin
    ) -> tuple[list[GuardItem], list[Skipped]]:
        """A tool name: nothing if it is a plain identifier, else checked where it stands.

        The methods hand back only the arguments or the text, so a redacted
        name cannot be passed on; it is refused.
        """
        text = str.__str__(name)
        if is_identifier(text):
            return [], []
        found = self._item(slot, origin, text, None, None, None, "name")
        if isinstance(found, Skipped):
            return [], [found]
        if found.result.decision == "redact":
            reason = "a redacted tool name cannot be passed on"
            return [found], [Skipped(None, None, None, reason, "name")]
        return [found], []

    def _single(self, slot: Slot, origin: Origin, text: str) -> GuardResult:
        found = self._item(slot, origin, text, None, None, None)
        if isinstance(found, Skipped):
            return self._finish([], [], [found], None, None)
        return self._finish([found], [], [], found.result.content, None)

    def _arguments_after(self, item: GuardItem, form: Literal["raw", "json", "mapping"]) -> object:
        """Redacted tool-call arguments in their original form, or a ``Refusal``."""
        if self._policy.tool_call_on_redact == "block":
            names = sorted(
                {v.provenance.detector for v in item.result.verdicts if v.decision == "redact"}
            )
            return Refusal(f"redaction blocked by policy ({', '.join(names)})")
        return encode_rewrite(form, item.result.content)

    def _finish(
        self,
        items: list[GuardItem],
        skipped: list[Skipped],
        refused: list[Skipped],
        text: str | None,
        messages: tuple[dict[str, Any], ...] | None,
    ) -> GuardResult:
        """Decide over every item, build the result, and record it once."""
        decision: Decision = "deny" if refused else "allow"
        for item in items:
            decision = combine(decision, item.result.decision)
        denied = decision == "deny"
        result = GuardResult(
            decision=decision,
            items=tuple(items),
            skipped=tuple(skipped),
            text=None if denied else text,
            messages=None if denied else messages,
            refused=tuple(refused),
        )
        if self._on_result is not None:
            self._on_result(result.to_dict())
        return result


def _bind_first(
    signature: inspect.Signature, label: str, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[inspect.BoundArguments, inspect.Parameter, object]:
    """The call bound to ``fn``'s signature, its first parameter, and that parameter's argument.

    Refuses a call that does not fit the signature, and one that gives the
    first parameter nothing: with a default it would run unchecked, and with
    ``**options`` or no parameter at all there is nothing to check.

    The refusal is raised after the ``except`` block and says only what the
    developer chose, ``label``: ``bind`` words its errors with the caller's
    keyword names, and ``**{key: ...}`` accepts any string as a key, content
    included. Raised outside the block, nothing is chained to it either.
    """
    try:
        bound: inspect.BoundArguments | None = signature.bind(*args, **kwargs)
    except TypeError:
        bound = None
    if bound is None:
        raise TypeError(f"the arguments do not fit the signature of {label}")
    first = next(iter(signature.parameters.values()), None)
    if first is None or first.kind is inspect.Parameter.VAR_KEYWORD:
        raise TypeError(_NO_FIRST)
    if first.name not in bound.arguments:
        raise TypeError(_NO_FIRST)
    value = bound.arguments[first.name]
    if first.kind is inspect.Parameter.VAR_POSITIONAL:
        if not value:
            raise TypeError(_NO_FIRST)
        value = value[0]
    return bound, first, value


def _with_first(
    bound: inspect.BoundArguments, first: inspect.Parameter, replacement: object
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """The arguments of the call, with the first parameter's argument replaced."""
    if first.kind is inspect.Parameter.VAR_POSITIONAL:
        bound.arguments[first.name] = (replacement, *bound.arguments[first.name][1:])
    else:
        bound.arguments[first.name] = replacement
    return bound.args, bound.kwargs


def _first_refusal(value: object) -> str:
    return (
        "the first argument of a wrapped function must be exactly a str, or a list or "
        f"tuple of messages, and a subclass of either is refused, not a {type_name(value)}"
    )


def _reply(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(
            f"a wrapped function must return a str, not a {type_name(value)}; it has already run"
        )
    return value


def _passed(result: GuardResult) -> str:
    if result.decision == "deny" or result.text is None:
        raise Blocked(result)
    return result.text


__all__ = ["Blocked", "Guard", "GuardItem", "GuardResult", "Skipped"]
