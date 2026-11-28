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
``GuardItem`` per string checked, and what was skipped. ``Blocked`` carries
that same result, so a caller who catches it reads what a caller of ``check``
reads.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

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
)

Slot = Literal["input", "output", "tool_call"]


@dataclass(frozen=True, slots=True)
class GuardItem:
    """One string a ``Guard`` checked, where it sat, and the chain's result.

    ``index``, ``part`` and ``role`` place the string in a list of messages;
    for a single-string call they are ``None``.
    """

    slot: Slot
    origin: Origin
    index: int | None
    part: int | None
    role: str | None
    result: ChainResult


@dataclass(frozen=True, slots=True)
class Skipped:
    """One part of a list of messages that was not checked, and why."""

    index: int
    part: int | None
    role: str | None
    reason: str


@dataclass(frozen=True, slots=True)
class GuardResult:
    """What a ``Guard`` decided, over every string it checked in one call.

    ``decision`` is the most restrictive decision of the items. ``text`` is the
    text to use for a single-string call: the input unchanged on allow, the
    chain's rewrite on redact, ``None`` on deny. ``messages`` is ``None`` for a
    single-string call.

    The items hold ``ChainResult``s, and a ``ChainResult`` holds the content it
    checked, so a ``GuardResult`` is not safe to log as it is. ``to_dict`` is.
    """

    decision: Decision
    items: tuple[GuardItem, ...]
    skipped: tuple[Skipped, ...]
    text: str | None
    messages: tuple[Mapping[str, Any], ...] | None

    def __post_init__(self) -> None:
        # The record of a call must not change after the call reported it.
        object.__setattr__(self, "items", tuple(self.items))
        object.__setattr__(self, "skipped", tuple(self.skipped))

    def to_dict(self) -> dict[str, Any]:
        """The audit record of the call, JSON-safe, with no content in it.

        ``{"decision", "items", "skipped"}``. Each item has ``slot``,
        ``origin``, ``index``, ``part``, ``role`` and ``record``, which is
        ``audit_record`` of its ``ChainResult``. Each skipped entry has
        ``index``, ``part``, ``role`` and ``reason``. Every key is always
        present. Neither ``text`` nor ``messages`` is in it, under any key.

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
                    "record": audit_record(item.result),
                }
                for item in self.items
            ],
            "skipped": [
                {
                    "index": entry.index,
                    "part": entry.part,
                    "role": entry.role,
                    "reason": entry.reason,
                }
                for entry in self.skipped
            ],
        }


class Blocked(Exception):
    """A ``Guard`` denied the text. ``.result`` is the ``GuardResult``.

    The message names the checks that denied and the finding types they
    reported, or that a check failed. It never quotes the content, a span of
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
        if not reasons:
            return "denied"
        return "denied by " + "; ".join(reasons)

    def __repr__(self) -> str:
        return f"Blocked({str(self)!r})"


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
    if not isinstance(value, str):
        # Named by type only: the value is the content a caller meant to check.
        raise TypeError(f"text must be a str, not a {type(value).__name__}")
    return value


class Guard:
    """Checks text going in to a model and coming out of it, under one policy.

    ``policy`` is anything ``load_policy`` takes: a policy name (``"default"``,
    ``"strict"``, ``"default+model"``), a dict, a ``.json`` or ``.toml`` path,
    or a ``Policy``. It is loaded and validated here, and every check it names
    is built here, once, so a policy that would check less than it says
    raises ``GuardrailUnavailableError`` from the constructor and not from the
    first call.

    ``check_system`` is stored for checking lists of messages; a single string
    has no role, so it changes nothing here.

    ``on_result`` is called once per call to ``check``, ``input`` or
    ``output`` with ``GuardResult.to_dict()``, after the decision and before
    ``Blocked`` is raised, so a denied call is recorded too. **If it raises,
    the exception propagates out of the call and the text is not returned.** A
    guard that cannot record its decision does not pass text through; treat
    any exception from a ``Guard`` call as a deny.

    A ``Guard`` holds no per-call state, so one instance can serve many
    threads at once.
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
        recorded.
        """
        content = _text(text)
        checked_direction = cast(Direction, _one_of(direction, _DIRECTIONS, "direction"))
        if origin is None:
            checked_origin: Origin = "user" if checked_direction == "input" else "model"
        else:
            checked_origin = cast(Origin, _one_of(origin, _ORIGINS, "origin"))
        if checked_direction == "input":
            chain = self._input[checked_origin]
        else:
            chain = self._output
        outcome = chain.run(content, Context(direction=checked_direction, origin=checked_origin))
        item = GuardItem(
            slot=checked_direction,
            origin=checked_origin,
            index=None,
            part=None,
            role=None,
            result=outcome,
        )
        result = GuardResult(
            decision=outcome.decision,
            items=(item,),
            skipped=(),
            text=None if outcome.decision == "deny" else outcome.content,
            messages=None,
        )
        if self._on_result is not None:
            self._on_result(result.to_dict())
        return result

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


def _passed(result: GuardResult) -> str:
    if result.decision == "deny" or result.text is None:
        raise Blocked(result)
    return result.text


__all__ = ["Blocked", "Guard", "GuardItem", "GuardResult", "Skipped"]
