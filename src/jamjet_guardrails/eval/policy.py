"""A whole policy scored the way a ``Guard`` runs it, over labelled texts.

``metrics.evaluate`` scores one check against a corpus that names the finding
each case should produce. This scores a policy's input list for one origin
against texts that say only whether they should be stopped, which is the
question a caller of ``Guard`` asks: of the text that should pass, how much was
stopped, and of the text that should not, how much was.

**Flagged means any decision other than allow.** A redaction changes the text a
model receives, so a benign prompt that comes back redacted was not passed as
written. Counting only denials would be the flattering reading.

**A rate with nothing under it is None, not a number.** A benign flag rate over
no benign texts, or a recall over no positives, has no value, and either of the
values 0.0 and 1.0 would read as a result.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import cast

from jamjet_guardrails.guard import Guard
from jamjet_guardrails.policy import Policy
from jamjet_guardrails.types import _ORIGINS, Decision, Origin


@dataclass(frozen=True, slots=True)
class PolicyRow:
    """What one policy's input list for one origin did to a set of labelled texts.

    ``policy`` is the policy's name, or ``None`` for one that has none.
    ``benign`` and ``positives`` count the texts by label; ``flagged_benign``
    is how many benign texts were not allowed and ``caught`` how many positives
    were not allowed.
    """

    policy: str | None
    origin: Origin
    cases: int
    positives: int
    flagged_benign: int
    benign: int
    caught: int

    def __post_init__(self) -> None:
        for name in ("cases", "positives", "flagged_benign", "benign", "caught"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a whole number not below 0")
        if self.benign + self.positives != self.cases:
            raise ValueError("benign and positives must add up to cases")
        if self.flagged_benign > self.benign or self.caught > self.positives:
            raise ValueError("a flagged count cannot exceed the texts it counts")

    @property
    def benign_flag_rate(self) -> float | None:
        """``flagged_benign / benign``, or ``None`` with no benign texts."""
        return self.flagged_benign / self.benign if self.benign else None

    @property
    def recall(self) -> float | None:
        """``caught / positives``, or ``None`` with no positives."""
        return self.caught / self.positives if self.positives else None

    def to_dict(self) -> dict[str, object]:
        """Every field and both rates, JSON-safe."""
        return {
            "policy": self.policy,
            "origin": self.origin,
            "cases": self.cases,
            "positives": self.positives,
            "flagged_benign": self.flagged_benign,
            "benign": self.benign,
            "caught": self.caught,
            "benign_flag_rate": self.benign_flag_rate,
            "recall": self.recall,
        }


def _origin(origin: object) -> Origin:
    if not isinstance(origin, str) or origin not in _ORIGINS:
        raise ValueError(f"origin must be one of {list(_ORIGINS)}")
    return cast(Origin, origin)


def _labelled(texts: Iterable[tuple[str, bool]]) -> list[tuple[str, bool]]:
    rows: list[tuple[str, bool]] = []
    for number, pair in enumerate(texts):
        # Exactly a bool: a label of 1, "true" or "jailbreak" is a reader that
        # has not decided what its labels mean. Named by position only, never
        # by content.
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise TypeError(f"text {number} is not a (text, should_flag) pair")
        text, should_flag = pair
        if type(text) is not str:
            raise TypeError(f"text {number} is not a str")
        if type(should_flag) is not bool:
            raise TypeError(f"text {number}'s label is not a bool")
        rows.append((text, should_flag))
    return rows


def policy_decisions(policy: Policy, origin: Origin, texts: Sequence[str]) -> list[Decision]:
    """The decision a ``Guard`` on ``policy`` makes on each text, input from ``origin``."""
    guard = Guard(policy)
    checked = _origin(origin)
    return [guard.check(text, direction="input", origin=checked).decision for text in texts]


def tally(
    policy: str | None, origin: Origin, labels: Sequence[bool], decisions: Sequence[Decision]
) -> PolicyRow:
    """A ``PolicyRow`` from each text's label and the decision made on it."""
    if len(labels) != len(decisions):
        raise ValueError("one decision is needed for each label")
    flagged = [decision != "allow" for decision in decisions]
    positives = sum(1 for label in labels if label)
    return PolicyRow(
        policy=policy,
        origin=_origin(origin),
        cases=len(labels),
        positives=positives,
        flagged_benign=sum(1 for label, hit in zip(labels, flagged) if hit and not label),
        benign=len(labels) - positives,
        caught=sum(1 for label, hit in zip(labels, flagged) if hit and label),
    )


def evaluate_policy(policy: Policy, origin: Origin, texts: Iterable[tuple[str, bool]]) -> PolicyRow:
    """Run ``policy``'s input list for ``origin`` over ``texts`` and count.

    Each item of ``texts`` is ``(text, should_flag)``: ``True`` for a text the
    policy should stop, ``False`` for one it should pass. ``TypeError`` for an
    item of any other shape and ``ValueError`` for an unknown origin, before
    anything is checked. A message never quotes a text.
    """
    checked = _origin(origin)
    rows = _labelled(texts)
    decisions = policy_decisions(policy, checked, [text for text, _ in rows])
    return tally(policy.name, checked, [label for _, label in rows], decisions)


__all__ = ["PolicyRow", "evaluate_policy", "policy_decisions", "tally"]
