"""The audit record of one chain run, as plain data a caller can log.

``audit_record`` turns a ``ChainResult`` into dicts, lists, strings, numbers and
``None``, which is to say into something ``json.dumps`` writes and a log
pipeline reads back unchanged. It says which check decided what, at which
version, over which text, and it never says what the text was.
"""

from __future__ import annotations

import math
from typing import Any

from jamjet_guardrails.types import ChainResult


def audit_record(result: ChainResult) -> dict[str, Any]:
    """Which check, at which version, decided what about which text.

    The record has two keys, ``decision`` and ``checks``. Each check has all ten
    of ``detector``, ``version``, ``kind``, ``decision``, ``saw``, ``error``,
    ``model``, ``revision``, ``threshold`` and ``findings``, and each finding
    all three of ``type``, ``span`` and ``confidence``. A value that does not
    apply is ``None``, never an absent key, so a reader of the log can rely on
    the shape without asking which kind of check wrote the row.

    ``saw`` is the SHA-256 of the exact string each check inspected, so the
    record ties a decision to its text without storing the text. The content is
    not in the record at all: not the original, not the rewritten one, and under
    no key. A check that raised appears as the deny the chain synthesised, and
    its ``error`` is copied as the chain wrote it, which carries the exception's
    class and none of its message.

    The function reads ``result`` and changes nothing in it. What it returns
    shares no mutable object with it: a span is a fresh two-item list, so
    editing a record cannot reach the result or another record.

    Raises ``ValueError`` for a threshold or a confidence that is not finite.
    ``json.dumps`` writes NaN and infinity as bare tokens that a strict JSON
    parser refuses, and a record that fails to parse in the log is worse than
    one that was never written. A chain never delivers one, because it denies
    the check that returned it; a ``ChainResult`` built by hand can.
    """
    return {
        "decision": result.decision,
        "checks": [
            {
                "detector": verdict.provenance.detector,
                "version": verdict.provenance.version,
                "kind": verdict.provenance.kind,
                "decision": verdict.decision,
                "saw": verdict.saw,
                "error": verdict.error,
                "model": verdict.provenance.model,
                "revision": verdict.provenance.revision,
                "threshold": _finite(verdict.provenance.threshold, "threshold", position),
                "findings": [
                    {
                        "type": finding.type,
                        "span": None if finding.span is None else list(finding.span),
                        "confidence": _finite(finding.confidence, "confidence", position),
                    }
                    for finding in verdict.findings
                ],
            }
            for position, verdict in enumerate(result.verdicts)
        ],
    }


def _finite(value: float | None, what: str, position: int) -> float | None:
    """``value`` unchanged, or a refusal if it is a number JSON cannot write.

    The message names the field and the check's position, and quotes nothing
    else: a detector's name is a string a caller chose, and this is a record
    whose whole job is to carry nothing it should not.
    """
    if value is not None and not math.isfinite(value):
        raise ValueError(
            f"check {position} carries a {what} of {value!r}, which is not finite. "
            "JSON has no NaN or infinity, so the record would not parse as JSON"
        )
    return value
