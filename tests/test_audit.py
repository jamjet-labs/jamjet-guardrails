"""The audit record: what a caller logs about a run, and nothing the run read.

The record exists so a log can say WHICH check, at which version, decided WHAT
about WHICH text, without the text. Every test here is about one of two ways
that goes wrong. The record can say too much (any field that carries content,
the original or the rewritten one), or it can say something a log pipeline
cannot carry (a tuple that comes back as a list, a NaN that `json.dumps` writes
as a bare token no strict parser accepts).
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

import jamjet_guardrails
from jamjet_guardrails import (
    ChainResult,
    ClassifierGuardrail,
    Context,
    Finding,
    GuardrailChain,
    Kind,
    PatternGuardrail,
    Provenance,
    Verdict,
    build_chain,
    saw,
)
from jamjet_guardrails.audit import audit_record
from jamjet_guardrails.types import Direction

OUT = Context(direction="output", origin="model")

CHECK_KEYS = [
    "detector",
    "version",
    "kind",
    "decision",
    "saw",
    "error",
    "model",
    "revision",
    "threshold",
    "findings",
]
FINDING_KEYS = ["type", "span", "confidence"]

# Two markers, and the difference between them is the point. EMAIL is what a
# redacting check removes, so after a redact it is no longer in the text any
# result carries and a search for it alone cannot tell a record that leaks the
# REWRITTEN content from one that leaks nothing. KEPT is what survives every
# rewrite, so it is in `result.content` on all four outcomes below, and its
# absence from the record is a statement that means something. Both are long and
# unlike a field name or a hex digest, so neither can turn up in the record by
# accident.
EMAIL = "zq7vexl.k4m@quartz-sparrow-9187.example"
KEPT = "kestrel-ember-4417-lantern"


class _Exploder:
    """A constraint whose check is broken, and quotes the content in saying so."""

    name: str = "exploder"
    version: str = "0.1.0"
    kind: Kind = "constraint"
    directions: frozenset[Direction] = frozenset({"input", "output"})

    def check(self, content: str, context: Context) -> Verdict:
        raise RuntimeError(f"could not parse {content!r}")


class _ClassifierExploder:
    """The other kind of check, with another name, version and exception type.

    Every field differs from `_Exploder`'s, so that a record which invented one
    of them instead of reading it satisfies at most one of the two.
    """

    name: str = "scorer-down"
    version: str = "2.5.0"
    kind: Kind = "classifier"
    directions: frozenset[Direction] = frozenset({"input", "output"})

    def check(self, content: str, context: Context) -> Verdict:
        raise KeyError(content)


def _redactor() -> PatternGuardrail:
    return PatternGuardrail(
        name="redactor",
        version="1.0",
        patterns={"EMAIL": re.escape(EMAIL)},
        on_match="redact",
    )


def _scorer() -> ClassifierGuardrail:
    return ClassifierGuardrail(
        name="scorer",
        version="2.0",
        score=lambda text: 0.9,
        finding_type="INJECTION",
        threshold=0.5,
        model="m-1",
        revision="r-2",
    )


def _provenance(**changes: Any) -> Provenance:
    base: dict[str, Any] = {"kind": "classifier", "detector": "d", "version": "1"}
    base.update(changes)
    return Provenance(**base)


def _result_with(provenance: Provenance, findings: list[Finding]) -> ChainResult:
    """A result built by hand, for values a chain run would never deliver.

    `chain.run` grades every threshold and confidence before it builds a
    verdict and turns a non-finite one into a synthesised deny, so a run cannot
    reach `audit_record` with one. A caller can build a `ChainResult` anyway.
    """
    verdict = Verdict("allow", None, findings, provenance, saw("x"))
    return ChainResult(decision="allow", content="x", verdicts=[verdict])


# --------------------------------------------------------------------------
# Shape
# --------------------------------------------------------------------------


def test_the_record_has_exactly_these_keys_and_every_value_comes_from_its_source() -> None:
    """One run through all three kinds of verdict, compared against a literal.

    The expected record is written out rather than computed, because a record
    built by the same code that is under test agrees with itself. The two checks
    that decide differently are what pins the top-level `decision` to the
    result and each check's `decision` to its own verdict.
    """
    content = f"mail {EMAIL} now"
    chain = GuardrailChain([_redactor(), _scorer(), _Exploder()])
    result = chain.run(content, OUT)
    digest = saw(content)
    raised = result.verdicts[2].error
    assert raised is not None

    record = audit_record(result)

    assert record == {
        "decision": "deny",
        "checks": [
            {
                "detector": "redactor",
                "version": "1.0",
                "kind": "constraint",
                "decision": "redact",
                "saw": digest,
                "error": None,
                "model": None,
                "revision": None,
                "threshold": None,
                "findings": [{"type": "EMAIL", "span": [5, 5 + len(EMAIL)], "confidence": None}],
            },
            {
                "detector": "scorer",
                "version": "2.0",
                "kind": "classifier",
                "decision": "deny",
                "saw": digest,
                "error": None,
                "model": "m-1",
                "revision": "r-2",
                "threshold": 0.5,
                "findings": [{"type": "INJECTION", "span": None, "confidence": 0.9}],
            },
            {
                "detector": "exploder",
                "version": "0.1.0",
                "kind": "constraint",
                "decision": "deny",
                "saw": digest,
                "error": raised,
                "model": None,
                "revision": None,
                "threshold": None,
                "findings": [],
            },
        ],
    }
    # Dict equality ignores order; a log reader does not.
    assert list(record) == ["decision", "checks"]
    for entry in record["checks"]:
        assert list(entry) == CHECK_KEYS
        for finding in entry["findings"]:
            assert list(finding) == FINDING_KEYS


def test_an_empty_chain_is_an_allow_with_no_checks() -> None:
    assert audit_record(GuardrailChain([]).run("anything", OUT)) == {
        "decision": "allow",
        "checks": [],
    }


def test_the_record_round_trips_through_strict_json_unchanged() -> None:
    """Equality after the trip is what a tuple span fails: it returns as a list."""
    result = GuardrailChain([_redactor(), _scorer(), _Exploder()]).run(f"mail {EMAIL} now", OUT)
    record = audit_record(result)

    assert json.loads(json.dumps(record, allow_nan=False)) == record


def test_a_real_check_from_the_registry_gives_a_record_that_round_trips() -> None:
    result = build_chain(["pii", "secrets"]).run(f"write to {EMAIL} today", OUT)
    record = audit_record(result)

    assert record["decision"] == "redact"
    assert [c["detector"] for c in record["checks"]] == ["pii", "secrets"]
    assert json.loads(json.dumps(record, allow_nan=False)) == record


# --------------------------------------------------------------------------
# `saw`
# --------------------------------------------------------------------------


def test_saw_is_the_hash_of_what_the_check_inspected_not_of_what_it_returned() -> None:
    """On a redact the two texts differ, so hashing `result.content` fails here."""
    content = f"before {EMAIL} after"
    result = GuardrailChain([_redactor()]).run(content, OUT)
    assert result.content != content

    record = audit_record(result)

    assert [c["saw"] for c in record["checks"]] == [saw(content)]
    assert record["checks"][0]["saw"] != saw(result.content)


# --------------------------------------------------------------------------
# A check that raised
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("guardrail", "kind"), [(_Exploder(), "constraint"), (_ClassifierExploder(), "classifier")]
)
def test_a_synthesised_deny_carries_the_error_the_chain_gave_it(
    guardrail: _Exploder | _ClassifierExploder, kind: str
) -> None:
    content = f"{KEPT} {EMAIL}"
    result = GuardrailChain([guardrail]).run(content, OUT)
    (verdict,) = result.verdicts
    assert verdict.error is not None

    (entry,) = audit_record(result)["checks"]

    assert entry["error"] == verdict.error
    assert entry["decision"] == "deny"
    assert entry["findings"] == []
    assert (entry["detector"], entry["version"], entry["kind"]) == (
        guardrail.name,
        guardrail.version,
        kind,
    )
    assert (entry["model"], entry["revision"], entry["threshold"]) == (None, None, None)
    # The exploders quote the content in their message; the chain withholds it.
    # Copying `error` is only safe because of that, and the record is where a
    # change to either side would show.
    assert EMAIL not in json.dumps(entry, ensure_ascii=False)


# --------------------------------------------------------------------------
# No content
# --------------------------------------------------------------------------

_OUTCOMES: dict[str, tuple[Callable[[], Any], str]] = {
    "allow": (
        lambda: PatternGuardrail(
            name="never", version="1", patterns={"NEVER": r"(?!)"}, on_match="deny"
        ),
        "allow",
    ),
    "redact": (_redactor, "redact"),
    "deny": (
        lambda: PatternGuardrail(
            name="denier", version="1", patterns={"EMAIL": re.escape(EMAIL)}, on_match="deny"
        ),
        "deny",
    ),
    "raised": (_Exploder, "deny"),
    "raised-classifier": (_ClassifierExploder, "deny"),
}


@pytest.mark.parametrize("outcome", list(_OUTCOMES))
@given(before=st.text(max_size=80), between=st.text(max_size=80), after=st.text(max_size=80))
def test_the_record_carries_no_content_whatever_the_text_and_whichever_way_it_was_decided(
    outcome: str, before: str, between: str, after: str
) -> None:
    """An allow, a redact, a deny and two raised checks, over generated text.

    A literal reading of "no substring of the input" cannot hold, since the
    record has an `a` in it and so does most text. What can hold, and what a
    record that logged its input would break, is that the markers planted in the
    text and the text itself are absent. The separators keep generated text from
    touching a marker and changing what the check matches.
    """
    build, expected = _OUTCOMES[outcome]
    content = f"{before} | {EMAIL} | {between} | {KEPT} | {after}"

    result = GuardrailChain([build()]).run(content, OUT)
    assert result.decision == expected
    # KEPT survives every rewrite, so this is what makes the absence below a
    # claim about the record and not about a text the marker had left.
    assert KEPT in result.content
    assert (EMAIL in result.content) == (expected != "redact")

    record = audit_record(result)
    # `ensure_ascii=False`: the default would write a non-ASCII leak as
    # escapes, and an escaped copy is still a copy.
    written = json.dumps(record, ensure_ascii=False)

    assert EMAIL not in written
    assert KEPT not in written
    assert content not in written
    assert result.content not in written
    for verdict in result.verdicts:
        if verdict.content is not None:
            assert verdict.content not in written
    assert "content" not in _every_key(record)
    # And the check ran over the original, whatever it was rewritten to.
    assert [c["saw"] for c in record["checks"]] == [saw(content)]


def _every_key(value: Any) -> set[str]:
    """Every dict key at any depth, so no field can carry content under a new name."""
    if isinstance(value, dict):
        found = set(value)
        for item in value.values():
            found |= _every_key(item)
        return found
    if isinstance(value, list):
        return set().union(*(_every_key(item) for item in value)) if value else set()
    return set()


# --------------------------------------------------------------------------
# Purity
# --------------------------------------------------------------------------


def test_building_a_record_does_not_change_the_result() -> None:
    result = GuardrailChain([_redactor(), _scorer(), _Exploder()]).run(f"mail {EMAIL} now", OUT)
    before = copy.deepcopy(result)

    audit_record(result)

    assert result == before


def test_the_record_shares_no_mutable_object_with_the_result_or_another_record() -> None:
    result = GuardrailChain([_redactor(), _scorer()]).run(f"mail {EMAIL} now", OUT)
    before = copy.deepcopy(result)

    first = audit_record(result)
    second = audit_record(result)
    assert first == second
    redacted_check = first["checks"][0]
    assert redacted_check["findings"][0]["span"] == [5, 5 + len(EMAIL)]

    # Writing to every container the caller can reach changes neither the
    # result nor a second record built from it.
    redacted_check["findings"][0]["span"][0] = 999
    redacted_check["findings"].append({"type": "ADDED"})
    redacted_check["detector"] = "changed"
    first["checks"].clear()
    first["decision"] = "allow"

    assert result == before
    assert second == audit_record(result)
    assert second["checks"][0]["findings"][0]["span"] == [5, 5 + len(EMAIL)]
    # Two records built from one result hold distinct span lists too, which is
    # what a frozen tuple in the result would not have forced on its own.
    span_a = audit_record(result)["checks"][0]["findings"][0]["span"]
    span_b = audit_record(result)["checks"][0]["findings"][0]["span"]
    assert isinstance(span_a, list)
    assert span_a is not span_b


# --------------------------------------------------------------------------
# Values JSON cannot carry
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_threshold_is_refused_not_written_as_nan(bad: float) -> None:
    result = _result_with(_provenance(threshold=bad), [])

    with pytest.raises(ValueError, match="threshold"):
        audit_record(result)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_confidence_is_refused_not_written_as_nan(bad: float) -> None:
    result = _result_with(_provenance(), [Finding("INJECTION", None, bad)])

    with pytest.raises(ValueError, match="confidence"):
        audit_record(result)


def test_a_finite_threshold_and_confidence_of_zero_and_one_are_kept() -> None:
    """The refusal is for non-finite values, not for the edges of a probability."""
    result = _result_with(
        _provenance(threshold=0.0), [Finding("A", None, 0.0), Finding("B", None, 1.0)]
    )

    (entry,) = audit_record(result)["checks"]

    assert entry["threshold"] == 0.0
    assert [f["confidence"] for f in entry["findings"]] == [0.0, 1.0]
    json.dumps(entry, allow_nan=False)


# --------------------------------------------------------------------------
# The public surface
# --------------------------------------------------------------------------


def test_audit_record_is_exported_from_the_package_root() -> None:
    assert jamjet_guardrails.audit_record is audit_record
    assert "audit_record" in jamjet_guardrails.__all__
