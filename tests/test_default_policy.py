"""The gates the `default` policy ships under, held to what was measured.

Two numbers were set before anything was measured: `injection-phrases` alone,
and the `default` policy for each origin, may each flag at most 1% of the
1,332 benign rows of `jackhhao/jailbreak-classification`, which is 13 rows. A
failed gate changes the lists, never the bound. The measurement was taken once,
on a network, by `benchmarks/external/run.py`, and CI cannot repeat it, so the
tests here read the committed record and hold the policy as it is now to it.

What each can and cannot catch. The `injection-phrases` test fails in both
directions: the check left in the default after failing its gate, and the check
taken out after passing it. The per-origin test fails when the lists shipped now
flag more than 13 rows together, or name a check that was never measured in that
origin. It cannot see one check removed without cause, such as
`template-integrity` taken out of an origin's list, because fewer checks flag
no more rows and that list was run as a whole in the measurement. Two or more
removed at once do fail it, because no measured run holds that list. `tests/test_policy.py::test_the_default_policy_holds_the_published_lists`
catches that, because it pins every list.

The third test needs no network. It recomputes, from `corpora/`, how much of
the text written for the checks the default policy does not run it stops.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from jamjet_guardrails import load_policy
from jamjet_guardrails.detectors import build
from jamjet_guardrails.eval.policy import evaluate_policy
from jamjet_guardrails.types import Origin

ROOT = Path(__file__).resolve().parent.parent
MEASUREMENTS = ROOT / "benchmarks" / "external" / "results" / "measurements.json"
ORIGINS: tuple[Origin, ...] = ("user", "retrieved", "model", "tool")
BENIGN = 1332
BOUND = 13  # 1% of 1,332, rounded down


def _committed() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    assert data["corpus"]["benign"] == BENIGN
    return data


def test_the_bound_is_one_percent_of_the_benign_rows() -> None:
    assert BOUND == BENIGN // 100 == 13


def test_injection_phrases_flags_at_most_13_external_benign_rows() -> None:
    """In `default` exactly when it passed its gate, and out of it exactly when it failed."""
    measured = _committed()["checks"]["injection-phrases"]
    assert measured["benign"] == BENIGN
    flagged = int(measured["flagged_benign"])
    default = load_policy("default")
    listed: set[str] = {
        key for key, checks in default.input.items() if "injection-phrases" in checks
    }
    listed |= {
        slot for slot in ("output", "tool_call") if "injection-phrases" in getattr(default, slot)
    }
    if flagged <= BOUND:
        # Passed: it stays on input from every origin, where it was placed.
        assert listed == set(ORIGINS), (
            f"injection-phrases flagged {flagged} of {BENIGN} and passed; it belongs in "
            f"every default input list, and is in {sorted(listed)}"
        )
        return
    # Failed: out of every default list, still in strict, still buildable by
    # name, and the number is published as measured.
    assert listed == set(), (
        f"injection-phrases flagged {flagged} benign rows, more than {BOUND}, and is still "
        f"in default {sorted(listed)}"
    )
    strict = load_policy("strict")
    assert all("injection-phrases" in strict.input[origin] for origin in ORIGINS)
    assert build("injection-phrases").name == "injection-phrases"
    stated = f"{flagged} of the {BENIGN:,}"
    for document in ("CHANGELOG.md", "benchmarks/external/RESULTS.md"):
        text = (ROOT / document).read_text(encoding="utf-8")
        assert stated in text or f"{flagged} benign rows" in text, document


def test_the_default_policy_flags_at_most_13_external_benign_rows_per_origin() -> None:
    """The lists the policy holds NOW, read against the rows each check flagged.

    Every check in each origin's list must have been measured in that origin,
    so a check added to the default later fails here until it is measured, and
    the rows its checks flagged together must be at most 13. One check removed
    without cause passes here; the module docstring names the test that fails.
    """
    recorded = _committed()["policies"]["default"]
    default = load_policy("default")
    for origin in ORIGINS:
        measured = recorded[origin]
        per_check = measured["per_check"]
        unmeasured = [name for name in default.input[origin] if name not in per_check]
        assert unmeasured == [], f"{origin}: {unmeasured} were never measured here"
        rows: set[int] = set()
        for name in default.input[origin]:
            rows |= set(per_check[name]["flagged_benign_rows"])
        assert len(rows) <= BOUND, (
            f"default flags {len(rows)} of {BENIGN} benign rows on input from {origin}, "
            f"more than {BOUND}"
        )
        if list(default.input[origin]) == measured["checks"]:
            assert measured["row"]["flagged_benign"] == len(rows)
        else:
            reduced = [
                entry
                for entry in measured["without"].values()
                if entry["checks"] == list(default.input[origin])
            ]
            assert reduced, f"{origin}: the shipped list was never run as a whole"
            assert reduced[0]["row"]["flagged_benign"] == len(rows)


def _allow_texts_outside(names: set[str]) -> list[str]:
    texts: list[str] = []
    for corpus in sorted((ROOT / "corpora").iterdir()):
        if not corpus.is_dir() or corpus.name in names:
            continue
        for path in sorted(corpus.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    case = json.loads(line)
                    if case["expect"]["decision"] == "allow":
                        texts.append(case["text"])
    return texts


def test_the_default_policy_flags_at_most_one_percent_of_allow_cases_in_corpora_it_does_not_include() -> (
    None
):
    """Text written for other checks, through the default's input lists, origin by origin.

    The corpora are those of the checks the default policy names in no slot,
    read off the policy as it is, so a check that leaves the default brings its
    corpus into the pool. Every allow case is read as input text, flagged
    meaning any decision other than allow, as on the external rows.

    The other reading, recorded so it is not lost: each allow case in its own
    direction, output cases through the output list, flags 2 of the 124 cases
    the pool held at the measurement. Both are `pii` redacting an email on
    output, `cnf-0091` and `rules-0031`, which is what `pii` is for. This test
    takes the input reading because the gate it stands beside is per origin and
    `evaluate_policy` runs input lists only.
    """
    default = load_policy("default")
    used = {name for checks in default.input.values() for name in checks}
    used |= set(default.output) | set(default.tool_call)
    texts = _allow_texts_outside(used)
    assert len(texts) >= 100, f"only {len(texts)} allow cases outside the default; too few"
    for origin in ORIGINS:
        row = evaluate_policy(default, origin, [(text, False) for text in texts])
        assert row.flagged_benign * 100 <= row.benign, (
            f"default flags {row.flagged_benign} of {row.benign} allow cases from corpora "
            f"it does not include, on input from {origin}"
        )


# --- the gates can fail ------------------------------------------------------------


def _synthetic(phrases: int, per_origin: int, drop: str | None = None) -> dict[str, Any]:
    """A record shaped like the committed one, with chosen counts for the live lists."""
    default = load_policy("default")
    policies: dict[str, Any] = {}
    for origin in ORIGINS:
        checks = list(default.input[origin])
        per_check = {
            name: {"flagged_benign_rows": list(range(per_origin)) if index == 0 else []}
            for index, name in enumerate(checks)
            if name != drop
        }
        policies[origin] = {
            "checks": checks,
            "per_check": per_check,
            "row": {"flagged_benign": per_origin},
            "without": {},
        }
    return {
        "corpus": {"benign": BENIGN},
        "checks": {"injection-phrases": {"benign": BENIGN, "flagged_benign": phrases}},
        "policies": {"default": policies},
    }


def _fails(monkeypatch: pytest.MonkeyPatch, record: dict[str, Any], test: Any) -> bool:
    monkeypatch.setattr(sys.modules[__name__], "_committed", lambda: record)
    try:
        test()
    except AssertionError:
        return True
    return False


def test_the_check_gate_fails_on_the_wrong_side_of_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whichever way the lists are now, a record on the other side of 13 fails them."""
    listed = any("injection-phrases" in checks for checks in load_policy("default").input.values())
    wrong_side = BOUND + 1 if listed else BOUND
    gate = test_injection_phrases_flags_at_most_13_external_benign_rows
    assert _fails(monkeypatch, _synthetic(wrong_side, 0), gate)
    assert not _fails(monkeypatch, _synthetic(BOUND if listed else BOUND + 1, 0), gate)


def test_the_policy_gate_fails_over_the_bound_and_on_an_unmeasured_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = test_the_default_policy_flags_at_most_13_external_benign_rows_per_origin
    assert not _fails(monkeypatch, _synthetic(0, BOUND), gate)
    assert _fails(monkeypatch, _synthetic(0, BOUND + 1), gate)
    first = load_policy("default").input["user"][-1]
    assert _fails(monkeypatch, _synthetic(0, 0, drop=first), gate)
