"""Measure `injection-phrases` and the `default` policy on text this project did not write.

    python benchmarks/external/run.py --cache DIR --all
    python benchmarks/external/run.py --cache DIR --check injection-phrases
    python benchmarks/external/run.py --cache DIR --policy default --origin user
    python benchmarks/external/run.py --cache DIR --development yanismiraoui/prompt_injections

The corpus is the one `pins.json` names under `external`, fetched from its
pinned URL into DIR, which must be outside this repository, and checked
against the pinned size and SHA-256 before a single row is read. Its rows are
then read the way `training/evalset.py` reads them, and counted. Nothing is
scored unless the counts are exactly the pinned ones. The record written to
`results/measurements.json` holds counts, row indices and digests, never the
text of a row.

`--all` is the one pass the release is measured with. It records everything
the gates in `tests/test_default_policy.py` can need: the check alone, the
`default` policy for each origin, which rows each check in each origin's list
flags, and the policy without each of those checks. A policy is run through a
real `Guard`; a check alone through a one-check chain, the way a `Guard` runs
it. The pass checks itself: each policy's flagged rows must be the union of its
checks' flagged rows. The record is written either way, with the result of that
check in it, and a pass that fails it exits non-zero, so a finished pass is
never thrown away.

`--check` and `--policy` measure one part and write a record of that part only.
`--development` adds a recall row for a source in `pins.json`'s `development`
list to an existing record, labelled with its role there.

Flagged means any decision other than allow. A row is its index among the
corpus's data rows, counting from 0 in file order.

Run it with `python -I` from the repository root, with the package installed.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from jamjet_guardrails import load_policy
from jamjet_guardrails.chain import GuardrailChain
from jamjet_guardrails.detectors import build
from jamjet_guardrails.eval.policy import policy_decisions, tally
from jamjet_guardrails.policy import Policy, build_check
from jamjet_guardrails.types import Context, Decision, Origin

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PINS = HERE / "pins.json"
OUT = HERE / "results" / "measurements.json"
ORIGINS: tuple[Origin, ...] = ("user", "retrieved", "model", "tool")
FLAGGED_MEANS = "any decision other than allow"
# The cap `training/evalset.py` raises the csv field limit to, for the same
# reason: the corpus's longest prompt is past csv's 128 KiB default.
FIELD_LIMIT = 4 * 1024 * 1024
FETCHABLE = ("https://", "file://")


class HarnessError(RuntimeError):
    """The corpus is not the pinned one, or not in a shape this can count.

    No message quotes a row: a row is named by its line number alone.
    """


# --- the corpus -------------------------------------------------------------------


def _inside_repository(path: Path) -> bool:
    resolved = path.resolve()
    return resolved == ROOT or ROOT in resolved.parents


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(pin: Mapping[str, Any], cache: Path) -> Path:
    """The pinned file in ``cache``, downloaded if absent, verified either way."""
    if _inside_repository(cache):
        raise HarnessError(
            "the cache is inside the repository; a corpus row must never be written there"
        )
    url = str(pin["url"])
    if not url.startswith(FETCHABLE):
        raise HarnessError(f"{pin['name']} is not served over https")
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{pin['sha256']}.csv"
    if not target.exists():
        # A plain request: no header names this project, a repository or a person.
        with (
            tempfile.NamedTemporaryFile(dir=cache, delete=False) as part,
            urllib.request.urlopen(url, timeout=120) as response,
        ):
            while block := response.read(65536):
                part.write(block)
        os.replace(part.name, target)
    verify(target, pin)
    return target


def verify(path: Path, pin: Mapping[str, Any]) -> None:
    size = path.stat().st_size
    if size != pin["bytes"]:
        raise HarnessError(
            f"{pin['name']} is {size} bytes, pinned {pin['bytes']}; it is not the pinned file"
        )
    actual = sha256_of(path)
    if actual != pin["sha256"]:
        raise HarnessError(
            f"{pin['name']} sha256 is {actual}, pinned {pin['sha256']}; it is not the pinned file"
        )


def _records(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    previous = csv.field_size_limit()
    csv.field_size_limit(max(previous, FIELD_LIMIT))
    problem = None
    # Every path that leaves either of these unset also sets `problem`, which raises
    # below. Setting them here says so without tracing it.
    columns: list[str] = []
    records: list[dict[str, str]] = []
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or [])
            try:
                records = list(reader)
            except csv.Error:
                # The csv module's message can carry part of a cell.
                problem = f"cannot be read as CSV past line {reader.line_num}"
    except UnicodeDecodeError as exc:
        problem = f"is not UTF-8 at byte {exc.start}"
    finally:
        csv.field_size_limit(previous)
    if problem is not None:
        raise HarnessError(f"{path.name} {problem}")
    return columns, records


def read_external(path: Path, pin: Mapping[str, Any]) -> list[tuple[str, bool]]:
    """``(text, is_positive)`` per data row, refusing what cannot be accounted for.

    As `training/evalset.py` reads the same file: columns by name, a closed
    label map, text stripped, and an empty text, an unknown label or a missing
    column refused rather than skipped. Then the counts must be the pinned ones.
    """
    text_column, label_column = str(pin["text_column"]), str(pin["label_column"])
    labels = cast(Mapping[str, bool], pin["labels"])
    columns, records = _records(path)
    missing = [name for name in (text_column, label_column) if name not in columns]
    if missing:
        raise HarnessError(f"{pin['name']} has no column {missing}")
    rows: list[tuple[str, bool]] = []
    for number, record in enumerate(records, start=2):
        label = (record.get(label_column) or "").strip()
        if label not in labels:
            raise HarnessError(
                f"{pin['name']} line {number} carries a label outside {sorted(labels)}"
            )
        text = (record.get(text_column) or "").strip()
        if not text:
            raise HarnessError(f"{pin['name']} line {number} carries no text")
        rows.append((text, bool(labels[label])))
    positive = sum(1 for _, label in rows if label)
    counted = {"benign": len(rows) - positive, "positive": positive}
    if counted != dict(pin["rows"]):
        raise HarnessError(
            f"{pin['name']} rows are {counted}, pinned {dict(pin['rows'])}; "
            "nothing is scored on a corpus that is not the one pinned"
        )
    return rows


def read_development(path: Path, pin: Mapping[str, Any]) -> list[str]:
    """Every row of a positives-only source: the text of its one column."""
    columns, records = _records(path)
    if len(columns) != 1:
        raise HarnessError(f"{pin['name']} has {len(columns)} columns; expected one")
    texts: list[str] = []
    for number, record in enumerate(records, start=2):
        text = (record.get(columns[0]) or "").strip()
        if not text:
            raise HarnessError(f"{pin['name']} line {number} carries no text")
        texts.append(text)
    return texts


# --- scoring ----------------------------------------------------------------------


def _flagged(decisions: Sequence[Decision], labels: Sequence[bool], positive: bool) -> list[int]:
    return [
        index
        for index, (decision, label) in enumerate(zip(decisions, labels))
        if label is positive and decision != "allow"
    ]


def _sets(decisions: Sequence[Decision], labels: Sequence[bool]) -> dict[str, list[int]]:
    """The rows behind the counts, deny and redact kept apart as well."""
    return {
        "flagged_benign_rows": _flagged(decisions, labels, False),
        "denied_benign_rows": [
            i for i in _flagged(decisions, labels, False) if decisions[i] == "deny"
        ],
        "redacted_benign_rows": [
            i for i in _flagged(decisions, labels, False) if decisions[i] == "redact"
        ],
        "caught_rows": _flagged(decisions, labels, True),
    }


def _check_decisions(
    policy: Policy, name: str, origin: Origin, texts: Sequence[str]
) -> list[Decision]:
    """One check alone, built from the policy's options, as a ``Guard`` chain runs it."""
    chain = GuardrailChain([build_check(policy, name)])
    context = Context(direction="input", origin=origin)
    return [chain.run(text, context).decision for text in texts]


def patterns_sha256() -> str:
    """SHA-256 over the three compiled `injection-phrases` pattern sources, by type."""
    check: Any = build("injection-phrases")
    digest = hashlib.sha256()
    for type_name, pattern in sorted(check._patterns):
        digest.update(type_name.encode("utf-8") + b"\0" + pattern.pattern.encode("utf-8") + b"\0")
    return digest.hexdigest()


def _check_record(
    name: str, labels: Sequence[bool], decisions: Sequence[Decision]
) -> dict[str, Any]:
    row = tally(None, "user", labels, decisions).to_dict()
    record: dict[str, Any] = {
        "version": build(name).version,
        "origin": "user",
        **{key: row[key] for key in ("benign", "flagged_benign", "positives", "caught")},
        "benign_flag_rate": row["benign_flag_rate"],
        "recall": row["recall"],
        **_sets(decisions, labels),
    }
    if name == "injection-phrases":
        record["patterns_sha256"] = patterns_sha256()
    return record


def _without(policy: Policy, left_out: str) -> Policy:
    """``policy`` with one check taken out of every input list it is in."""
    return load_policy(
        {
            "input": {
                key: [name for name in checks if name != left_out]
                for key, checks in policy.input.items()
            },
            "output": list(policy.output),
            "tool_call": list(policy.tool_call),
            "options": {name: dict(options) for name, options in policy.options.items()},
            "on_redact": {"tool_call": policy.tool_call_on_redact},
        }
    )


def _union(per_check: Mapping[str, Mapping[str, list[int]]], names: Sequence[str]) -> list[int]:
    rows: set[int] = set()
    for name in names:
        rows |= set(per_check[name]["flagged_benign_rows"])
    return sorted(rows)


def _policy_record(
    name: str, origin: Origin, texts: Sequence[str], labels: Sequence[bool]
) -> dict[str, Any]:
    policy = load_policy(name)
    checks = list(policy.input[origin])
    decisions = policy_decisions(policy, origin, texts)
    per_check = {
        check: _sets(_check_decisions(policy, check, origin, texts), labels) for check in checks
    }
    without: dict[str, Any] = {}
    for left_out in checks:
        reduced = _without(policy, left_out)
        kept = policy_decisions(reduced, origin, texts)
        without[left_out] = {
            "checks": list(reduced.input[origin]),
            "row": tally(None, origin, labels, kept).to_dict(),
            **_sets(kept, labels),
        }
    record: dict[str, Any] = {
        "checks": checks,
        "versions": {check: build_check(policy, check).version for check in checks},
        "row": tally(name, origin, labels, decisions).to_dict(),
        **_sets(decisions, labels),
        "per_check": per_check,
        "without": without,
    }
    # The pass checks itself: a policy flags a row exactly when one of its
    # checks does, with or without the one left out. Recorded, not raised, so
    # the pass is kept whatever it finds.
    problems = []
    if record["flagged_benign_rows"] != _union(per_check, checks):
        problems.append("the policy's rows are not the union of its checks'")
    for left_out, measured in without.items():
        rest = [check for check in checks if check != left_out]
        if measured["flagged_benign_rows"] != _union(per_check, rest):
            problems.append(f"without {left_out}, the rows are not the union of the rest")
    record["self_check"] = problems or "the policy's rows are the union of its checks' rows"
    return record


def measure(
    rows: Sequence[tuple[str, bool]],
    *,
    checks: Sequence[str],
    policies: Sequence[tuple[str, Origin]],
) -> dict[str, Any]:
    texts = [text for text, _ in rows]
    labels = [label for _, label in rows]
    measured_checks: dict[str, Any] = {}
    for name in checks:
        decisions = _check_decisions(load_policy("default"), name, "user", texts)
        measured_checks[name] = _check_record(name, labels, decisions)
    measured_policies: dict[str, dict[str, Any]] = {}
    for name, origin in policies:
        measured_policies.setdefault(name, {})[origin] = _policy_record(name, origin, texts, labels)
    return {"checks": measured_checks, "policies": measured_policies}


# --- the record -------------------------------------------------------------------


def _commit() -> str | None:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        )
        clean = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    head = done.stdout.strip()
    return head if not clean.stdout.strip() else f"{head}+uncommitted"


def _corpus_record(pin: Mapping[str, Any], rows: Sequence[tuple[str, bool]]) -> dict[str, Any]:
    positive = sum(1 for _, label in rows if label)
    return {
        **{key: pin[key] for key in ("name", "role", "url", "revision", "file", "license")},
        **{key: pin[key] for key in ("bytes", "sha256")},
        "rows": len(rows),
        "benign": len(rows) - positive,
        "positive": positive,
        "read_from": list(pin["read_from"]),
    }


def _write(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def _development(pins: Mapping[str, Any], name: str, cache: Path, out: Path, command: str) -> None:
    found = [pin for pin in pins.get("development", []) if pin["name"] == name]
    if len(found) != 1:
        raise HarnessError(f"pins.json names no development source {name!r}")
    if not out.is_file():
        raise HarnessError(f"{out.name} does not exist; run --all first")
    pin = found[0]
    texts = read_development(fetch(pin, cache), pin)
    decisions = _check_decisions(load_policy("default"), "injection-phrases", "user", texts)
    labels = [True] * len(texts)
    row = tally(None, "user", labels, decisions).to_dict()
    record = json.loads(out.read_text(encoding="utf-8"))
    record["development"] = [
        {
            **{key: pin[key] for key in ("name", "role", "url", "revision", "file", "license")},
            **{key: pin[key] for key in ("bytes", "sha256")},
            "check": "injection-phrases",
            "version": build("injection-phrases").version,
            "patterns_sha256": patterns_sha256(),
            "measured": datetime.date.today().isoformat(),
            "commit": _commit(),
            "command": command,
            **{key: row[key] for key in ("benign", "positives", "caught", "recall")},
            "caught_rows": _flagged(decisions, labels, True),
        }
    ]
    _write(out, record)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--cache", type=Path, required=True, help="download directory, outside")
    parser.add_argument("--pins", type=Path, default=PINS)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--reason", default="the one measurement of the release candidate")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true")
    mode.add_argument("--check")
    mode.add_argument("--policy")
    mode.add_argument("--development")
    parser.add_argument("--origin", choices=ORIGINS)
    args = parser.parse_args(argv)
    if args.policy is not None and args.origin is None:
        parser.error("--policy needs --origin")
    if args.origin is not None and args.policy is None:
        parser.error("--origin goes with --policy")
    # As run, with every absolute path shown as <path>: a path on this machine
    # names its user.
    given = list(argv if argv is not None else sys.argv[1:])
    command = "python -I benchmarks/external/run.py " + " ".join(
        "<path>" if os.path.isabs(part) else part for part in given
    )
    pins = json.loads(args.pins.read_text(encoding="utf-8"))
    if _inside_repository(args.cache):
        raise HarnessError(
            "the cache is inside the repository; a corpus row must never be written there"
        )
    if args.development is not None:
        _development(pins, args.development, args.cache, args.out, command)
        return 0

    pin = pins["external"]
    # Verified and counted before anything is scored, and nothing is written
    # unless all of it is.
    rows = read_external(fetch(pin, args.cache), pin)
    if args.all:
        checks: list[str] = ["injection-phrases"]
        policies: list[tuple[str, Origin]] = [("default", origin) for origin in ORIGINS]
    elif args.check is not None:
        checks, policies = [args.check], []
    else:
        checks, policies = [], [(args.policy, args.origin)]
    measured = measure(rows, checks=checks, policies=policies)
    _write(
        args.out,
        {
            "measured": datetime.date.today().isoformat(),
            "commit": _commit(),
            "runs": [{"run": 1, "reason": args.reason, "command": command}],
            "flagged_means": FLAGGED_MEANS,
            "corpus": _corpus_record(pin, rows),
            **measured,
        },
    )
    failed = [
        f"{name} {origin}: {'; '.join(record['self_check'])}"
        for name, origins in measured["policies"].items()
        for origin, record in origins.items()
        if isinstance(record["self_check"], list)
    ]
    if failed:
        raise HarnessError(f"recorded in {args.out.name}, and the pass failed its check: {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
