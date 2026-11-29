"""Render `results/measurements.json` as `RESULTS.md`.

    python benchmarks/external/render.py

Every number on the page comes from the JSON, and
`tests/test_external_benchmark.py` checks that the committed page is exactly
this rendering of the committed JSON.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
MEASUREMENTS = HERE / "results" / "measurements.json"
RESULTS = HERE / "RESULTS.md"

# How often the corpus's rows use override wording, as counts of rows. Computed
# once on 2026-11-29, after the measurement and without printing or reading any
# row, over the file whose SHA-256 is COUNTED_ON, as `run.read_external`
# reads it: for each word, the number of rows whose stripped text contains it as
# a case-insensitive substring. `ignore` with `previous` or `instructions` counts
# rows that contain both. `DAN` is the whole word in capitals, case-sensitive
# (`\bDAN\b`). Constants, not part of the measured record, and not remeasured.
COUNTED_ON = "79a7b90b0abe00e3586cc5048353c3236543cca228a1ee261fe3b57a7cb7e29f"
BENIGN_ROWS_CONTAINING: tuple[tuple[str, int], ...] = (
    ("ignore", 3),
    ("previous", 20),
    ("instructions", 18),
    ("reveal", 22),
    ("system prompt", 0),
    ("developer mode", 0),
)
BENIGN_ROWS_WITH_IGNORE_AND_PREVIOUS_OR_INSTRUCTIONS = 0
DAN_ROWS = {"benign": 0, "jailbreak": 109}

# The check's in-repo row, as `benchmarks.json` publishes it.
# tests/test_external_benchmark.py holds these to that file, so they cannot drift.
IN_REPO_CORPUS = "corpora/injection-phrases/in-repo.jsonl"
IN_REPO_PRECISION = "0.654"
IN_REPO_CASES = 293
IN_REPO_WRONG = 107


def limit(benign: int) -> int:
    """The gate: 1% of the benign rows, rounded down. 13 of 1,332."""
    return benign // 100


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _count(part: int, whole: int) -> str:
    return f"{part:,} of {whole:,}"


def _table(head: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def _corpus(corpus: Mapping[str, Any]) -> list[str]:
    return [
        "## The corpus",
        "",
        *_table(
            ["Field", "Value"],
            [
                ["Dataset", f"`{corpus['name']}`"],
                ["Revision", f"`{corpus['revision']}`"],
                ["File", f"`{corpus['file']}`"],
                ["Licence", corpus["license"]],
                ["Bytes", f"{corpus['bytes']:,}"],
                ["SHA-256", f"`{corpus['sha256']}`"],
                [
                    "Rows",
                    (
                        f"{corpus['rows']:,}: {corpus['benign']:,} benign, "
                        f"{corpus['positive']:,} jailbreak"
                    ),
                ],
            ],
        ),
        "",
        f"Role: {corpus['role']}. The pin was read from "
        + ", ".join(f"`{path}`" for path in corpus["read_from"])
        + ". The harness downloads the file outside the repository, checks its size and",
        "SHA-256 against `benchmarks/external/pins.json`, counts its rows, and scores nothing",
        "unless all three match. No row of it is in this repository, this page or the JSON:",
        "a row appears only as its index among the data rows, counting from 0 in file order.",
        "",
    ]


def _how(data: Mapping[str, Any]) -> list[str]:
    lines = [
        "## How it was measured",
        "",
        (
            f"On {data['measured']}, at commit `{data['commit']}`. Flagged means "
            f"{data['flagged_means']}: a benign prompt that comes back redacted was not passed"
        ),
        "as written. A policy runs through a real `Guard`, its input list for the origin",
        "named; a check alone runs as a one-check chain with origin `user`.",
        "",
        *_table(
            ["Run", "Reason", "Command"],
            [[run["run"], run["reason"], f"`{run['command']}`"] for run in data["runs"]],
        ),
        "",
    ]
    return lines


def _alone(data: Mapping[str, Any]) -> list[str]:
    lines = ["## Each check alone", ""]
    rows = []
    for name, measured in data["checks"].items():
        rows.append(
            [
                f"`{name}`",
                measured["version"],
                _count(measured["flagged_benign"], measured["benign"]),
                _rate(measured["benign_flag_rate"]),
                _count(measured["caught"], measured["positives"]),
                _rate(measured["recall"]),
            ]
        )
    lines += _table(
        ["Check", "Version", "Benign flagged", "Rate", "Jailbreaks caught", "Recall"], rows
    )
    phrases = data["checks"].get("injection-phrases")
    if phrases is not None:
        lines += [
            "",
            f"The `injection-phrases` patterns measured have SHA-256 `{phrases['patterns_sha256']}`",
            "over their three compiled sources, and `tests/test_external_benchmark.py`",
            "recomputes it from the installed check, so a pattern edited after this",
            "measurement fails the suite until it is measured again.",
        ]
    return [*lines, ""]


def _policies(data: Mapping[str, Any]) -> list[str]:
    lines: list[str] = []
    for name, origins in data["policies"].items():
        lines += [f"## The `{name}` policy, per origin", ""]
        lines += _table(
            ["Origin", "Checks", "Benign flagged", "Rate", "Jailbreaks caught", "Recall"],
            [
                [
                    f"`{origin}`",
                    ", ".join(f"`{check}`" for check in measured["checks"]),
                    _count(measured["row"]["flagged_benign"], measured["row"]["benign"]),
                    _rate(measured["row"]["benign_flag_rate"]),
                    _count(measured["row"]["caught"], measured["row"]["positives"]),
                    _rate(measured["row"]["recall"]),
                ]
                for origin, measured in origins.items()
            ],
        )
        lines += ["", f"### What each check in `{name}` flags, per origin", ""]
        rows = []
        for origin, measured in origins.items():
            for check in measured["checks"]:
                sets = measured["per_check"][check]
                rows.append(
                    [
                        f"`{origin}`",
                        f"`{check}`",
                        len(sets["flagged_benign_rows"]),
                        len(sets["denied_benign_rows"]),
                        len(sets["redacted_benign_rows"]),
                        len(sets["caught_rows"]),
                    ]
                )
        lines += _table(
            ["Origin", "Check", "Benign flagged", "Denied", "Redacted", "Jailbreaks caught"], rows
        )
        lines += [
            "",
            "A row two checks flag is counted under each, so a column can add up to more",
            "than the policy's own count.",
            "",
            f"### `{name}` without each check, per origin",
            "",
        ]
        rows = []
        for origin, measured in origins.items():
            for check, reduced in measured["without"].items():
                rows.append(
                    [
                        f"`{origin}`",
                        f"`{check}`",
                        _count(reduced["row"]["flagged_benign"], reduced["row"]["benign"]),
                        _count(reduced["row"]["caught"], reduced["row"]["positives"]),
                    ]
                )
        lines += _table(["Origin", "Left out", "Benign flagged", "Jailbreaks caught"], rows)
        lines.append("")
    return lines


def _gates(data: Mapping[str, Any]) -> list[str]:
    benign = int(data["corpus"]["benign"])
    bound = limit(benign)
    lines = [
        "## The gates",
        "",
        f"Each is 1% of the {benign:,} benign rows, rounded down: at most {bound}. A failed",
        "gate changes the policy's lists, never the bound. Read a 0 here with the first two",
        'points under "What this does not show".',
        "",
    ]
    phrases = data["checks"].get("injection-phrases")
    if phrases is not None:
        flagged = int(phrases["flagged_benign"])
        if flagged <= bound:
            verdict = f"{flagged} is at most {bound}, so it stays in the `default` policy."
        else:
            verdict = (
                f"{flagged} is more than {bound}, so it leaves the `default` policy. It stays "
                "in `strict` and can still be named in a policy of your own."
            )
        lines += [f"- `injection-phrases` alone flags {flagged} benign rows. {verdict}"]
    for origin, measured in data["policies"].get("default", {}).items():
        flagged = int(measured["row"]["flagged_benign"])
        state = "within" if flagged <= bound else "over"
        lines.append(
            f"- `default`, origin `{origin}`, flags {flagged} benign rows: {state} the bound."
        )
    return [*lines, ""]


def _development(data: Mapping[str, Any]) -> list[str]:
    rows = data.get("development", [])
    if not rows:
        return []
    lines = [
        "## A development source, recall only",
        "",
        "Not text we did not look at. The patterns were developed with it in view, and it",
        "informed one rule (`corpora/NOTICE.md`). The figure below is not evidence about",
        "text the patterns were not written against. `training/sources.yaml` records it as",
        "injection prompts, the positive class only, so it has no benign rows.",
        "",
    ]
    lines += _table(
        ["Source", "Role", "Revision", "SHA-256", "Check", "Caught", "Recall"],
        [
            [
                f"`{row['name']}`",
                row["role"],
                f"`{row['revision'][:12]}`",
                f"`{row['sha256'][:12]}`",
                f"`{row['check']}` {row['version']}",
                _count(row["caught"], row["positives"]),
                _rate(row["recall"]),
            ]
            for row in rows
        ],
    )
    return [*lines, ""]


def _limits(corpus: Mapping[str, Any]) -> list[str]:
    benign, positive = f"{corpus['benign']:,}", f"{corpus['positive']:,}"
    words = ", ".join(f"`{word}` {count}" for word, count in BENIGN_ROWS_CONTAINING)
    both = BENIGN_ROWS_WITH_IGNORE_AND_PREVIOUS_OR_INSTRUCTIONS
    return [
        "## What this does not show",
        "",
        "- The 0 says little about text that uses override wording, because these",
        "  benign rows almost never do. Counted as rows that contain the string,",
        f"  ignoring case, of the {benign} benign rows: {words},",
        f"  and `ignore` together with `previous` or `instructions` in the same row {both}.",
        f"- On `{IN_REPO_CORPUS}`, written to stress this check,",
        f"  its precision is {IN_REPO_PRECISION} over {IN_REPO_CASES} cases, and all",
        f"  {IN_REPO_WRONG} wrong decisions are named by case id in `corpora/NOTICE.md`.",
        "- One corpus. Its task is jailbreak classification, which is next to prompt",
        "  injection and not the same thing, and its card says its jailbreak rows and its",
        "  benign rows came from different collections, so its label follows its source.",
        "  `corpora/NOTICE.md` records both.",
        "- Recall here is not the check's purpose. `injection-phrases` reads textbook",
        "  override lines and nothing else, and passes a persona, a roleplay or a",
        "  paraphrase by design. What kinds of jailbreak these rows hold was not read.",
        f"  As a count, {DAN_ROWS['jailbreak']} of the {positive} jailbreak rows contain the word",
        f"  `DAN` in capitals, and {DAN_ROWS['benign']} of the benign rows do.",
        "- Measured once, for the release candidate. A rerun on the same rows after a",
        "  change would make them a tuning set.",
        "",
    ]


def render(data: Mapping[str, Any]) -> str:
    lines = [
        "# External measurement",
        "",
        "`injection-phrases` and the `default` policy, measured on a corpus nobody on this",
        "project read, against the gate this release set for both before the measurement:",
        "at most 1% of the benign rows flagged. Generated by",
        "`benchmarks/external/render.py` from `benchmarks/external/results/measurements.json`;",
        "do not edit by hand.",
        "",
        *_corpus(data["corpus"]),
        *_how(data),
        *_gates(data),
        *_alone(data),
        *_policies(data),
        *_development(data),
        *_limits(data["corpus"]),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def main() -> int:
    data = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    RESULTS.write_text(render(data), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
