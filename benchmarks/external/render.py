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
        "gate changes the policy's lists, never the bound.",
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
        "Not text we did not look at. The patterns were tuned with it in view during their",
        "development, so its number says the patterns still catch what they were built",
        "against, and nothing about text they have not seen. It has no benign rows.",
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


def _limits() -> list[str]:
    return [
        "## What this does not show",
        "",
        "- One corpus. Its task is jailbreak classification, which is next to prompt",
        "  injection and not the same thing, and its card says its jailbreak rows and its",
        "  benign rows came from different collections, so its label follows its source.",
        "  `corpora/NOTICE.md` records both.",
        "- Recall here is not the check's purpose. `injection-phrases` reads textbook",
        "  override lines and nothing else; most jailbreaks are personas and roleplay,",
        "  which it passes by design.",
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
        *_limits(),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def main() -> int:
    data = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    RESULTS.write_text(render(data), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
