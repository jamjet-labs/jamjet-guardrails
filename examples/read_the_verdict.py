"""Read the record a Guard writes, for an audit log.

`on_result` receives one record per call, as plain JSON-safe data. This prints
the decision, then each check's name, version and decision, then each finding's
type and span. The record never holds the checked text, so a log written from
it holds no personal data and no credential. Each check also carries `saw`, the
SHA-256 of the exact string it inspected, which ties a log line back to the
text. It is not salted, so anyone who guesses a short value, one card number
for instance, can confirm the guess from it.

Run it with `python examples/read_the_verdict.py`.
"""

from typing import Any

from jamjet_guardrails import Guard


def log(record: dict[str, Any]) -> None:
    print("decision:", record["decision"])
    for item in record["items"]:
        for check in item["record"]["checks"]:
            print(check["detector"], check["version"], check["decision"])
            for finding in check["findings"]:
                print(f"  {finding['type']} {finding['span']}")


guard = Guard(on_result=log)
guard.check(
    "Done. Mail alice@example.com and use sk-abcdefghijklmnopqrstuvwxyz012345",
    direction="output",
)
