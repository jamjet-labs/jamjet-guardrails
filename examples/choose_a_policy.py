"""Pick a named policy, write one of your own, and see a policy refused.

`Guard("strict")` runs `secrets` and `confusables` on input as well as what
`default` runs, so a prompt `default` allows can come back redacted or denied
under it. A policy of your own is a dict: here one list for input from every
origin and one for output. The same dict in a JSON file loads with
`Guard.from_file`. A policy that would check less than it says, such as one
with an empty output list, is refused when the `Guard` is built, and the error
names what is wrong.

Run it with `python examples/choose_a_policy.py`.
"""

import json
import tempfile
from pathlib import Path

from jamjet_guardrails import Blocked, Guard, GuardrailUnavailableError

prompts = [
    "Use the key AKIAIOSFODNN7EXAMPLE to upload the menu.",
    "Log in at p\u0430ypal.com to pay.",  # the first "a" in the host is Cyrillic
]
for name in ("default", "strict"):
    guard = Guard(name)
    for prompt in prompts:
        try:
            print(f"{name}: {guard.input(prompt)}")
        except Blocked as blocked:
            print(f"{name}: {blocked}")

mine = {"input": ["injection-structural", "pii"], "output": ["secrets", "pii"]}
print("mine:", Guard(mine).input("Mail alice@example.com about the booking."))

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "policy.json"
    path.write_text(json.dumps(mine), encoding="utf-8")
    print("from a file:", Guard.from_file(path).input("Mail alice@example.com about the booking."))

try:
    Guard({"input": ["pii"], "output": []})
except GuardrailUnavailableError as refused:
    print(f"refused: {refused}")
