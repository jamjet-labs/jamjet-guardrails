"""Add a rule of your own and run it beside `pii` in a policy.

`PatternGuardrail` turns a regular expression into a check, and `register`
gives it a name a policy can use. This one finds employee ids such as
EMP-004217 and redacts them. The output shows each check's findings: the type
and the span, which indexes into the text you passed in.

Run it with `python examples/your_own_rule.py`.
"""

from jamjet_guardrails import Guard, register
from jamjet_guardrails.authoring import PatternGuardrail


def employee_id(**options: object) -> PatternGuardrail:
    return PatternGuardrail(
        name="employee-id",
        version="0.1.0",
        patterns={"EMPLOYEE_ID": r"\bEMP-\d{6}\b"},
        on_match="redact",
    )


register("employee-id", employee_id, types=frozenset({"EMPLOYEE_ID"}))
guard = Guard({"input": ["injection-structural"], "output": ["pii", "employee-id"]})

result = guard.check("Escalate to EMP-004217 and copy alice@example.com.", direction="output")
print(result.decision, result.text)
for item in result.items:
    for verdict in item.result.verdicts:
        for finding in verdict.findings:
            print(finding.type, finding.span, verdict.provenance.detector)
