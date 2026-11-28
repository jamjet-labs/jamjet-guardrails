"""Add a rule of your own and run it in a chain beside `pii`.

`PatternGuardrail` turns a regular expression into a check. This one finds
employee ids such as EMP-004217 and redacts them. The output shows each check's
findings: the type and the span, which indexes into the text you passed in.

Run it with `python examples/your_own_rule.py`.
"""

from jamjet_guardrails import Context, GuardrailChain, build
from jamjet_guardrails.authoring import PatternGuardrail

employee_id = PatternGuardrail(
    name="employee-id",
    version="0.1.0",
    patterns={"EMPLOYEE_ID": r"\bEMP-\d{6}\b"},
    on_match="redact",
)
chain = GuardrailChain([build("pii"), employee_id])

result = chain.run(
    "Escalate to EMP-004217 and copy alice@example.com.",
    Context(direction="output", origin="model"),
)
print(result.decision, result.content)
for verdict in result.verdicts:
    for finding in verdict.findings:
        print(finding.type, finding.span, verdict.provenance.detector)
