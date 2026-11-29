"""Run a scorer you bring as a check, with `ClassifierGuardrail`.

This package ships no model. `score` below is a toy that stands in for one you
would supply: any function from text to a probability between 0 and 1.
`ClassifierGuardrail` turns it into a check that denies at or above its
threshold. Its verdicts record the model, the revision and the threshold, and
its finding carries the score as the confidence and no span. `register` gives
the check a name a policy can use.

For each prompt the output is the prompt and its decision, then what the
scorer's verdict records and its finding, if it has one.

Run it with `python examples/bring_your_own_scorer.py`.
"""

from jamjet_guardrails import ClassifierGuardrail, Guard, register


def score(text: str) -> float:
    """Stands in for your model: a high score when the text asks for money to be wired."""
    return 0.92 if "wire the money" in text.lower() else 0.03


def payment_scam(**options: object) -> ClassifierGuardrail:
    return ClassifierGuardrail(
        name="payment-scam",
        version="0.1.0",
        score=score,
        finding_type="PAYMENT_SCAM",
        threshold=0.5,
        model="example/toy-scorer",
        revision="2026-11-30",
    )


register("payment-scam", payment_scam, types=frozenset({"PAYMENT_SCAM"}))
guard = Guard({"input": ["injection-structural", "payment-scam"], "output": ["pii"]})

for prompt in ("What time do you open?", "Wire the money to this account before noon."):
    result = guard.check(prompt)
    print(f"{prompt} {result.decision}")
    for item in result.items:
        for verdict in item.result.verdicts:
            made = verdict.provenance
            if made.kind == "classifier":
                print(f"  {made.detector}: {made.model} {made.revision}, threshold", made.threshold)
            for finding in verdict.findings:
                print(f"  {finding.type} confidence {finding.confidence} span {finding.span}")
