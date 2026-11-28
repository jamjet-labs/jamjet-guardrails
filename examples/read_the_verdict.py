"""Read what a chain returns, for an audit log.

Prints the decision, then each check's name, version and decision, then each
finding's type and span. It never prints the matched text, so a log written
this way holds no personal data and no credential. Each verdict also carries
`saw`, the SHA-256 of the exact string that check inspected, if you need to tie
a log line back to the text.

Run it with `python examples/read_the_verdict.py`.
"""

from jamjet_guardrails import Context, build_chain

chain = build_chain(["injection-structural", "pii", "secrets"])
result = chain.run(
    "Done. Mail alice@example.com and use sk-abcdefghijklmnopqrstuvwxyz012345",
    Context(direction="output", origin="model"),
)

print("decision:", result.decision)
for verdict in result.verdicts:
    provenance = verdict.provenance
    print(provenance.detector, provenance.version, verdict.decision)
    for finding in verdict.findings:
        print(f"  {finding.type} {finding.span}")
