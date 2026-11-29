# Examples

Four short scripts for jamjet-guardrails. Each one uses only the standard
library and this package, makes no network call and holds no real credential.
Its output is in `expected/`, so you can compare what you see.

Install the package, clone this repository and run a script from its root:

    pip install jamjet-guardrails
    python examples/protect_one_call.py

- `protect_one_call.py`: check a prompt before a model call and the reply after it, with `Guard`.
- `retrieved_text.py`: check text from a web page or tool result, and a reply that carries data out in an image URL.
- `your_own_rule.py`: add a rule of your own with `PatternGuardrail`, register it and run it beside `pii` in a policy.
- `read_the_verdict.py`: print the record a `Guard` writes for an audit log: the decision, each check and each finding, without the matched text.

Every example is executed in CI, and its output is compared with the file of the
same name in `expected/`.
