# Examples

Thirteen short scripts for jamjet-guardrails. Each one uses only the standard
library and this package, makes no network call and holds no real credential.
Its output is in `expected/`, so you can compare what you see.

Install the package, clone this repository and run a script from its root:

    pip install jamjet-guardrails
    python examples/protect_one_call.py

They are listed in the order you are likely to need them, the order the
[usage guide](../docs/usage.md) takes too.

- `protect_one_call.py`: check a prompt before a model call and the reply after it, with `Guard`.
- `check_a_conversation.py`: check a list of chat messages, each by where it came from, and get back the messages to send.
- `check_tool_calls.py`: check the arguments a model wrote for a tool before it runs, and what the tool returned before the model reads it.
- `retrieved_text.py`: check text from a web page or tool result, and a reply that carries data out in an image URL.
- `guard_a_client.py`: guard an Anthropic client with `Guard.anthropic`, using a stand-in client so no SDK and no network are needed.
- `guard_an_openai_client.py`: guard an OpenAI client's `chat.completions.create` and `responses.create` with `Guard.openai`, using a stand-in client.
- `wrap_a_function.py`: guard a function that calls a model with `guard.wrap`, without changing its body.
- `check_async.py`: the async twins, `ainput` and `aoutput`, and `wrap` on an `async def`.
- `choose_a_policy.py`: `Guard("strict")` beside the default, a policy of your own as a dict and as a JSON file, and a policy that is refused.
- `your_own_rule.py`: add a rule of your own with `PatternGuardrail`, register it and run it beside `pii` in a policy.
- `bring_your_own_scorer.py`: run a scoring function you supply as a check, with `ClassifierGuardrail`.
- `read_the_verdict.py`: print the record a `Guard` writes for an audit log: the decision, each check and each finding, without the matched text.
- `run_the_check_command.py`: find the installed `jamjet-guardrails` command, run `check` from another program, read its exit code and JSON verdict, and compare the record with `Guard().check(text).to_dict()`.

Every example is executed in CI, and its output is compared with the file of the
same name in `expected/`.
