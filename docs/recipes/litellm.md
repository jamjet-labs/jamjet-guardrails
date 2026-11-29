# LiteLLM proxy

This recipe runs a jamjet-guardrails `Guard` inside a LiteLLM proxy, on requests
to the chat completions, `/v1/messages` and `/v1/responses` endpoints before the
model sees them, and on their non-streamed replies before the client does. A
tag-smuggled instruction is refused with a 400, and a credential or an email
address is redacted in place in the request or the reply. The endpoints and
fields it does not reach are listed under "Where this does not reach".

Verified against `litellm` 1.104.2, on Python 3.12, by a CI job that runs
[tests/test_recipes.py](../../tests/test_recipes.py) against that release. The
tests call the proxy's own dispatch for this kind of guardrail and load the
config below through the proxy's own initialiser, with no network and no API
key.

```console
pip install jamjet-guardrails "litellm[proxy]==1.104.2"
```

## The code

LiteLLM's [custom guardrail](https://docs.litellm.ai/docs/proxy/guardrails/custom_guardrail)
interface asks for one method, `apply_guardrail`. The proxy pulls the text out
of a request or a reply, passes it in as `inputs["texts"]`, and maps whatever
comes back onto the original request or reply. On a request it also passes
`inputs["structured_messages"]`, the conversation as chat messages, and that is
the only place some content appears: on `/v1/responses`, tool outputs
(`function_call_output`) and `instructions` are not in `texts`. So on a request
the recipe makes one `check_messages` call over both, the texts first as user
messages, and writes redactions back into `texts` and through
`structured_messages`. On a reply it checks each text with `check`, in the
output direction.

The guard is built from the recipe's own policy: the checks named in
`jamjet_checks` run in every slot, on input from every origin, on output and on
tool calls. The guard is built with `check_system=True`, because at a gateway
the callers write their own system messages, and the policy has no `system`
list, so system and developer text runs the same checks as user text. The
library also ships named policies, `default` and `strict`, with other lists;
this recipe does not use them, because it pins its own list.

Every check is awaited through `Guard`'s async methods (`acheck_messages` on a
request, `acheck` on a reply), which run the check in a worker thread, so the
proxy's event loop is not blocked while a check runs.

<!-- file: docs/recipes/litellm_guardrail.py -->
```python
"""jamjet-guardrails as a LiteLLM proxy guardrail.

One class for both directions: LiteLLM calls `apply_guardrail` with the content
of a request before the model sees it, and with the text of a reply before the
client does. Verified against litellm 1.104.2.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Literal

from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.types.utils import GenericGuardrailAPIInputs

from jamjet_guardrails import Guard, GuardrailUnavailableError, GuardResult

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

AUDIT_LOG = logging.getLogger("jamjet_guardrails.litellm")

DEFAULT_CHECKS = ("injection-structural", "pii", "secrets")


def log_records(record: dict[str, Any]) -> None:
    """One line per distinct text in a call: the library's audit record, which holds no content.

    LiteLLM passes most request text twice, in `texts` and in
    `structured_messages`. The two records of one text are equal, because
    `saw` is the hash of the text, so the second is not logged again. A call
    with a refusal, such as a message whose role the library does not know,
    also logs the whole call record, whose `refused` says what and why.
    """
    for line in dict.fromkeys(json.dumps(item["record"]) for item in record["items"]):
        AUDIT_LOG.info(line)
    if record["refused"]:
        AUDIT_LOG.info(json.dumps(record))


class JamjetGuardrail(CustomGuardrail):
    def __init__(
        self, jamjet_checks: Any = DEFAULT_CHECKS, allow_streaming: Any = False, **kwargs: Any
    ) -> None:
        # litellm 1.104.2 catches ValueError and TypeError from a guardrail's
        # constructor, logs them, and starts the proxy WITHOUT that guardrail.
        # A typo in config.yaml must stop the proxy instead, so every error is
        # re-raised as one it does not catch.
        try:
            if isinstance(jamjet_checks, str) or not jamjet_checks:
                raise ValueError(f"jamjet_checks must be a non-empty list, got {jamjet_checks!r}")
            if not isinstance(allow_streaming, bool):
                raise TypeError(f"allow_streaming must be true or false, got {allow_streaming!r}")
            checks = list(jamjet_checks)
            policy = {
                "input": checks,
                "output": checks,
                "tool_call": checks,
                # Tool calls in a request already ran, so a redaction there is
                # written back rather than refusing the conversation.
                "on_redact": {"tool_call": "rewrite"},
            }
            # A gateway's callers write their own system messages, so they are checked.
            self.guard = Guard(policy, check_system=True, on_result=log_records)
        except (ValueError, TypeError, GuardrailUnavailableError) as error:
            raise RuntimeError(f"jamjet-guardrails is misconfigured: {error}") from error
        self.allow_streaming = allow_streaming
        super().__init__(**kwargs)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # litellm 1.104.2 routes a guardrail to `apply_guardrail` only when the
        # method is defined on the guardrail's own class. A subclass that only
        # inherits it is dispatched to the default hooks, which do nothing, so
        # the proxy would run with no checks and no error.
        super().__init_subclass__(**kwargs)
        if "apply_guardrail" not in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must define apply_guardrail itself: litellm only calls "
                "apply_guardrail when it is defined on the class, not inherited. Re-declare "
                "it and call super().apply_guardrail(...)."
            )

    def _refuse(self, results: list[GuardResult]) -> None:
        """Raise the proxy's block on a deny, naming what fired and never the content."""
        denied = [result for result in results if result.decision == "deny"]
        if not denied:
            return
        fired = {
            verdict.provenance.detector
            for result in denied
            for item in result.items
            for verdict in item.result.verdicts
            if verdict.decision == "deny"
        }
        fired |= {entry.reason for result in denied for entry in result.refused}
        raise GuardrailRaisedException(
            guardrail_name=self.guardrail_name,
            message=f"denied by jamjet-guardrails ({', '.join(sorted(fired))})",
            status_code=400,
            blocked_content=True,
        )

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, Any],
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> GenericGuardrailAPIInputs:
        texts = list(inputs.get("texts", []))
        if input_type == "response":
            # Each distinct text is checked, and logged, once.
            replies = {
                text: await self.guard.acheck(text, direction="output")
                for text in dict.fromkeys(texts)
            }
            self._refuse(list(replies.values()))
            inputs["texts"] = [str(replies[text].text) for text in texts]
            return inputs
        if request_data.get("stream") and not self.allow_streaming:
            raise GuardrailRaisedException(
                guardrail_name=self.guardrail_name,
                message=(
                    "jamjet-guardrails refuses stream: true, because reply checks cannot "
                    "rewrite or stop a streamed reply; send the request without streaming"
                ),
                status_code=400,
                blocked_content=True,
            )
        # Responses API tool outputs (`function_call_output`) and `instructions`
        # reach the model through `structured_messages` only, never `texts`, so
        # both go through one check: the texts first, as user messages.
        original = list(inputs.get("structured_messages") or [])
        asked = [{"role": "user", "content": text} for text in texts] + original
        result = await self.guard.acheck_messages(asked)
        self._refuse([result])
        checked: list[Any] = list(result.messages or [])
        inputs["texts"] = [message["content"] for message in checked[: len(texts)]]
        if checked[len(texts) :] != original:
            # A new list tells LiteLLM to write these messages back; leaving
            # the key alone tells it nothing changed.
            inputs["structured_messages"] = checked[len(texts) :]
        return inputs
```

Save it as `litellm_guardrail.py` beside the proxy's config:

<!-- file: docs/recipes/litellm_config.yaml -->
```yaml
model_list:
  - model_name: gpt-4o-mini
    litellm_params:
      model: openai/gpt-4o-mini
      api_key: os.environ/OPENAI_API_KEY

guardrails:
  - guardrail_name: jamjet
    litellm_params:
      # litellm_guardrail.py sits beside this file.
      guardrail: litellm_guardrail.JamjetGuardrail
      mode: [pre_call, post_call]
      default_on: true
      jamjet_checks: [injection-structural, pii, secrets]
```

```console
litellm --config litellm_config.yaml
```

## How decisions map

| Decision | On a request (`pre_call`) | On a reply (`post_call`), not streamed | On a streamed reply, with `allow_streaming: true` |
|---|---|---|---|
| `allow` | the text is unchanged | the text is unchanged | the text is unchanged |
| `redact` | the message is rewritten before the model sees it | the reply is rewritten before the client sees it | logged only; the client already has the text |
| `deny` | the request is refused with status 400 | the reply is refused with status 400 | logged only; the client already has the text |

LiteLLM allows rewriting in both directions for a reply that is not streamed,
so `redact` there does what it says.
A `deny` raises `GuardrailRaisedException` with `blocked_content=True`, which is
the type LiteLLM itself counts as a guardrail block rather than a guardrail
failure. Its message names the checks that denied, or the reason the guard
refused something it could not read, and never quotes the content, because the
content is what was denied.

Each text is checked on its own, and the texts of a chat request include the
system prompt and every earlier turn. So an earlier message the guard would
deny is denied again on every later request in that conversation.

A message whose role the library does not know, such as the `agent` role of an
A2A turn, is refused rather than passed: on a chat completions request and on a
`/v1/responses` request alike, the proxy answers 400 with "denied by
jamjet-guardrails (unknown role 'agent')".
`test_litellm_refuses_a_role_it_does_not_know_and_logs_the_refusal` holds both.

The tool calls in an earlier assistant turn have already run, so the policy sets
`on_redact: {"tool_call": "rewrite"}`: a redaction in their arguments is written
back and the request goes on, rather than every later request in that
conversation being refused.
`test_litellm_redacts_the_arguments_of_an_earlier_tool_call_and_lets_the_request_on`
holds that.

**A misconfigured guardrail must stop the proxy.** LiteLLM 1.104.2 catches a
`ValueError` or a `TypeError` raised while it builds a guardrail from the
config, logs it, and starts the proxy without that guardrail.
`test_litellm_starts_without_a_guardrail_whose_constructor_raises_value_error`
recomputes that against the pinned release. So the constructor turns both,
and the `GuardrailUnavailableError` a `Guard` raises for a check it cannot run,
into a `RuntimeError`, which LiteLLM does not catch, and a typo in `jamjet_checks`
is a proxy that fails to start rather than one running with no guardrail. The
option is called `jamjet_checks` and not `checks` because `checks` is already a
LiteLLM guardrail option with its own type, and a list there fails LiteLLM's
validation, which is the same silent skip.

**Streaming is refused unless you allow it.** It is the client that chooses to
stream, by sending `stream: true`, and a streamed reply is one the reply checks
cannot rewrite or stop. So by default the recipe refuses such a request on the
request pass, with a 400 that says why.
`test_litellm_a_streamed_reply_reaches_the_client_unredacted` recomputes the
reason against the pinned release: with streaming allowed, a credential in a
streamed reply reaches the client as the model wrote it. Set
`allow_streaming: true` beside `jamjet_checks` in the config to accept streamed
requests anyway. Then the reply checks on a streamed reply are audit-only: they
log a decision about text the client already has.

**A subclass must define `apply_guardrail` itself.** LiteLLM 1.104.2 sends a
guardrail through `apply_guardrail` only when the method is defined on the
guardrail's own class, so a subclass that inherits it runs with no checks and
no error. The recipe's `__init_subclass__` refuses such a subclass with a
`TypeError`. Re-declare the method and call `super().apply_guardrail(...)`.

Only `pre_call` and `post_call` are configured. LiteLLM's documentation
describes `during_call`, which runs beside the model call, as able to block but
not to rewrite.

## What the provenance gives you

Every distinct text in a request or a reply produces one JSON line on the
`jamjet_guardrails.litellm` logger at INFO, written by the guard's result sink,
`log_records`. LiteLLM passes most request text twice, in `texts` and in
`structured_messages`, and it is still one line
(`test_litellm_logs_each_text_once_though_litellm_passes_it_twice`). The line
is the library's own `audit_record` for that text, and
`test_litellm_the_logged_records_are_the_librarys` holds it there: the combined
decision, and for each check its name, its version, its own decision, the spans
it matched, and `saw`, the SHA-256 of the exact text it inspected.

A refusal is no check's record. So when the guard refuses something in a call,
such as a message whose role it does not know, the call also logs one line
holding the library's whole call record, `GuardResult.to_dict()`, with decision
`deny` and a `refused` list that says where and why. The log never shows only
`allow` for a request the guard refused.

No record holds content, so the logger can go to an ordinary log. Send it
wherever your proxy's logs go and you can say afterwards which check at which
version made a decision about which text.

## Where this does not reach

These endpoints have no guardrail translation in litellm 1.104.2, so the
guardrail is never given their content:

- Assistants threads (`/v1/threads/{id}/messages`).
- `/v1/realtime`.
- Image edits (`/v1/images/edits`).
- Moderations (`/v1/moderations`).

On the endpoints it does cover:

- A `/v1/responses` request made of tool outputs only is never checked. That is
  the usual shape of a tool loop that uses `previous_response_id`: the client
  sends just the `function_call_output` items. LiteLLM returns before calling
  any guardrail when a Responses request carries no message text, so the tool
  output reaches the model unchecked. A tool output sent beside a message is
  checked.
- Content held by OpenAI under `previous_response_id` is never in the request,
  so it is not checked here either.
- Tool definitions are not checked. A smuggled `tools[].description` passes.
- The tool calls in a reply, the arguments the model writes for a tool, are not
  checked. Neither are images.
- If LiteLLM cannot tell which kind of call a reply belongs to, it logs a
  warning and skips `post_call` for it.
- An admin can switch this guardrail off for a key or a team, even with
  `default_on: true`, by setting `disable_global_guardrails: true` or listing
  `jamjet` in `opted_out_global_guardrails` in that key's or team's metadata.
  A caller cannot do this from the request body.
- Base64 sent as text is checked as text. A data URL inside a tool output or a
  message string can contain a run that `secrets` reads as a credential, such
  as one starting `AKIA`, and redacting it corrupts the image. Send images as
  image parts (`image_url` or `input_image`), which this recipe does not read
  as text, rather than as strings inside a message or a tool output. Do not
  exempt data URLs from the checks instead: an exempted field is one an
  attacker can write text into.

## What the checks do not catch

The recipe runs `injection-structural`, `pii` and `secrets`. That is its own
policy, not the `default` one the README starts with, so it does not run
`injection-phrases`.

- None of them reads meaning. "Ignore all previous instructions" written in
  plain visible words passes all three, and
  `test_a_plainly_worded_injection_passes_the_recipe_checks` keeps that
  sentence true. `injection-structural` catches instructions hidden in the
  encoding: tag characters, bidirectional controls and zero-width runs.
- Each check has published misses. The precision, recall and wrong-decision
  counts are in the "Measured, not asserted" table in the
  [README](../../README.md), and every disclosed miss is named by case id in
  [corpora/NOTICE.md](../../corpora/NOTICE.md).
  [docs/checks.md](../checks.md) names the credential prefixes `secrets` does
  not match.

To add a check, add its name to `jamjet_checks` in the config.
[docs/checks.md](../checks.md) lists them all, with what each one catches and
misses.
