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
