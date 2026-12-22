"""``Guard.anthropic``: where the Messages API carries text.

In: ``messages``, after the top-level ``system`` (a string or a list of text
blocks), which goes in front as a system message; and every string in
``extra_body``, as user input. Not read: tool definitions, ``tool_choice``,
``metadata``, ``stop_sequences``, ``container``, ``output_config``,
``extra_query`` and ``extra_headers``, and inline media payloads in messages
(base64 image and document data). File ids and image URLs point at content
this call does not carry and this proxy does not read. Every parameter not
named as checked is sent unread.

Out: every string of the reply is read by ``_proxy.Reader``, as for OpenAI:
a ``tool_use`` or server tool block, whatever the reply's role, takes the
``tool_call`` list, and a reply field this call sent, echoed back exactly, is
not read. Not read either: one base64 token under ``signature``,
``encrypted_content`` or ``encrypted_index``, or as the ``data`` of a
``redacted_thinking`` block, which the provider signs or encrypts and the
caller must send back unchanged. That holds in model output and in what a
tool returned; in a tool's input those keys are read like any other.
"""

from __future__ import annotations

from typing import Any

from jamjet_guardrails._messages import type_name
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.guard import Guard
from jamjet_guardrails.integrations import _proxy
from jamjet_guardrails.integrations._proxy import Api

LABEL = "Guard.anthropic"
#: The public methods each pass-through resource keeps, as the pinned SDK names them.
PASS_THROUGH: dict[str, tuple[str, ...]] = {
    "models": ("list", "retrieve"),
    "files": ("list", "retrieve_metadata", "upload", "download", "delete"),
}
_REFUSAL = (
    "Guard.anthropic guards messages.create and passes models and files through; "
    "anything else would reach the client unchecked"
)
BATCHES = (
    "a batch sends prompts and returns model text outside the create calls this proxy "
    "checks; use the unwrapped client for batches"
)


def _request(given: dict[str, object]) -> tuple[list[Any], _proxy.Put]:
    messages = _proxy.message_list(MESSAGES.path, given.get("messages"))
    front = []
    if "system" in given:
        front = [{"role": "system", "content": _proxy.plain(given["system"])}]

    def put(checked: list[dict[str, Any]]) -> dict[str, object]:
        filled: dict[str, object] = {"messages": checked[len(front) :]}
        if front:
            filled["system"] = checked[0]["content"]
        return filled

    return [*front, *messages], put


MESSAGES = Api("messages.create", frozenset({"messages", "system", "stream"}), _request)


def guard_client(guard: Guard, client: Any, *, allow_streaming: bool) -> Any:
    allow = _proxy.bool_option(allow_streaming, "allow_streaming")
    try:
        method = client.messages.create
    except Exception:  # noqa: BLE001 - anything that cannot be read is not a client
        method = None
    if not callable(method):
        raise GuardrailUnavailableError(
            f"Guard.anthropic needs an Anthropic client, with messages.create, "
            f"not a {type_name(client)}"
        )
    messages_create = _proxy.create(
        guard,
        LABEL,
        MESSAGES,
        lambda: client.messages,
        asynchronous=_proxy.is_async(method),
        allow_streaming=allow,
    )
    messages = _proxy.node(
        LABEL, "messages", {"create": lambda: messages_create}, _REFUSAL, {"batches": BATCHES}
    )
    children: dict[str, Any] = {"messages": lambda: messages}
    for resource, names in PASS_THROUGH.items():
        found = _proxy.pass_through(LABEL, client, resource, names, _REFUSAL)
        if found is not None:
            children[resource] = found
    return _proxy.node(LABEL, "", children, _REFUSAL, {"batches": BATCHES})
