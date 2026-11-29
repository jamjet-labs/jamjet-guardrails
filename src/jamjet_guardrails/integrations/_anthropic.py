"""``Guard.anthropic``: where the Messages API carries text.

In: ``messages``, after the top-level ``system`` (a string or a list of text
blocks), which goes in front as a system message; and every other string in
``extra_body``, as user input. Not read: tool definitions (``tools``),
``metadata``, ``stop_sequences``, ``container``, ``output_config``,
``extra_query`` and ``extra_headers``.

Out: the whole reply, walked as ``Guard._check_reply`` walks any shape, as the
assistant message it is, except the ``NEVER_READ`` metadata at its top. Its
``content`` blocks of every type are read (text and citations, thinking,
tool use under the ``tool_call`` list, server tools and their results), and so
is everything else it carries (``stop_sequence``, ``stop_details``,
``container``, ``context_management``). A ``redacted_thinking`` block holds no
readable text and is listed as skipped.
"""

from __future__ import annotations

from typing import Any

from jamjet_guardrails._messages import type_name
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.guard import Guard
from jamjet_guardrails.integrations import _proxy
from jamjet_guardrails.integrations._proxy import Api, Write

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


def _reply(copy: dict[str, Any]) -> list[tuple[dict[str, Any], Write]]:
    # The content as an assistant message, so its blocks keep their types (a
    # tool use runs the tool_call list); the rest as generic text.
    content = {"role": copy.get("role"), "content": copy.get("content")}
    return [
        _proxy.as_message(content, copy),
        _proxy.metadata_message(_proxy.walked(copy, "role", "content"), copy),
    ]


MESSAGES = Api("messages.create", frozenset({"messages", "system", "stream"}), _request, _reply)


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
    messages = _proxy.node(LABEL, "messages", {"create": lambda: messages_create}, _REFUSAL)
    children: dict[str, Any] = {"messages": lambda: messages}
    for resource, names in PASS_THROUGH.items():
        found = _proxy.pass_through(LABEL, client, resource, names, _REFUSAL)
        if found is not None:
            children[resource] = found
    return _proxy.node(LABEL, "", children, _REFUSAL, {"batches": BATCHES})
