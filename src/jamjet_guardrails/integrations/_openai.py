"""``Guard.openai``: where the Chat Completions and Responses APIs carry text.

In: ``chat.completions.create`` ``messages``; ``responses.create`` ``input``
(a string is one user message) after ``instructions``, which goes in front as a
system message; and every string in ``extra_body``, as user input. Refused:
Responses ``prompt``, whose variables are text this guard would not read. Not
read: tool and function definitions, ``tool_choice``, ``response_format`` and
``text`` format schemas, ``prediction``, ``web_search_options``, ``include``,
``metadata``, ``user``, ``stop``, ``extra_query`` and ``extra_headers``. File
ids, image URLs, item references, ``previous_response_id`` and
``conversation`` point at content this call does not carry and this proxy does
not read, and inline media payloads in messages (``file_data``, base64 image
data) are not read, as in ``check_messages``. Every parameter not named as
checked is sent unread.

Out: every string of the reply is read by ``_proxy.Reader``, the same way for
every API, whatever its shape and whatever a part's role says. A call's text,
a Responses ``program`` item's code included, takes the ``tool_call`` list,
and what the call returned the output list. Not read: one base64 token under
``encrypted_content``, ``signature`` or ``encrypted_index`` in model output,
what a call returned included, and as a ``program`` item's ``fingerprint``,
which the provider signs or encrypts and the caller must send back unchanged.

A reply field this call sent, echoed back with exactly the value it sent, is
the caller's own and is not read. An echo the call did not send, or one that
differs in any way, is read as model output.
"""

from __future__ import annotations

from typing import Any

from jamjet_guardrails._messages import type_name
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.guard import Guard
from jamjet_guardrails.integrations import _proxy
from jamjet_guardrails.integrations._proxy import Api

LABEL = "Guard.openai"
#: The public methods each pass-through resource keeps.
PASS_THROUGH: dict[str, tuple[str, ...]] = {
    "models": ("list", "retrieve", "delete"),
    "files": (
        "create",
        "retrieve",
        "list",
        "delete",
        "content",
        "retrieve_content",
        "wait_for_processing",
    ),
    "embeddings": ("create",),
}
_REFUSAL = (
    "Guard.openai guards chat.completions.create and responses.create and passes "
    "models, files and embeddings through; anything else would reach the client unchecked"
)
BATCHES = (
    "a batch sends prompts and returns model text outside the create calls this proxy "
    "checks; use the unwrapped client for batches"
)


# --- in -------------------------------------------------------------------------


def _chat_request(given: dict[str, object]) -> tuple[list[Any], _proxy.Put]:
    messages = _proxy.message_list(CHAT.path, given.get("messages"))
    return messages, lambda checked: {"messages": checked}


def _responses_request(given: dict[str, object]) -> tuple[list[Any], _proxy.Put]:
    if "prompt" in given:
        raise GuardrailUnavailableError(
            "responses.create prompt is refused: its variables are text this guard would "
            "not read; put that text in input"
        )
    front = []
    if "instructions" in given:
        front = [{"role": "system", "content": _proxy.plain(given["instructions"])}]
    one_string = False
    items: list[Any] = []
    if "input" in given:
        value = _proxy.plain(given["input"])
        if isinstance(value, str):
            items, one_string = [{"role": "user", "content": value}], True
        elif type(value) is list:
            items = value
        else:
            raise TypeError(
                "responses.create input must be a string or a list of items, "
                f"not a {type_name(given['input'])}"
            )

    def put(checked: list[dict[str, Any]]) -> dict[str, object]:
        filled: dict[str, object] = {}
        if front:
            filled["instructions"] = checked[0]["content"]
        rest = checked[len(front) :]
        if "input" in given:
            filled["input"] = rest[0]["content"] if one_string else rest
        return filled

    return [*front, *items], put


CHAT = Api("chat.completions.create", frozenset({"messages", "stream"}), _chat_request)
RESPONSES = Api(
    "responses.create",
    frozenset({"input", "instructions", "prompt", "stream"}),
    _responses_request,
)


def guard_client(guard: Guard, client: Any, *, allow_streaming: bool) -> Any:
    allow = _proxy.bool_option(allow_streaming, "allow_streaming")
    try:
        methods = [client.chat.completions.create, client.responses.create]
    except Exception:  # noqa: BLE001 - anything that cannot be read is not a client
        methods = []
    if not methods or not all(callable(method) for method in methods):
        raise GuardrailUnavailableError(
            f"Guard.openai needs an OpenAI client, with chat.completions.create and "
            f"responses.create, not a {type_name(client)}"
        )
    kinds = {_proxy.is_async(method) for method in methods}
    if len(kinds) != 1:
        raise GuardrailUnavailableError("Guard.openai was given a client that is half async")
    asynchronous = kinds.pop()

    def leaf(api: Api, resource: Any) -> Any:
        return _proxy.create(
            guard, LABEL, api, resource, asynchronous=asynchronous, allow_streaming=allow
        )

    chat_create = leaf(CHAT, lambda: client.chat.completions)
    responses_create = leaf(RESPONSES, lambda: client.responses)
    completions = _proxy.node(LABEL, "chat.completions", {"create": lambda: chat_create}, _REFUSAL)
    chat = _proxy.node(LABEL, "chat", {"completions": lambda: completions}, _REFUSAL)
    responses = _proxy.node(LABEL, "responses", {"create": lambda: responses_create}, _REFUSAL)
    children: dict[str, Any] = {"chat": lambda: chat, "responses": lambda: responses}
    for resource, names in PASS_THROUGH.items():
        found = _proxy.pass_through(LABEL, client, resource, names, _REFUSAL)
        if found is not None:
            children[resource] = found
    return _proxy.node(LABEL, "", children, _REFUSAL, {"batches": BATCHES})
