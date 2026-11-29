"""``Guard.openai``: where the Chat Completions and Responses APIs carry text.

In: ``chat.completions.create`` ``messages``; ``responses.create`` ``input``
(a string is one user message) after ``instructions``, which goes in front as a
system message; and every other string in ``extra_body``, as user input.
Refused: Responses ``prompt``, whose variables are text this guard would not
read. Not read: tool and function definitions (``tools``, ``functions``),
``response_format`` and ``text`` format schemas, ``prediction``, ``metadata``,
``user``, ``stop``, ``extra_query`` and ``extra_headers``.
``previous_response_id``, ``conversation`` and item references point at text
the provider has stored, which this call does not carry and this proxy does
not read.

Out: the whole reply, walked as ``Guard._check_reply`` walks any shape, except
the ``NEVER_READ`` metadata at the top of the reply and of each chat choice.
Each chat choice's ``message`` is walked as an assistant message, so its tool
calls run the ``tool_call`` list; each Responses ``output`` item is walked as
an item; everything else in the reply (filter results, provider fields,
``error``, the echoed request, the wire ``output_text``) is walked as text.
"""

from __future__ import annotations

from typing import Any

from jamjet_guardrails._messages import type_name
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.guard import Guard
from jamjet_guardrails.integrations import _proxy
from jamjet_guardrails.integrations._proxy import Api, Write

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


# --- out ------------------------------------------------------------------------


def _chat_reply(copy: dict[str, Any]) -> list[tuple[dict[str, Any], Write]]:
    pairs: list[tuple[dict[str, Any], Write]] = []
    top = _proxy.walked(copy)
    choices = copy.get("choices")
    if type(choices) is list:
        rests: list[Any] = []
        for choice in choices:
            if type(choice) is dict and type(choice.get("message")) is dict:
                pairs.append(_proxy.as_message(choice["message"], choice["message"]))
                rests.append(_proxy.walked(choice, "message"))
            else:
                rests.append(choice)
        top["choices"] = rests
    pairs.append(_proxy.metadata_message(top, copy))
    return pairs


def _responses_reply(copy: dict[str, Any]) -> list[tuple[dict[str, Any], Write]]:
    pairs: list[tuple[dict[str, Any], Write]] = []
    output = copy.get("output")
    if type(output) is list:
        # An item that is not a mapping is walked too, and the walk refuses it.
        pairs = [(item, _proxy.into(item)) for item in output]
    pairs.append(_proxy.metadata_message(_proxy.walked(copy, "output"), copy))
    return pairs


CHAT = Api("chat.completions.create", frozenset({"messages", "stream"}), _chat_request, _chat_reply)
RESPONSES = Api(
    "responses.create",
    frozenset({"input", "instructions", "prompt", "stream"}),
    _responses_request,
    _responses_reply,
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
