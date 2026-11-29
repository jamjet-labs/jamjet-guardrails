# OpenAI Agents SDK

This recipe puts one jamjet-guardrails `Guard` on the places content enters or
leaves an OpenAI Agents SDK agent: the user's input, the arguments the model
writes for each function tool and MCP tool, each of those tools' output, and
the agent's final output. A tag-smuggled instruction stops the run before the
model sees it, a credential or an email address in a tool result or a reply is
redacted before it goes any further, and a tool call whose arguments carry one
does not run.

Verified against `openai-agents` 0.23.1, on Python 3.12, by a CI job that runs
[tests/test_recipes.py](../../tests/test_recipes.py) against that release. The
tests drive the SDK's real `Runner` with a scripted model that records what it
was sent, so no network and no API key are involved.

```console
pip install jamjet-guardrails "openai-agents==0.23.1"
```

## The code

Copy the file into your project. `guarded_agent` builds an agent with every
guardrail attached, and `answer` runs one turn. It takes plain functions or
`FunctionTool` objects, such as those from `@function_tool` or
`agent.as_tool()`, and MCP servers through `mcp_servers`.

Each guardrail is one call to `GUARD`, a `Guard` built from the recipe's own
policy, with its answer mapped onto what the SDK lets that guardrail do. The
policy runs the three checks in `CHECKS` in every slot: on input from every
origin, on output and on tool calls. It has no `system` list, so text in a
system or developer message runs the same checks as user text. The library
also ships named policies, `default` and `strict`, with other lists; this
recipe does not use them, because it pins its own list.

Every check is awaited through `Guard`'s async methods (`ainput`, `acheck`,
`acheck_messages`, `acheck_tool_call`, `acheck_tool_result`), which run the
check in a worker thread, so the SDK's event loop is not blocked while a check
runs.

<!-- file: docs/recipes/openai_agents_guardrail.py -->
```python
"""jamjet-guardrails in the request path of an OpenAI Agents SDK agent.

Four guardrails on one `Guard`: the user's input, the arguments the model
writes for each tool, every tool output, and the agent's final output. Verified
against openai-agents 0.23.1.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agents import (
    Agent,
    AgentOutputSchemaBase,
    FunctionTool,
    GuardrailFunctionOutput,
    OutputGuardrailTripwireTriggered,
    RunContextWrapper,
    Runner,
    ToolGuardrailFunctionOutput,
    ToolInputGuardrailData,
    ToolOutputGuardrailData,
    TResponseInputItem,
    function_tool,
    input_guardrail,
    output_guardrail,
    tool_input_guardrail,
    tool_output_guardrail,
)
from agents.mcp import MCPServer
from pydantic import BaseModel, TypeAdapter, ValidationError

from jamjet_guardrails import Blocked, Guard, GuardResult

CHECKS = ["injection-structural", "pii", "secrets"]

# The same checks everywhere. `check_system=True` because an input list passed
# to `Runner.run` can carry a conversation replayed from elsewhere.
GUARD = Guard({"input": CHECKS, "output": CHECKS, "tool_call": CHECKS}, check_system=True)


async def screen_input(text: str) -> str:
    """Await before `Runner.run`: returns the text to send, redacted where needed.

    Input guardrails can stop a run but cannot change its input, so redaction
    has to happen here, before the run starts. Raises `Blocked` on deny.
    """
    return await GUARD.ainput(text)


def _plain(value: Any) -> Any:
    """`value` as JSON-ready data, with every string exactly as it was."""
    if isinstance(value, BaseModel):
        return _plain(value.model_dump(mode="json"))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    # A repr escapes invisible characters into text no check can see, so
    # anything else is refused rather than checked as its repr.
    raise TypeError(f"cannot check a {type(value).__name__} without losing characters")


def as_text(value: Any) -> str:
    """The text a check reads: a string as itself, anything else as its JSON.

    `ensure_ascii=False` keeps invisible characters as characters rather than
    `\\u` escapes the checks cannot see.
    """
    return value if isinstance(value, str) else json.dumps(_plain(value), ensure_ascii=False)


def _refused_redaction(result: GuardResult) -> bool:
    """A deny that is only a redaction the guard would not pass on.

    No check denied, and every refusal sits where a check redacted. A refusal
    with no redaction under it, such as arguments that cannot be read, is a
    deny like any other.
    """
    redacted = {item.field for item in result.items if item.result.decision == "redact"}
    return (
        result.decision == "deny"
        and all(item.result.decision != "deny" for item in result.items)
        and all(entry.field in redacted for entry in result.refused)
    )


# Encoded payloads, which the whole-item reading below leaves blank: the base64
# token of a `data:` URL anywhere, and one base64 token under one of these keys.
PAYLOAD_KEYS = ("file_data", "data", "encrypted_content", "signature")
_TOKEN = "[A-Za-z0-9+/_-]+=*"
_BASE64 = re.compile(_TOKEN)
# The group is what stays: the scheme, media type and parameters are text.
_DATA_URL = re.compile(rf"(\s*[dD][aA][tT][aA]:[^,]*;base64,){_TOKEN}")


def blanked(value: Any, key: object = None) -> Any:
    """A copy of JSON-ready `value` with every encoded payload's token removed.

    Nothing in one unbroken token is readable, and a key-shaped run inside a
    provider's encrypted blob would trip an ordinary conversation by chance.
    What comes before a `data:` URL's token goes to the provider as text, so it
    stays and is read.
    """
    if isinstance(value, str):
        if key in PAYLOAD_KEYS and _BASE64.fullmatch(value):
            return ""
        data_url = _DATA_URL.fullmatch(value)
        return data_url.group(1) if data_url else value
    if isinstance(value, dict):
        return {name: blanked(item, name) for name, item in value.items()}
    if isinstance(value, list):
        return [blanked(item) for item in value]
    return value


@input_guardrail(run_in_parallel=False)
async def jamjet_input(
    ctx: RunContextWrapper[Any], agent: Agent[Any], input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    """Trips on anything but `allow`, because it cannot rewrite what it is given.

    `run_in_parallel=False` makes the SDK finish this check before the model is
    called. Its default runs the two side by side, so a tripped input may
    already have been sent.
    """
    if isinstance(input, str):
        results = [await GUARD.acheck(input)]
    else:
        results = [await GUARD.acheck_messages(input)]
        # Each item once more, whole, as one text: every field, whatever its key,
        # type or nesting, read as the recipe read it before `Guard`.
        results += [await GUARD.acheck(as_text(blanked(_plain(item)))) for item in input]
    return GuardrailFunctionOutput(
        output_info=[each["record"] for r in results for each in r.to_dict()["items"]],
        tripwire_triggered=any(result.decision != "allow" for result in results),
    )


@tool_input_guardrail
async def jamjet_tool_input(data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
    """The arguments the model wrote for a tool, before the tool runs.

    This is the direction data leaves in: a model that puts a credential into
    `send_email(body=...)`. The guard does not pass a redaction on, so on
    `redact` the tool does not run and the model is told why, without the
    content.
    """
    result = await GUARD.acheck_tool_call(data.context.tool_name, data.context.tool_arguments)
    record = result.to_dict()
    if result.decision == "allow":
        return ToolGuardrailFunctionOutput.allow(output_info=record)
    if _refused_redaction(result):
        return ToolGuardrailFunctionOutput.reject_content(
            message=f"jamjet-guardrails {Blocked(result)}", output_info=record
        )
    return ToolGuardrailFunctionOutput.raise_exception(output_info=record)


@tool_output_guardrail
async def jamjet_tool_output(data: ToolOutputGuardrailData) -> ToolGuardrailFunctionOutput:
    """A tool's result on its way into the model, which is where a retrieved page arrives.

    The one place the SDK lets a guardrail replace content: `reject_content`
    gives the model a message in place of the tool's result, and on `redact`
    that message is the redacted result.
    """
    result = await GUARD.acheck_tool_result(data.context.tool_name, as_text(data.output))
    record = result.to_dict()
    if result.text is None:
        return ToolGuardrailFunctionOutput.raise_exception(output_info=record)
    if result.decision == "redact":
        return ToolGuardrailFunctionOutput.reject_content(message=result.text, output_info=record)
    return ToolGuardrailFunctionOutput.allow(output_info=record)


@output_guardrail
async def jamjet_output(
    ctx: RunContextWrapper[Any], agent: Agent[Any], output: Any
) -> GuardrailFunctionOutput:
    """Trips on anything but `allow`. On `redact` the redacted reply rides along
    in `output_info`, for `answer` below to send instead."""
    result = await GUARD.acheck(as_text(output), direction="output")
    record = result.to_dict()
    if result.decision == "redact":
        record["redacted"] = result.text
    return GuardrailFunctionOutput(
        output_info=record, tripwire_triggered=result.decision != "allow"
    )


def guard_tool(tool: Callable[..., Any] | FunctionTool) -> FunctionTool:
    """A function tool with the tool guardrails attached.

    A plain function is decorated here. An existing `FunctionTool`, such as one
    from `@function_tool` or `agent.as_tool()`, is copied with ours added to its
    own guardrails, so the caller's object is left as it was.
    """
    if isinstance(tool, FunctionTool):
        guarded = copy.copy(tool)
        guarded.tool_input_guardrails = [*(tool.tool_input_guardrails or []), jamjet_tool_input]
        guarded.tool_output_guardrails = [*(tool.tool_output_guardrails or []), jamjet_tool_output]
        return guarded
    if not callable(tool) or not hasattr(tool, "__name__"):
        raise TypeError(
            f"{type(tool).__name__} cannot be guarded: the SDK runs tool guardrails on "
            "function tools only, so pass a function, a FunctionTool or an MCP server"
        )
    return function_tool(
        tool,
        tool_input_guardrails=[jamjet_tool_input],
        tool_output_guardrails=[jamjet_tool_output],
    )


def guard_mcp_server(server: MCPServer) -> MCPServer:
    """An MCP server whose every tool gets the tool guardrails.

    The same as passing `tool_input_guardrails` and `tool_output_guardrails`
    to the server's constructor, for a server built elsewhere.
    """
    server.tool_input_guardrails = [*(server.tool_input_guardrails or []), jamjet_tool_input]
    server.tool_output_guardrails = [*(server.tool_output_guardrails or []), jamjet_tool_output]
    return server


def guarded_agent(
    name: str,
    instructions: str,
    tools: Sequence[Callable[..., Any] | FunctionTool],
    model: Any = None,
    output_type: Any = None,
    mcp_servers: Sequence[MCPServer] = (),
) -> Agent[Any]:
    """An agent with every guardrail attached."""
    return Agent(
        name=name,
        instructions=instructions,
        model=model,
        output_type=output_type,
        tools=[guard_tool(tool) for tool in tools],
        mcp_servers=[guard_mcp_server(server) for server in mcp_servers],
        input_guardrails=[jamjet_input],
        output_guardrails=[jamjet_output],
    )


async def answer(agent: Agent[Any], text: str) -> Any:
    """One turn: screen the input, run the agent, send the redacted reply on `redact`.

    A denied input raises `Blocked`. A denied reply or tool output re-raises the
    SDK's own tripwire exception, which carries the audit record. With an
    `output_type`, a redacted reply comes back as that type.
    """
    try:
        result = await Runner.run(agent, await screen_input(text))
    except OutputGuardrailTripwireTriggered as tripped:
        if tripped.guardrail_result.guardrail is not jamjet_output:
            raise
        redacted = tripped.guardrail_result.output.output_info.get("redacted")
        if redacted is None:
            raise
        output_type = agent.output_type
        if output_type is None or output_type is str:
            return redacted
        if isinstance(output_type, AgentOutputSchemaBase):
            # A schema object decides its own parsing; the reply stays on the tripwire.
            raise
        try:
            return TypeAdapter(output_type).validate_json(redacted)
        except ValidationError:
            raise tripped from None
    return result.final_output
```

## How decisions map

The SDK gives each kind of guardrail different powers, so the same decision
does different things in each place.

| Where | `allow` | `redact` | `deny` |
|---|---|---|---|
| Input (`jamjet_input`) | passes | trips the tripwire | trips the tripwire |
| Tool arguments (`jamjet_tool_input`) | the tool runs | the tool does not run; the model is told it was refused | raises `ToolInputGuardrailTripwireTriggered`, as do arguments the guard cannot read |
| Tool output (`jamjet_tool_output`) | passes | the model gets the redacted result instead | raises `ToolOutputGuardrailTripwireTriggered` |
| Final output (`jamjet_output`) | passes | trips; `answer` returns the redacted reply | trips; `answer` re-raises |

**Input guardrails cannot rewrite.** `GuardrailFunctionOutput` has two fields,
`output_info` and `tripwire_triggered`, and nothing that replaces the input. So
`jamjet_input` trips on `redact` as well as on `deny`: passing the input on
unchanged would send the model the very text the guard said to redact. The
redaction happens before the run instead, in `screen_input`, which `answer`
awaits first. Text that `screen_input` has redacted comes back as `allow` from
the input guardrail, so the two do not fight. The input guardrail stays as the
check on whatever reaches `Runner.run` without going through `screen_input`.
Given a list of items, it reads every one with `check_messages`: message text
and text parts, items that are not messages, such as a tool output carried in a
conversation history, and system and developer messages, because the guard is
built with `check_system=True` and such a list can be a conversation replayed
from elsewhere. A message whose role the library does not know, such as
`critic`, is refused, and that trips the guardrail
(`test_agents_input_guardrail_refuses_a_role_the_library_does_not_know`).

**Every item is read twice.** `check_messages` reads an item by its
structure: it knows roles, decodes escaped tool arguments, and reads text, tool
outputs, file names and any key or part type it does not know. In the media
parts it does know, it skips the media: an image or file URL, a file id, file
data, audio data and a video URL, and also signatures and encrypted reasoning
when each is one string.
It reads a label such as `detail` only when the label is not a plain
identifier. So the recipe reads each item once more, whole, the way the recipe
before `Guard` read it: the item's JSON as one text, with origin `user`. That
reading sees every field, whatever its key, type or nesting, so a media URL, a
file id or a file name with a credential, an email address or hidden characters
in it trips the guardrail. Each item adds two kinds of record to `output_info`:
the structural ones and one for the whole item.
`test_agents_input_guardrail_reads_every_field_of_every_item` holds this for
every shape in its table, and
`test_agents_input_guardrail_trips_wherever_the_old_recipe_did` holds the new
recipe to the old one over the same table.

**What is not read.** Before the second reading, and only for it, the recipe
blanks encoded payloads. An encoded payload can be megabytes of one unbroken
token in which nothing is readable, and a run inside a provider's encrypted blob
can look like a key by chance and trip an ordinary replayed conversation. The
library leaves the same values unread for the same reason.
This is the complete list of what is not read:

- `data:` URLs: the base64 token of any string that is a base64 data URL,
  wherever it sits: the scheme in any letter case after leading whitespace, a
  media type and parameters, a `;base64,` marker, then one base64 token. Only the
  token is blanked. The scheme, media type and parameters before it are read.
- `file_data`: one base64 or url-safe base64 token under this key
- `data`: the same, under this key, as in `input_audio.data` or a
  `redacted_thinking` block
- `encrypted_content`: the same, under this key, as in a `reasoning` item
- `signature`: the same, under this key, as in a `thinking` block

Nothing inside a blanked token is checked: text in an image, the contents of a
document and a transcript in audio all pass. Anything else is read: free text,
a token with a space in it, a `data:` URL that carries plain text, and the text
before a data URL's token, so a credential, an email address or hidden
characters in its media type or a parameter trips the guardrail. Where
`check_messages` reads a string itself, as in a part type it does not know, it
reads a payload there too. The recipe before `Guard` read these payloads as
text, which caught only what happened to survive the encoding.
`test_agents_input_guardrail_leaves_declared_payloads_unread` recomputes the
list with a token that would trip if it were read, and
`test_the_agents_page_lists_exactly_the_blanking_rules_in_the_code` holds this
list to the code's `PAYLOAD_KEYS` and `_DATA_URL`.

A value under `file_data`, `data`, `encrypted_content` or `signature` that is
one unbroken run of base64 characters is not read, so a bare credential, a card
number or any single word or digit run placed there passes. The base64
characters are letters, digits, `+`, `/`, `-` and `_`, with `=` at the end. The
library redacts a credential or a card number it reads as text, and the same
value with a space and a word after it is read here and trips.
`test_agents_one_bare_token_under_a_payload_key_passes_unread` holds both, and
`test_the_page_and_the_changelog_say_what_passes_under_a_payload_key` holds
this paragraph's first sentence to the code's `PAYLOAD_KEYS`.

**Input guardrails run beside the model by default.** The SDK's default for
`input_guardrail` is `run_in_parallel=True`, which starts the model call while
the check is still running, so by the time a tripwire fires the model may
already have the input. The recipe sets `run_in_parallel=False`, and
`test_agents_input_guardrail_runs_before_the_model` holds it there.

**Tool outputs can be replaced.** A tool output guardrail can return
`reject_content(message=...)`, and the model receives that message in place of
the tool's result. On `redact` the message is the redacted result, so this is
the one place the SDK lets the guard rewrite content in flight. It matters
because a tool result is how a retrieved page reaches the model.

**Tool arguments cannot be rewritten.** A tool input guardrail can let the call
run, refuse it with a message to the model, or halt the run. A `Guard` does not
pass a redaction of tool-call arguments on unless its policy says
`on_redact: {"tool_call": "rewrite"}`, and this policy does not, so a redaction
there comes back as a deny with the call refused. `jamjet_tool_input` reads
which kind of deny it is from the result itself: when no check denied and every
refusal sits where a check redacted, the tool does not run and the model is
told which checks fired but not what they found, and the run goes on. Any
other deny halts the run, and so do arguments the guard refuses to read, such
as JSON that names one key twice. This is the direction data leaves in, a model
writing a credential into `send_email(body=...)`. It costs something: `pii`
refuses a tool whose arguments legitimately carry an email address, such as a
`to` field. The guard checks the arguments with their JSON escapes undone,
because a model can write a hidden character as a `\u` escape pair.

**Final outputs cannot be rewritten either.** An output guardrail can only trip.
On `redact` the redacted reply travels in `output_info`, and `answer` catches
`OutputGuardrailTripwireTriggered` and returns it, parsed back into the agent's
`output_type` when it has one. When `output_type` is a schema object rather
than a type, `answer` re-raises and the redacted reply stays in `output_info`.
On `deny` there is no `redacted` key and `answer` re-raises. A tripwire from any other output guardrail is re-raised
untouched.

**Structured values are checked as JSON, never as a repr.** A `Guard` checks
strings, so `as_text` turns a tool's result or a structured reply into one. A
pydantic model
is turned into data with `model_dump(mode="json")` and a dataclass with
`dataclasses.asdict`, then written with `json.dumps(..., ensure_ascii=False)`.
A repr escapes a tag character into the six letters `\U000e0069`, which no
check reads as a tag character, so a value the recipe cannot turn into JSON
raises instead of being checked as its repr.

**MCP tools get the same tool guardrails.** `guard_mcp_server` adds them to an
MCP server's `tool_input_guardrails` and `tool_output_guardrails`, which the
SDK applies to every tool that server exposes. To build the server yourself,
pass them to its constructor instead:
`MCPServerStdio(params, tool_input_guardrails=[jamjet_tool_input], tool_output_guardrails=[jamjet_tool_output])`.
`test_agents_mcp_tool_outputs_are_checked` runs this through the SDK's MCP
path with an in-memory server.

## What the provenance gives you

The recipe writes no record of its own. Every guardrail puts the library's
record in `output_info`, so it is on the exception when a tripwire fires and on
the run result when one does not. The input guardrail's `output_info` is a list
with one `audit_record` per text it checked, the whole-item readings included. The other three put the call's
record there, `GuardResult.to_dict()`, which holds the same `audit_record` for
each string it checked, and on a redacted reply `jamjet_output` adds the
`redacted` text beside it. `test_agents_the_records_in_output_info_are_the_librarys`
holds both to what `audit_record` writes for the same text. Each record has the
combined decision, and for each check its name, its version, its own decision,
the spans it matched, and `saw`, the SHA-256 of the exact text it inspected,
and no content. Log it and you can say afterwards which check at which version
made a decision about which text, without having stored the text.

## Where this does not reach

The SDK decides where guardrails run, and its
[guardrails documentation](https://openai.github.io/openai-agents-python/guardrails/)
sets out the boundaries this recipe inherits:

- Input guardrails run only for the first agent in a run, and output guardrails
  only for the agent that produces the final output. Handoffs in between are
  not checked by either.
- Tool guardrails run only on function tools and MCP tools. Hosted tools such
  as `WebSearchTool` and `FileSearchTool` do not go through them, so a page a
  hosted search tool retrieves reaches the model unchecked by this recipe.
  `guarded_agent` refuses a hosted tool with a `TypeError` rather than attach
  it unguarded.
- Streamed replies are not protected by the output guardrail. `answer` uses
  `Runner.run`. With `Runner.run_streamed`, the reply reaches your stream as
  it is generated, and the output guardrail runs on the final output after
  that, so a `redact` or `deny` on the reply fires when the client already has
  the text. The streamed path is not tested here.
- Encoded media and encrypted reasoning in an input list are not read. The
  list is under "What is not read" above.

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
- `pii` false positives cost more here than in a plain `Guard` call, because on
  the input side a `redact` trips the run when the input did not go through
  `screen_input`.

To add a check, add its name to `CHECKS`. [docs/checks.md](../checks.md) lists
them all, with what each one catches and misses.
