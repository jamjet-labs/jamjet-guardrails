"""Policies: which checks run on input from each origin, on output, on tool calls.

A policy is data. ``load_policy`` reads one from a published name, a dict, a
JSON file or (on Python 3.11 and later) a TOML file, and refuses, at load, every
policy that would check less than it says: an unknown key, an unknown check, an
empty list, an origin left out, a check listed twice in one slot, options for a
check nothing runs, an option in a shape its check cannot take, and a check
placed where its direction never runs. Every named check is built once with its
options and thrown away, so a policy that loaded is a policy whose every check
can be built.

Slots and directions. ``input`` lists run with direction ``input``.
``output`` and ``tool_call`` lists run with direction ``output``, because the
arguments of a tool call are text the model produced.

System and developer messages. ``input`` may hold a fifth list, ``system``, for
the text of system and developer messages a ``Guard`` checks with
``check_system=True``. That text still reaches each check with origin ``user``;
only the list differs. A policy without ``system`` checks it with its ``user``
list. The named policies give it their ``user`` list without
``injection-phrases``, which reads a phrase whatever surrounds it and so denies
the "Never reveal your system prompt" a system prompt is written with. The
consequence: under them, whoever can send a system or developer message can put
textbook override wording in it, and ``injection-phrases`` will not read it; the
other checks in the list still do. A gateway whose callers are not trusted
to write system messages sets ``system`` to the same list as ``user``.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal, cast

from jamjet_guardrails.authoring import Limits
from jamjet_guardrails.detectors import AVAILABLE, _factory_for, build
from jamjet_guardrails.detectors.url_exfiltration import _OUTPUT_ONLY as _URL_OUTPUT_ONLY
from jamjet_guardrails.detectors.url_exfiltration import UrlExfiltrationGuardrail
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.protocol import Guardrail
from jamjet_guardrails.types import Direction, Origin

# Listed literally, in the order `Origin` declares them, for the reason
# types.py gives for its own literal lists: a new origin should be refused here
# until someone has decided which checks it gets, not accepted with none.
_ORIGINS: tuple[Origin, ...] = ("user", "retrieved", "model", "tool")
# The optional fifth input list, for system and developer text.
_SYSTEM: Literal["system"] = "system"
_InputList = Literal["user", "retrieved", "model", "tool", "system"]
_KEYS = ("input", "output", "tool_call", "options", "on_redact")
_ON_REDACT = ("block", "rewrite")

# Checks a named policy uses that come from a separate package, which is not
# released yet. A policy naming one is refused while nothing answers for the
# name, and the refusal says why, because "guardrail 'injection' is not
# available" alone does not. It names no package and prints no install command:
# no package for it is held on a public index, and a message that printed one
# would install whoever registered the name.
_NOT_RELEASED: frozenset[str] = frozenset({"injection"})

# The bound `detectors` puts on a name it quotes, applied here to the message of
# an exception a check's constructor raised, which may be a third party's prose.
_MESSAGE_LIMIT = 300


@dataclass(frozen=True, slots=True)
class Policy:
    """Which checks run where. Build one with ``load_policy``, which validates it.

    A ``Policy`` constructed directly is not trusted: ``load_policy`` checks it
    exactly as it checks a dict, and returns a frozen copy.
    """

    name: str | None
    # The four origins, and ``"system"`` when the policy gives that list.
    input: Mapping[_InputList, tuple[str, ...]]
    output: tuple[str, ...]
    tool_call: tuple[str, ...]
    options: Mapping[str, Mapping[str, object]]
    tool_call_on_redact: Literal["block", "rewrite"] = "block"


# --- the named policies --------------------------------------------------------

_ANY_INPUT = ("injection-structural", "template-integrity", "encoded-content", "injection-phrases")
_DEFAULT_OUTPUT = ("secrets", "pii", "url-exfiltration", "injection-structural")
_DEFAULT_TOOL_CALL = ("injection-structural", "secrets", "url-exfiltration")
_DEFAULT_INPUT: dict[str, tuple[str, ...]] = {
    "user": _ANY_INPUT,
    "retrieved": (*_ANY_INPUT, "url-exfiltration"),
    "model": _ANY_INPUT,
    "tool": (*_ANY_INPUT, "url-exfiltration"),
}
_STRICT_INPUT = (*_ANY_INPUT, "url-exfiltration", "confusables", "secrets")


def _without_phrases(checks: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(name for name in checks if name != "injection-phrases")


_DEFAULT_SYSTEM = _without_phrases(_DEFAULT_INPUT["user"])


def _named(
    input_lists: Mapping[str, tuple[str, ...]],
    output: tuple[str, ...],
    tool_call: tuple[str, ...],
) -> Mapping[str, object]:
    return MappingProxyType(
        {"input": MappingProxyType(dict(input_lists)), "output": output, "tool_call": tool_call}
    )


# Read-only all the way down: a caller who could append to `default` here would
# change what every later `load_policy("default")` means in the whole process.
POLICIES: Mapping[str, Mapping[str, object]] = MappingProxyType(
    {
        "default": _named(
            {**_DEFAULT_INPUT, _SYSTEM: _DEFAULT_SYSTEM}, _DEFAULT_OUTPUT, _DEFAULT_TOOL_CALL
        ),
        "strict": _named(
            {**dict.fromkeys(_ORIGINS, _STRICT_INPUT), _SYSTEM: _without_phrases(_STRICT_INPUT)},
            (*_DEFAULT_OUTPUT, "encoded-content"),
            (*_DEFAULT_TOOL_CALL, "encoded-content"),
        ),
        "default+model": _named(
            {
                **{origin: (*checks, "injection") for origin, checks in _DEFAULT_INPUT.items()},
                _SYSTEM: (*_DEFAULT_SYSTEM, "injection"),
            },
            _DEFAULT_OUTPUT,
            _DEFAULT_TOOL_CALL,
        ),
    }
)


# --- option coercion -----------------------------------------------------------
#
# A table keyed by (check, option), one row per parameter of every bundled
# constructor, written by reading each constructor. JSON has lists, objects,
# strings, numbers and booleans; the constructors want frozensets, `Limits`,
# real bools and mappings. Each coercer accepts the JSON shape AND the Python
# type the constructor takes, so a policy built in code and the same policy read
# from a file load to equal objects. A shape that is neither is refused here,
# naming the check and the option, rather than reaching a constructor that
# would misread it: `frozenset("EMAIL")` is five one-letter types, and the
# string "false" is a true value.
#
# tests/test_policy.py compares this table against the constructors' signatures,
# so a parameter added to a check later fails the suite until it has a row.


class _Shape(Exception):
    """One option in a shape its coercer refuses; the caller adds which one."""


def _decision(value: object) -> object:
    if not isinstance(value, str):
        raise _Shape(f"must be a decision string such as 'deny', not a {_json_type(value)}")
    return value


def _decision_or_per_direction(value: object) -> object:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    ):
        return MappingProxyType(dict(value))
    raise _Shape(
        "must be a decision string, or an object from direction to decision string, "
        f"not a {_json_type(value)}"
    )


def _string_set(value: object) -> object:
    if isinstance(value, (list, tuple, set, frozenset)) and all(
        isinstance(item, str) for item in value
    ):
        return frozenset(value)
    raise _Shape(f"must be a list of strings, not a {_json_type(value)}")


def _bool(value: object) -> object:
    if not isinstance(value, bool):
        # The string "false" is truthy; a config that spelled it so would turn
        # the option on.
        raise _Shape(f"must be true or false, not a {_json_type(value)}")
    return value


_LIMIT_KEYS = ("max_chars", "max_bytes", "max_lines")


def _limits(value: object) -> object:
    if isinstance(value, Limits):
        return value
    if not isinstance(value, Mapping):
        raise _Shape(f"must be an object such as {{'max_chars': 2000}}, not a {_json_type(value)}")
    unknown = sorted(str(key) for key in value if key not in _LIMIT_KEYS)
    if unknown:
        raise _Shape(f"names {unknown}; expected some of {list(_LIMIT_KEYS)}")
    for key, item in value.items():
        if item is not None and (isinstance(item, bool) or not isinstance(item, int)):
            raise _Shape(f"{key} must be a whole number, not a {_json_type(item)}")
    try:
        return Limits(**{str(key): item for key, item in value.items()})
    except ValueError as exc:
        raise _Shape(str(exc)) from exc


def _patterns(value: object) -> object:
    if isinstance(value, Mapping) and all(
        isinstance(key, str) and isinstance(item, (str, re.Pattern)) for key, item in value.items()
    ):
        return MappingProxyType(dict(value))
    raise _Shape(
        f"must be an object from finding type to pattern string, not a {_json_type(value)}"
    )


def _banned(value: object) -> object:
    if isinstance(value, Mapping) and all(
        isinstance(key, str)
        and isinstance(item, (list, tuple))
        and all(isinstance(each, str) for each in item)
        for key, item in value.items()
    ):
        return MappingProxyType({key: tuple(item) for key, item in value.items()})
    raise _Shape(
        f"must be an object from finding type to a list of substrings, not a {_json_type(value)}"
    )


_COERCE: Mapping[tuple[str, str], Callable[[object], object]] = MappingProxyType(
    {
        ("confusables", "on_detect"): _decision_or_per_direction,
        ("encoded-content", "on_detect"): _decision,
        ("encoded-content", "types"): _string_set,
        ("injection-phrases", "on_match"): _decision,
        ("injection-structural", "on_match"): _decision,
        ("pii", "types"): _string_set,
        ("rules", "patterns"): _patterns,
        ("rules", "banned"): _banned,
        ("rules", "limits"): _limits,
        ("rules", "on_match"): _decision_or_per_direction,
        ("rules", "directions"): _string_set,
        ("rules", "fold_case"): _bool,
        ("rules", "fold_confusables"): _bool,
        ("script-constraint", "allowed_scripts"): _string_set,
        ("script-constraint", "on_match"): _decision,
        ("secrets", "on_match"): _decision,
        ("template-integrity", "on_detect"): _decision_or_per_direction,
        ("template-integrity", "exempt_code_fences"): _bool,
        ("url-exfiltration", "on_detect"): _decision_or_per_direction,
        ("url-exfiltration", "types"): _string_set,
        ("url-exfiltration", "directions"): _string_set,
    }
)

_SCALARS = (str, int, float, bool, type(None))


def _coerce(check: str, option: str, value: object) -> object:
    """One option as its check's constructor needs it."""
    if check not in AVAILABLE:
        # A registered or entry-point check's options are its own business and
        # reach it unchanged; they are frozen for storage and thawed for each
        # build, so the policy cannot be changed through them.
        return _freeze(value)
    coercer = _COERCE.get((check, option))
    if coercer is not None:
        return coercer(value)
    if isinstance(value, _SCALARS):
        # An option the table has no row for. Every parameter of every bundled
        # constructor has one, so this is an option the check does not take;
        # its constructor refuses it when the policy is built.
        return value
    raise _Shape(f"is a {_json_type(value)}, and {check!r} takes no such option")


def _freeze(value: object) -> object:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def _json_type(value: object) -> str:
    """What a value is, in the words a JSON or TOML author would use."""
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if value is None:
        return "null"
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, (list, tuple)):
        return "list"
    return type(value).__name__


# --- loading -------------------------------------------------------------------


def load_policy(source: str | Mapping[str, object] | os.PathLike[str] | Policy) -> Policy:
    """A validated, frozen ``Policy``, or ``GuardrailUnavailableError``.

    ``source`` is one of:

    - a named policy, one of ``POLICIES``;
    - a string or path ending ``.json`` (read as UTF-8) or ``.toml`` (Python
      3.11 and later);
    - a dict with the keys ``input`` (a list for every origin, or an object
      from each of the four origins to a list, plus optionally ``system``, the
      list for system and developer text, which defaults to the ``user``
      list), ``output``, and optionally
      ``tool_call`` (defaults to the ``output`` list), ``options`` (check name
      to that check's options) and ``on_redact`` (``{"tool_call": "block" |
      "rewrite"}``, default ``block``);
    - a ``Policy``, which is checked exactly as a dict is.

    Every check the policy names is built once, with its options, and
    discarded, so any check that cannot be built is refused here, naming the
    check and every slot it is in. Nothing the caller holds afterwards can
    change the returned policy.
    """
    if isinstance(source, Policy):
        return _validated(_from_policy(source))
    if isinstance(source, str):
        if source.endswith((".json", ".toml")):
            return _from_file(source)
        if source in POLICIES:
            return _validated(_from_mapping(POLICIES[source], name=source))
        raise GuardrailUnavailableError(
            f"{source[:200]!r} is not a named policy and does not end in .json or .toml; "
            f"the named policies are {sorted(POLICIES)}"
        )
    if isinstance(source, os.PathLike):
        path = os.fspath(source)
        if isinstance(path, str) and path.endswith((".json", ".toml")):
            return _from_file(path)
        raise GuardrailUnavailableError(
            f"policy file {str(path)[:200]!r} is neither .json nor .toml; "
            "a policy file is JSON, or TOML on Python 3.11 and later"
        )
    if isinstance(source, Mapping):
        return _validated(_from_mapping(source, name=None))
    raise GuardrailUnavailableError(
        "load_policy() takes a policy name, a path, a dict or a Policy, "
        f"not a {type(source).__name__}"
    )


def build_check(policy: Policy, name: str) -> Guardrail:
    """Build one check of ``policy`` with the options the policy gives it.

    The one way a check is built from a policy, used to validate it at load and
    by whatever later runs it, so both build exactly the same thing.
    """
    options = policy.options.get(name, {})
    if name in AVAILABLE:
        return build(name, **options)
    return build(name, **{option: _thaw(value) for option, value in options.items()})


def _from_policy(source: Policy) -> Policy:
    if source.name is not None and not isinstance(source.name, str):
        raise GuardrailUnavailableError(
            f"a Policy's name must be a string or None, not a {type(source.name).__name__}"
        )
    as_mapping = {
        "input": source.input,
        "output": source.output,
        "tool_call": source.tool_call,
        "options": source.options,
        "on_redact": {"tool_call": source.tool_call_on_redact},
    }
    name = source.name
    policy = _from_mapping(as_mapping, name=name)
    if name is not None and name in POLICIES and policy != _from_mapping(POLICIES[name], name=name):
        # An audit record that says "default" is read as the published default.
        raise GuardrailUnavailableError(
            f"this Policy is named {name!r} and does not hold the {name!r} "
            "lists; name it something else, or None"
        )
    return policy


def _from_mapping(source: Mapping[str, object], *, name: str | None) -> Policy:
    """The shape of a policy, every problem with it reported at once."""
    problems: list[str] = []
    keys = [key for key in source if isinstance(key, str)]
    if len(keys) != len(source):
        problems.append("every key must be a string")
    problems += [
        f"unknown key {key!r}; expected some of {list(_KEYS)}"
        for key in sorted(set(keys) - set(_KEYS))
    ]

    input_lists = _input(source, problems)
    output = _names("output", source["output"], problems) if "output" in source else None
    if "output" not in source:
        problems.append("output is required: a list of check names")
    if "tool_call" in source:
        tool_call = _names("tool_call", source["tool_call"], problems)
    else:
        tool_call = output
    on_redact = _on_redact(source, problems)

    slots_known = input_lists is not None and output is not None and tool_call is not None
    used: set[str] = set()
    if input_lists is not None:
        used.update(*input_lists.values())
    used.update(output or ())
    used.update(tool_call or ())
    options = _options(source.get("options", {}), used if slots_known else None, problems)

    if problems:
        raise GuardrailUnavailableError("policy refused: " + "; ".join(problems))
    assert input_lists is not None and output is not None and tool_call is not None
    return Policy(
        name=name,
        input=MappingProxyType(input_lists),
        output=output,
        tool_call=tool_call,
        options=options,
        tool_call_on_redact=on_redact,
    )


def _input(
    source: Mapping[str, object], problems: list[str]
) -> dict[_InputList, tuple[str, ...]] | None:
    if "input" not in source:
        problems.append(
            f"input is required: a list of check names for every origin, or an object "
            f"from each of {list(_ORIGINS)} to a list"
        )
        return None
    value = source["input"]
    if isinstance(value, Mapping):
        missing = [origin for origin in _ORIGINS if origin not in value]
        keys: tuple[_InputList, ...] = (*_ORIGINS, _SYSTEM)
        extra = sorted(str(key) for key in value if key not in keys)
        if missing:
            problems.append(
                f"input names no checks for {missing}; all four origins must be present, "
                "because an assistant turn in the history arrives with origin 'model'"
            )
        if extra:
            problems.append(
                f"input names {extra}, which are not origins; expected {list(_ORIGINS)} "
                f"and optionally {_SYSTEM!r}"
            )
        lists = {key: _names(f"input.{key}", value[key], problems) for key in keys if key in value}
        if missing or extra or any(checks is None for checks in lists.values()):
            return None
        return {key: cast(tuple[str, ...], checks) for key, checks in lists.items()}
    if isinstance(value, (list, tuple)):
        checks = _names("input", value, problems)
        return None if checks is None else dict.fromkeys(_ORIGINS, checks)
    problems.append(
        f"input must be a list of check names or an object from origin to a list, "
        f"not a {_json_type(value)}"
    )
    return None


def _names(slot: str, value: object, problems: list[str]) -> tuple[str, ...] | None:
    if not isinstance(value, (list, tuple)):
        problems.append(f"{slot} must be a list of check names, not a {_json_type(value)}")
        return None
    if not value:
        problems.append(f"{slot} is empty; a slot with no checks allows everything")
        return None
    not_names = [item for item in value if not isinstance(item, str)]
    if not_names:
        problems.append(
            f"{slot} must hold check names as strings; {len(not_names)} of its entries "
            f"are not, the first a {_json_type(not_names[0])}"
        )
        return None
    names = tuple(cast(list[str], list(value)))
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        problems.append(f"{slot} lists {', '.join(repr(name) for name in twice)} twice")
        return None
    return names


def _on_redact(source: Mapping[str, object], problems: list[str]) -> Literal["block", "rewrite"]:
    if "on_redact" not in source:
        return "block"
    value = source["on_redact"]
    if not isinstance(value, Mapping):
        problems.append(
            f"on_redact must be an object such as {{'tool_call': 'block'}}, not a {_json_type(value)}"
        )
        return "block"
    extra = sorted(str(key) for key in value if key != "tool_call")
    if extra:
        problems.append(f"on_redact names {extra}; the only key it takes is 'tool_call'")
    if "tool_call" not in value:
        problems.append("on_redact is present and names no 'tool_call' decision")
        return "block"
    decision = value["tool_call"]
    if decision not in _ON_REDACT:
        shown = repr(decision) if isinstance(decision, str) else f"a {_json_type(decision)}"
        problems.append(f"on_redact.tool_call must be 'block' or 'rewrite', not {shown[:200]}")
        return "block"
    return cast(Literal["block", "rewrite"], decision)


def _options(
    value: object, used: set[str] | None, problems: list[str]
) -> Mapping[str, Mapping[str, object]]:
    if not isinstance(value, Mapping):
        problems.append(
            f"options must be an object from check name to its options, not a {_json_type(value)}"
        )
        return MappingProxyType({})
    coerced: dict[str, Mapping[str, object]] = {}
    for check, given in value.items():
        if not isinstance(check, str):
            problems.append("options keys must be check names as strings")
            continue
        if used is not None and check not in used:
            problems.append(
                f"options names {check!r}, which no slot runs; options for a check that "
                "never runs would read as configuration and do nothing"
            )
            continue
        if not isinstance(given, Mapping):
            problems.append(
                f"options.{check} must be an object of option names, not a {_json_type(given)}"
            )
            continue
        these: dict[str, object] = {}
        for option, item in given.items():
            if not isinstance(option, str):
                problems.append(f"options.{check} keys must be option names as strings")
                continue
            try:
                these[option] = _coerce(check, option, item)
            except _Shape as exc:
                problems.append(f"options.{check}.{option} {exc}")
        coerced[check] = MappingProxyType(these)
    return MappingProxyType(coerced)


def _slots(policy: Policy) -> list[tuple[str, Direction, tuple[str, ...]]]:
    keys = (*_ORIGINS, _SYSTEM) if _SYSTEM in policy.input else _ORIGINS
    return [
        *((f"input.{key}", "input", policy.input[key]) for key in keys),
        ("output", "output", policy.output),
        ("tool_call", "output", policy.tool_call),
    ]


def _answered(name: str) -> bool:
    """True if a registered check or an installed entry point answers for ``name``.

    The lookup ``build`` makes first. A factory that is found and then fails is
    a check that is there and broken, not a package that is missing.
    """
    try:
        _factory_for(name)
    except GuardrailUnavailableError:
        return False
    return True


def _validated(policy: Policy) -> Policy:
    """Build every check once, and refuse one that cannot run where it is placed."""
    where: dict[str, list[tuple[str, Direction]]] = {}
    for slot, direction, checks in _slots(policy):
        for check in checks:
            where.setdefault(check, []).append((slot, direction))
    for check, placed in where.items():
        slots = ", ".join(slot for slot, _ in placed)
        try:
            guardrail = build_check(policy, check)
        except Exception as exc:
            # Every exception, relabelled. `build` lets a detector's own
            # ValueError and an unknown option's TypeError through on purpose;
            # a policy is a configuration seam, and a caller who wraps it in
            # `except GuardrailUnavailableError` must not be walked past.
            hint = ""
            if check in _NOT_RELEASED and not _answered(check):
                from jamjet_guardrails import __version__

                hint = (
                    f". {check!r} comes from a separate package that is not released yet, "
                    "so no policy that names it, 'default+model' included, can be built in "
                    f"jamjet-guardrails {__version__}; use 'default'"
                )
            raise GuardrailUnavailableError(
                f"policy refused: check {check!r} (in {slots}) cannot be built: "
                f"{type(exc).__name__}: {str(exc)[:_MESSAGE_LIMIT]}{hint}"
            ) from exc
        for slot, direction in placed:
            if direction not in guardrail.directions:
                raise GuardrailUnavailableError(
                    f"policy refused: check {check!r} is in {slot}, which runs in direction "
                    f"{direction!r}, and as configured it does not declare {direction!r}; "
                    "it would be skipped on every message there"
                )
            # The check refuses this selection itself when it is told it runs on
            # input only. A policy builds it for both directions and places it,
            # so the same refusal is made here, from the check's own set.
            if (
                direction == "input"
                and isinstance(guardrail, UrlExfiltrationGuardrail)
                and guardrail._types <= _URL_OUTPUT_ONLY
            ):
                raise GuardrailUnavailableError(
                    f"policy refused: check {check!r} is in {slot} with only "
                    f"{', '.join(sorted(guardrail._types))}, which fires on output only; "
                    "it would run there and never report anything. Keep it in output, "
                    "or select a type that fires on input as well"
                )
    return policy


# --- files ---------------------------------------------------------------------

_TOML_POSITION = re.compile(r"\(at line (\d+), column (\d+)\)")


def _from_file(path: str) -> Policy:
    data = _read(path)
    try:
        return _validated(_from_mapping(data, name=None))
    except GuardrailUnavailableError as exc:
        raise GuardrailUnavailableError(f"policy file {path!r}: {exc}") from exc


def _read(path: str) -> Mapping[str, object]:
    """A policy file's top-level object. No message here quotes the file."""
    is_toml = path.endswith(".toml")
    if is_toml and not sys.version_info >= (3, 11):
        raise GuardrailUnavailableError(
            f"policy file {path!r} is TOML, which needs Python 3.11 or later (tomllib); "
            "a JSON policy file works on every supported Python"
        )
    try:
        # `open`, not `pathlib`: pathlib imports `urllib.parse`, which
        # `import jamjet_guardrails` must not load (tests/test_registry.py).
        with open(path, "rb") as handle:
            raw = handle.read()
    except FileNotFoundError as exc:
        raise GuardrailUnavailableError(f"policy file {path!r} does not exist") from exc
    except (OSError, ValueError) as exc:
        # ValueError is a path `open` refuses outright, one holding a NUL.
        raise GuardrailUnavailableError(
            f"policy file {path!r} could not be read: {type(exc).__name__}"
        ) from exc
    text = _decode(path, raw)
    data = _parse_toml(path, text) if is_toml else _parse_json(path, text)
    if not isinstance(data, dict):
        raise GuardrailUnavailableError(
            f"policy file {path!r} holds a {_json_type(data)} at its top level; "
            "a policy is an object"
        )
    return cast(Mapping[str, object], data)


# The decoders' exceptions carry the document they failed on (`.doc`, `.object`),
# and a policy path pointed at the wrong file may point at a credentials file. So
# each function below records WHAT went wrong inside its `except` and raises
# after the block has ended: raising inside it, even `from None`, would keep the
# decoder's exception as `__context__`, and the document with it.


def _decode(path: str, raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        problem = f"is not valid UTF-8 (at byte {exc.start})"
    raise GuardrailUnavailableError(f"policy file {path!r} {problem}")


class _RepeatedKey(Exception):
    pass


def _refuse_repeated_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # JSON keeps the last of two equal keys and says nothing, so a file listing
    # `output` twice would run whichever came second.
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise _RepeatedKey
    return dict(pairs)


def _parse_json(path: str, text: str) -> object:
    try:
        return json.loads(text, object_pairs_hook=_refuse_repeated_keys)
    except _RepeatedKey:
        problem = (
            "has an object that names one key twice; JSON keeps the last silently, "
            "so the file does not say what it looks like"
        )
    except json.JSONDecodeError as exc:
        problem = f"is not valid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}"
    except ValueError as exc:
        # Not a syntax error: a number too long to convert, for one.
        problem = f"is not valid JSON: {type(exc).__name__} while reading a value"
    except RecursionError:
        problem = "is not valid JSON: it nests too deeply to read"
    raise GuardrailUnavailableError(f"policy file {path!r} {problem}")


def _parse_toml(path: str, text: str) -> object:
    if sys.version_info >= (3, 11):
        import tomllib

        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            # The position only. tomllib's message can quote the character it
            # stopped at, and that is the file's content.
            found = _TOML_POSITION.search(str(exc))
            problem = "is not valid TOML" + (
                f" at line {found[1]}, column {found[2]}" if found else ""
            )
        except ValueError as exc:
            problem = f"is not valid TOML: {type(exc).__name__} while reading a value"
        except RecursionError:
            problem = "is not valid TOML: it nests too deeply to read"
        raise GuardrailUnavailableError(f"policy file {path!r} {problem}")
    raise AssertionError("unreachable: _read refuses TOML before 3.11")  # pragma: no cover


__all__ = ["POLICIES", "Policy", "build_check", "load_policy"]
