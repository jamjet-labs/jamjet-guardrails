"""Policies: which checks run on input from each origin, on output, on tool calls.

Every refusal here is the one this package makes everywhere: a configuration
that would check less than it says is refused when it is loaded, not when the
first message arrives. A policy is the configuration most callers will write
by hand, in a file, so it is where a typo, a key that lost its value or an
option in the wrong JSON shape is most likely to come from.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from _entry_points import FakeEntryPoints
from jamjet_guardrails import POLICIES, Limits, Policy, load_policy, register
from jamjet_guardrails.authoring import PatternGuardrail
from jamjet_guardrails.detectors import AVAILABLE
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.policy import _COERCE, build_check
from jamjet_guardrails.protocol import Guardrail
from jamjet_guardrails.types import Context, Direction, Origin

ORIGINS: tuple[Origin, ...] = ("user", "retrieved", "model", "tool")
OUT = Context(direction="output", origin="model")

# The lists the named policies publish. Written out rather than read back from
# POLICIES, so a change to a named policy has to change this file too.
ANY_INPUT = (
    "injection-structural",
    "template-integrity",
    "encoded-content",
    "injection-phrases",
)
DEFAULT_OUTPUT = ("secrets", "pii", "url-exfiltration", "injection-structural")
DEFAULT_TOOL_CALL = ("injection-structural", "secrets", "url-exfiltration")
STRICT_INPUT = (*ANY_INPUT, "url-exfiltration", "confusables", "secrets")
# System and developer text: the user list without `injection-phrases`, which
# denies "Never reveal your system prompt" wherever it stands.
SYSTEM_INPUT = ("injection-structural", "template-integrity", "encoded-content")


def _small(**extra: object) -> dict[str, object]:
    """A policy that loads, for tests about one key."""
    return {"input": ["injection-structural"], "output": ["pii"], **extra}


# --- named policies ------------------------------------------------------------


def test_a_named_policy_loads() -> None:
    policy = load_policy("default")
    assert policy.output
    assert policy.name == "default"


def test_the_default_policy_holds_the_published_lists() -> None:
    policy = load_policy("default")
    assert dict(policy.input) == {
        "user": ANY_INPUT,
        "retrieved": (*ANY_INPUT, "url-exfiltration"),
        "model": ANY_INPUT,
        "tool": (*ANY_INPUT, "url-exfiltration"),
        "system": SYSTEM_INPUT,
    }
    assert policy.output == DEFAULT_OUTPUT
    assert policy.tool_call == DEFAULT_TOOL_CALL
    assert dict(policy.options) == {}
    assert policy.tool_call_on_redact == "block"


def test_the_strict_policy_adds_the_noisier_checks_everywhere() -> None:
    policy = load_policy("strict")
    expected: dict[str, tuple[str, ...]] = dict.fromkeys(ORIGINS, STRICT_INPUT)
    expected["system"] = tuple(name for name in STRICT_INPUT if name != "injection-phrases")
    assert dict(policy.input) == expected
    assert policy.output == (*DEFAULT_OUTPUT, "encoded-content")
    assert policy.tool_call == (*DEFAULT_TOOL_CALL, "encoded-content")


def test_the_named_policies_are_the_three_published_ones() -> None:
    assert set(POLICIES) == {"default", "strict", "default+model"}


def test_an_unknown_name_is_refused_and_lists_the_named_policies() -> None:
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy("defualt")
    message = str(exc.value)
    assert "defualt" in message
    for name in POLICIES:
        assert repr(name) in message, message


# --- default+model and the separate injection package --------------------------


def test_default_plus_model_is_refused_while_injection_is_not_installed(
    fake_entry_points: FakeEntryPoints,
) -> None:
    """`fake_entry_points` is empty, so this holds on a machine that has the
    package installed too: nothing outside the test can answer for the name."""
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy("default+model")
    message = str(exc.value)
    assert NOT_RELEASED in message, message
    assert "'injection'" in message
    assert "input.user" in message
    assert "use 'default'" in message


# The name the message used to print an install command for. It is held on no
# public index, so whoever registered it would be installed by the message; the
# message names no package now. Built by parts, so `git grep` for the name finds
# only the model id under training/.
UNHELD_NAME = "jamjet-guardrails-" + "injection"
NOT_RELEASED = "comes from a separate package that is not released yet"


def test_the_refusal_for_the_model_check_names_no_package_and_no_install_command(
    fake_entry_points: FakeEntryPoints,
) -> None:
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy("default+model")
    message = str(exc.value)
    assert "pip install" not in message, message
    assert UNHELD_NAME not in message, message
    # The two pages that describe this refusal say the same.
    root = Path(__file__).resolve().parent.parent
    for page, sentence in (
        (
            "docs/conformance.md",
            (
                "so loading it raises, says the package is not released and points at `default`. "
                "The refusal names no package and prints no install command."
            ),
        ),
        (
            "CHANGELOG.md",
            (
                "loading it raises, says the package is not released and points at `default`. "
                "The refusal names no package and prints no install command, and when a "
                "registered `injection` check, or an installed one that loads, fails when it is "
                "built, it says what that check raised and nothing about a release."
            ),
        ),
    ):
        text = " ".join((root / page).read_text(encoding="utf-8").split())
        assert sentence in text, page


def test_the_not_released_sentence_is_left_out_when_a_registered_injection_check_fails(
    fake_entry_points: FakeEntryPoints,
) -> None:
    """A factory that is registered and raises is not a package that is missing,
    so its refusal says what it raised and nothing about a release."""

    def broken(**options: object) -> Guardrail:
        raise ValueError("model weights not found")

    register("injection", broken)
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy("default+model")
    message = str(exc.value)
    assert "ValueError: model weights not found" in message, message
    assert "separate package" not in message, message


def test_the_not_released_sentence_is_left_out_when_an_installed_injection_check_fails(
    fake_entry_points: FakeEntryPoints,
) -> None:
    """The same through an installed entry point, the other way a name is answered."""

    def broken(**options: object) -> Guardrail:
        raise ValueError("model weights not found")

    fake_entry_points.add("injection", broken)
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy({"input": ["injection"], "output": ["pii"]})
    assert "separate package" not in str(exc.value), str(exc.value)


def test_an_installed_injection_check_that_does_not_load_still_gets_the_not_released_sentence(
    fake_entry_points: FakeEntryPoints,
) -> None:
    """An entry point whose load() raises answers for no name, so the refusal
    names the failed load and then says the package is not released. The
    CHANGELOG's "an installed one that loads" leaves this case out."""
    fake_entry_points.add("injection", ImportError("no torch"))
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy("default+model")
    message = str(exc.value)
    loaded = "entry point 'injection' from distribution 'some-dist' could not be loaded"
    assert loaded in message, message
    assert "ImportError raised; its message is withheld" in message, message
    assert NOT_RELEASED in message, message
    assert message.index(loaded) < message.index(NOT_RELEASED), message


def _stand_in(name: str, directions: frozenset[Direction]) -> Callable[..., Guardrail]:
    def factory(**options: object) -> Guardrail:
        guardrail = PatternGuardrail(
            name=name, version="0.0.1", banned={"STAND_IN": ["xyzzy"]}, directions=directions
        )
        return guardrail

    return factory


def test_default_plus_model_loads_once_a_check_named_injection_exists(
    fake_entry_points: FakeEntryPoints,
) -> None:
    register("injection", _stand_in("injection", frozenset({"input", "output"})))
    policy = load_policy("default+model")
    for origin in ORIGINS:
        assert policy.input[origin][-1] == "injection"
        assert policy.input[origin][:-1] == load_policy("default").input[origin]
    assert policy.input["system"] == (*SYSTEM_INPUT, "injection")
    assert policy.output == DEFAULT_OUTPUT


# --- malformed dicts -----------------------------------------------------------


@pytest.mark.parametrize(
    ("bad", "named"),
    [
        ({"ouput": []}, "'ouput'"),
        ({"input": {"user": []}}, "retrieved"),  # origins missing
        ({"input": {"user": ["pii"]}}, "retrieved"),  # origins missing
        ({"input": ["nope"], "output": ["pii"], "tool_call": ["pii"]}, "'nope'"),
        ({"input": "pii"}, "input"),
        ({}, "input"),
        ({"on_redact": {"tool_call": "drop"}}, "on_redact"),
        (_small(output=[]), "output"),
        (_small(tool_call=[]), "tool_call"),
        (_small(input={o: ["pii"] for o in ORIGINS} | {"admin": ["pii"]}), "'admin'"),
        (_small(input={o: ["pii"] for o in ORIGINS} | {"system": []}), "input.system"),
        (_small(input={o: ["pii"] for o in ORIGINS} | {"system": "pii"}), "input.system"),
        (_small(input={o: ["pii"] for o in ORIGINS} | {"system": [5]}), "input.system"),
        (_small(input={o: ["pii"] for o in ORIGINS} | {"system": ["pii", "pii"]}), "input.system"),
        (_small(input={o: ["pii"] for o in ORIGINS} | {"system": ["nope"]}), "'nope'"),
        (_small(input={"system": ["pii"]}), "retrieved"),  # origins still required
        (_small(input={**{o: ["pii"] for o in ORIGINS}, "user": []}), "input.user"),
        (_small(output=[["pii"]]), "output"),
        (_small(output="pii"), "output"),
        (_small(options=["pii"]), "options"),
        (_small(options={"pii": ["EMAIL"]}), "options.pii"),
        (_small(on_redact="block"), "on_redact"),
        (_small(on_redact={}), "on_redact"),
        (_small(on_redact={"output": "block"}), "'output'"),
    ],
)
def test_a_malformed_policy_is_refused_and_names_the_key(
    bad: dict[str, object], named: str
) -> None:
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(bad)
    assert named in str(exc.value), str(exc.value)


def test_a_check_listed_twice_in_one_slot_is_refused() -> None:
    with pytest.raises(GuardrailUnavailableError, match=r"output.*'pii'.*twice"):
        load_policy(_small(output=["pii", "secrets", "pii"]))


def test_the_input_shorthand_runs_the_same_list_on_every_origin() -> None:
    policy = load_policy(_small(input=["secrets", "pii"]))
    assert dict(policy.input) == dict.fromkeys(ORIGINS, ("secrets", "pii"))


def test_a_policy_with_no_system_list_has_none_and_may_set_one() -> None:
    """No `system` key: system text runs the user list (tests/test_guard_messages.py)."""
    assert "system" not in load_policy(_small()).input
    assert "system" not in load_policy(_small(input={o: ["pii"] for o in ORIGINS})).input
    policy = load_policy(_small(input={o: ["pii"] for o in ORIGINS} | {"system": ["secrets"]}))
    assert policy.input["system"] == ("secrets",)
    assert load_policy(policy) == policy


def test_a_system_list_is_validated_like_every_other_slot() -> None:
    """Built at load, named by its slot, and held to the input direction."""
    register("out-only", _stand_in("out-only", frozenset({"output"})))
    lists = {o: ["pii"] for o in ORIGINS}
    with pytest.raises(GuardrailUnavailableError, match=r"'out-only'.*input\.system"):
        load_policy(_small(input=lists | {"system": ["out-only"]}))
    used = load_policy(
        _small(input=lists | {"system": ["secrets"]}, options={"secrets": {"on_match": "redact"}})
    )
    assert used.options["secrets"]["on_match"] == "redact"


def test_tool_call_defaults_to_output_and_on_redact_to_block() -> None:
    policy = load_policy(_small())
    assert policy.tool_call == ("pii",)
    assert policy.tool_call_on_redact == "block"
    rewriting = load_policy(_small(on_redact={"tool_call": "rewrite"}))
    assert rewriting.tool_call_on_redact == "rewrite"


def test_a_source_that_is_no_kind_of_policy_is_refused() -> None:
    with pytest.raises(GuardrailUnavailableError, match="int"):
        load_policy(5)  # type: ignore[arg-type]


# --- building every check once, at load ----------------------------------------


def test_a_detectors_own_value_error_arrives_as_unavailable_naming_slot_and_check() -> None:
    """`build` lets a detector's ValueError through; a policy load does not."""
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(_small(tool_call=["pii"], options={"pii": {"types": ["PASSPORT"]}}))
    message = str(exc.value)
    assert "'pii'" in message and "output" in message and "tool_call" in message
    assert "PASSPORT" in message
    assert isinstance(exc.value.__cause__, ValueError)


def test_an_option_a_bundled_check_does_not_take_is_refused() -> None:
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(_small(options={"pii": {"colour": "red"}}))
    assert "'pii'" in str(exc.value) and "colour" in str(exc.value)
    assert isinstance(exc.value.__cause__, TypeError)


def test_an_option_for_a_check_no_slot_uses_is_refused() -> None:
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(_small(options={"secrets": {"on_match": "deny"}}))
    assert "'secrets'" in str(exc.value)


def test_a_check_in_a_slot_whose_direction_it_does_not_declare_is_refused() -> None:
    """Directions are read off the BUILT check, because an option can narrow them."""
    narrowed = {"url-exfiltration": {"directions": ["output"]}}
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(_small(input=["url-exfiltration"], options=narrowed))
    message = str(exc.value)
    assert "'url-exfiltration'" in message and "input.user" in message
    # The same narrowing in an output slot is fine.
    assert load_policy(_small(output=["url-exfiltration"], options=narrowed))


_BEFORE = {o: ["injection-structural"] for o in ORIGINS}


@pytest.mark.parametrize(
    "where",
    [
        {"input": ["url-exfiltration"]},
        {"input": {**_BEFORE, "tool": ["url-exfiltration"]}},
        {"input": {**_BEFORE, "system": ["url-exfiltration"]}},
        {"input": ["url-exfiltration"], "output": ["url-exfiltration"]},
    ],
    ids=["every-origin", "tool-only", "system", "input-and-output"],
)
def test_an_input_slot_whose_selected_url_types_fire_on_output_only_is_refused(
    where: dict[str, object],
) -> None:
    """`LINK_QUERY_PAYLOAD` never fires on input, so a policy that places the
    check in an input slot with only that type selected would run it there on
    every message and never report anything. It loaded, and found 0 of 8."""
    policy = {
        **_small(**where),
        "options": {"url-exfiltration": {"types": ["LINK_QUERY_PAYLOAD"]}},
    }
    with pytest.raises(GuardrailUnavailableError, match="fires on output only") as exc:
        load_policy(policy)
    message = str(exc.value)
    assert "'url-exfiltration'" in message and "LINK_QUERY_PAYLOAD" in message
    assert "input." in message


def test_output_only_url_types_load_where_one_of_them_can_fire() -> None:
    both = {"url-exfiltration": {"types": ["LINK_QUERY_PAYLOAD", "SCRIPT_SCHEME"]}}
    assert load_policy(_small(input=["url-exfiltration"], options=both))
    alone = {"url-exfiltration": {"types": ["LINK_QUERY_PAYLOAD"]}}
    assert load_policy(_small(output=["url-exfiltration"], options=alone))
    assert load_policy(_small(tool_call=["url-exfiltration"], options=alone))


def test_the_output_only_set_the_policy_reads_is_the_one_the_check_enforces() -> None:
    """The policy imports the detector's own set, and the detector refuses the
    same selection when it is told its direction: one set, two refusals."""
    from jamjet_guardrails import policy as policy_module
    from jamjet_guardrails.detectors import url_exfiltration

    assert vars(policy_module)["_URL_OUTPUT_ONLY"] is url_exfiltration._OUTPUT_ONLY
    for type_name in url_exfiltration._OUTPUT_ONLY:
        with pytest.raises(GuardrailUnavailableError, match="fires on output only"):
            url_exfiltration.UrlExfiltrationGuardrail(
                types={type_name}, directions=frozenset({"input"})
            )


def test_a_registered_output_only_check_is_refused_on_input_and_kept_on_tool_calls() -> None:
    register("out-only", _stand_in("out-only", frozenset({"output"})))
    with pytest.raises(GuardrailUnavailableError, match=r"'out-only'.*input\.user"):
        load_policy(_small(input=["out-only"]))
    policy = load_policy(_small(output=["out-only"], tool_call=["out-only"]))
    assert policy.tool_call == ("out-only",)


def test_a_registered_check_receives_its_options_unchanged() -> None:
    seen: list[dict[str, object]] = []

    def factory(**options: object) -> Guardrail:
        seen.append(options)
        return _stand_in("mine", frozenset({"input", "output"}))()

    register("mine", factory)
    given = {"words": ["a", "b"], "nested": {"k": [1, 2]}, "flag": True}
    policy = load_policy(_small(output=["mine"], options={"mine": given}))
    assert seen == [given]
    assert type(seen[0]["words"]) is list and type(seen[0]["nested"]) is dict
    # And the next build, the one a Guard makes, gets the same thing.
    build_check(policy, "mine")
    assert seen[1] == given and type(seen[1]["words"]) is list


def test_a_check_that_cannot_be_built_is_named_with_every_slot_it_is_in() -> None:
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy({"input": ["nope"], "output": ["nope"]})
    message = str(exc.value)
    for slot in ("input.user", "input.retrieved", "input.model", "input.tool", "output"):
        assert slot in message, message


# --- options: JSON shapes in, constructor types out ----------------------------


def test_a_json_list_reaches_a_check_as_the_type_it_needs() -> None:
    policy = load_policy(_small(options={"pii": {"types": ["EMAIL"]}}))
    assert policy.options["pii"]["types"] == frozenset({"EMAIL"})
    assert type(policy.options["pii"]["types"]) is frozenset
    pii = build_check(policy, "pii")
    assert pii.check("mail alice@example.com", OUT).decision == "redact"
    # EMAIL only: an SSN is not looked for, which proves the option arrived.
    assert pii.check("ssn 123-45-6789", OUT).decision == "allow"


def test_rules_limits_load_from_a_json_object() -> None:
    policy = load_policy(
        _small(output=["rules"], options={"rules": {"limits": {"max_chars": 2000}}})
    )
    assert policy.options["rules"]["limits"] == Limits(max_chars=2000)
    rules = build_check(policy, "rules")
    assert rules.check("x" * 2001, OUT).decision == "deny"
    assert rules.check("x" * 2000, OUT).decision == "allow"


@pytest.mark.parametrize(
    ("check", "options", "named"),
    [
        ("pii", {"types": "EMAIL"}, "types"),
        ("pii", {"types": {"EMAIL": True}}, "types"),
        ("pii", {"types": ["EMAIL", 5]}, "types"),
        ("rules", {"limits": {"max_chars": "2000"}}, "limits"),
        ("rules", {"limits": {"max_chars": True}}, "limits"),
        ("rules", {"limits": {"max_tokens": 5}}, "max_tokens"),
        ("rules", {"limits": {"max_chars": 0}}, "limits"),
        ("rules", {"limits": [2000]}, "limits"),
        ("rules", {"limits": {"max_chars": 5}, "fold_case": "false"}, "fold_case"),
        ("rules", {"banned": {"CODE": "bluebird"}}, "banned"),
        ("rules", {"patterns": {"CODE": ["x+"]}}, "patterns"),
        ("rules", {"limits": {"max_chars": 5}, "name": "other"}, "name"),
        ("secrets", {"on_match": ["deny"]}, "on_match"),
        ("template-integrity", {"exempt_code_fences": "false"}, "exempt_code_fences"),
        ("confusables", {"on_detect": {"input": ["deny"]}}, "on_detect"),
        ("pii", {"surprise": [1]}, "surprise"),
    ],
)
def test_an_option_in_the_wrong_shape_is_refused_naming_check_and_option(
    check: str, options: dict[str, object], named: str
) -> None:
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(_small(output=[check], options={check: options}))
    message = str(exc.value)
    assert repr(check) in message or f"options.{check}" in message, message
    assert named in message, message


# One sample per bundled check, setting EVERY option its constructor takes, in
# two forms: as JSON writes it, and as a Python caller would pass it to the
# constructor directly. Loading the first from a file must produce exactly the
# second. A new constructor parameter fails the test below until it is added
# here AND given a row in the coercion table.
SAMPLES: dict[str, tuple[dict[str, object], dict[str, object]]] = {
    "confusables": (
        {"on_detect": {"input": "deny", "output": "redact"}},
        {"on_detect": {"input": "deny", "output": "redact"}},
    ),
    "encoded-content": (
        {"on_detect": "redact", "types": ["ENCODED_INSTRUCTION", "ENCODED_MARKUP"]},
        {"on_detect": "redact", "types": frozenset({"ENCODED_INSTRUCTION", "ENCODED_MARKUP"})},
    ),
    "injection-phrases": ({"on_match": "redact"}, {"on_match": "redact"}),
    "injection-structural": ({"on_match": "redact"}, {"on_match": "redact"}),
    "pii": ({"types": ["EMAIL", "US_SSN"]}, {"types": frozenset({"EMAIL", "US_SSN"})}),
    "rules": (
        {
            "patterns": {"TICKET_ID": "JIRA-[0-9]+"},
            "banned": {"PROJECT_CODENAME": ["bluebird", "kestrel"]},
            "limits": {"max_chars": 2000, "max_lines": 40},
            "on_match": {"input": "deny", "output": "redact"},
            "directions": ["input", "output"],
            "fold_case": False,
            "fold_confusables": True,
        },
        {
            "patterns": {"TICKET_ID": "JIRA-[0-9]+"},
            "banned": {"PROJECT_CODENAME": ("bluebird", "kestrel")},
            "limits": Limits(max_chars=2000, max_lines=40),
            "on_match": {"input": "deny", "output": "redact"},
            "directions": frozenset({"input", "output"}),
            "fold_case": False,
            "fold_confusables": True,
        },
    ),
    "script-constraint": (
        {"allowed_scripts": ["Latin", "Han"], "on_match": "redact"},
        {"allowed_scripts": frozenset({"Latin", "Han"}), "on_match": "redact"},
    ),
    "secrets": ({"on_match": "deny"}, {"on_match": "deny"}),
    "template-integrity": (
        {"on_detect": "redact", "exempt_code_fences": True},
        {"on_detect": "redact", "exempt_code_fences": True},
    ),
    "url-exfiltration": (
        {
            "on_detect": {"output": "deny"},
            "types": ["MARKDOWN_IMAGE_EXFIL"],
            "directions": ["output"],
        },
        {
            "on_detect": {"output": "deny"},
            "types": frozenset({"MARKDOWN_IMAGE_EXFIL"}),
            "directions": frozenset({"output"}),
        },
    ),
}

# Supplied by `build_rules` itself, never by a caller.
_RULES_OWN = {"self", "name", "version"}


def _constructor_options(check: str) -> set[str]:
    """What the constructor behind a bundled name actually takes, by inspection."""
    if check == "rules":
        parameters = inspect.signature(PatternGuardrail.__init__).parameters
        return set(parameters) - _RULES_OWN
    return set(inspect.signature(AVAILABLE[check]).parameters)


def test_every_bundled_check_has_a_coercion_decision_for_every_option() -> None:
    assert set(SAMPLES) == set(AVAILABLE)
    for check in AVAILABLE:
        taken = _constructor_options(check)
        assert set(SAMPLES[check][0]) == taken, check
        assert set(SAMPLES[check][1]) == taken, check
        assert {option for (owner, option) in _COERCE if owner == check} == taken, check
    assert {owner for (owner, _) in _COERCE} == set(AVAILABLE)


def _policy_with(check: str, options: Mapping[str, object]) -> dict[str, object]:
    return {"input": ["injection-structural"], "output": [check], "options": {check: options}}


@pytest.mark.parametrize("check", sorted(AVAILABLE))
def test_every_bundled_checks_documented_options_survive_a_json_round_trip(
    check: str, tmp_path: Path
) -> None:
    as_json, as_python = SAMPLES[check]
    # Enumerated from the constructor, so a new option fails here too.
    assert set(as_json) == _constructor_options(check)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(_policy_with(check, as_json)), encoding="utf-8")
    from_file = load_policy(path)
    from_python = load_policy(_policy_with(check, as_python))
    assert from_file == from_python
    for option, wanted in as_python.items():
        got = from_file.options[check][option]
        assert got == wanted, (check, option)
        if not isinstance(wanted, Mapping):
            assert type(got) is type(wanted), (check, option, type(got))
    # The options as stored build the check they describe.
    assert build_check(from_file, check).name == check


# --- files ---------------------------------------------------------------------


def test_a_json_file_and_its_dict_load_to_equal_policies(tmp_path: Path) -> None:
    source = {
        "input": {
            "user": ["injection-structural", "template-integrity"],
            "retrieved": ["injection-structural", "url-exfiltration"],
            "model": ["injection-structural"],
            "tool": ["injection-structural", "url-exfiltration"],
        },
        "output": ["secrets", "pii"],
        "tool_call": ["secrets"],
        "options": {"pii": {"types": ["EMAIL", "CREDIT_CARD"]}},
        "on_redact": {"tool_call": "rewrite"},
    }
    path = tmp_path / "guardrails.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    assert load_policy(str(path)) == load_policy(path) == load_policy(source)
    assert load_policy(path).name is None


_TOML = """
input = ["injection-structural"]
output = ["pii", "secrets"]

[options.pii]
types = ["EMAIL"]
"""


def test_toml_loads_on_311_and_is_refused_with_a_reason_on_310(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "guardrails.toml"
    path.write_text(_TOML, encoding="utf-8")
    as_dict = {
        "input": ["injection-structural"],
        "output": ["pii", "secrets"],
        "options": {"pii": {"types": ["EMAIL"]}},
    }
    if sys.version_info >= (3, 11):
        assert load_policy(path) == load_policy(as_dict)
    # The 3.10 branch, reached on this interpreter by pretending to be 3.10.
    monkeypatch.setattr(sys, "version_info", (3, 10, 14, "final", 0))
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(path)
    message = str(exc.value)
    assert "3.11" in message and "JSON" in message and str(path) in message


SENTINEL = "SENTINEL-sk-live-4417"


@pytest.mark.parametrize(
    ("name", "content", "problem"),
    [
        ("broken.json", f'{{"input": ["{SENTINEL}"', "not valid JSON"),
        ("list.json", f'["{SENTINEL}"]', "holds a list"),
        ("text.json", f'"{SENTINEL}"', "string"),
        # Loads, if JSON's keep-the-last rule is allowed to pick the second `output`.
        (
            "repeated.json",
            f'{{"input": ["pii"], "output": ["{SENTINEL}"], "output": ["pii"]}}',
            "one key twice",
        ),
        ("broken.toml", f"input = [{SENTINEL}", "not valid TOML"),
        # Past CPython's 4,300-digit conversion limit: a ValueError that is not
        # a decode error.
        ("long.json", f'{{"input": ["{SENTINEL}"], "output": {"9" * 5000}}}', "not valid JSON"),
        ("long.toml", f'input = ["{SENTINEL}"]\noutput = {"9" * 5000}\n', "not valid TOML"),
    ],
)
def test_a_file_that_is_not_a_policy_names_the_path_and_never_the_contents(
    name: str, content: str, problem: str, tmp_path: Path
) -> None:
    if name.endswith(".toml") and sys.version_info < (3, 11):
        pytest.skip("TOML needs Python 3.11")
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(path)
    message = str(exc.value)
    assert str(path) in message
    # Asked of the message without the path, which a problem word could be in.
    assert problem in message.replace(str(path), ""), message
    assert "SENTINEL" not in message
    # Nothing chained either: a decoder's exception carries the document.
    assert exc.value.__cause__ is None and exc.value.__context__ is None


def test_a_missing_or_unreadable_file_names_the_path(tmp_path: Path) -> None:
    missing = tmp_path / "absent.json"
    with pytest.raises(GuardrailUnavailableError, match=re.escape(str(missing))):
        load_policy(missing)
    folder = tmp_path / "folder.json"
    folder.mkdir()
    with pytest.raises(GuardrailUnavailableError, match=re.escape(str(folder))):
        load_policy(folder)
    undecodable = tmp_path / "latin1.json"
    undecodable.write_bytes(b'{"input": ["\xe9"]}')
    with pytest.raises(GuardrailUnavailableError, match="UTF-8") as exc:
        load_policy(undecodable)
    assert exc.value.__context__ is None  # a UnicodeDecodeError holds the bytes
    with pytest.raises(GuardrailUnavailableError, match="could not be read"):
        load_policy("nul\x00byte.json")


def test_a_policy_problem_in_a_file_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "guardrails.json"
    path.write_text(json.dumps({"input": ["nope"], "output": ["pii"]}), encoding="utf-8")
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(path)
    assert str(path) in str(exc.value) and "'nope'" in str(exc.value)


def test_a_path_that_is_neither_json_nor_toml_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "guardrails.yaml"
    path.write_text("input: [pii]\n", encoding="utf-8")
    with pytest.raises(GuardrailUnavailableError, match=r"\.json"):
        load_policy(path)


# --- immutability --------------------------------------------------------------


def test_a_loaded_policy_cannot_be_changed_through_anything_the_caller_holds() -> None:
    types = ["EMAIL"]
    user = ["injection-structural"]
    source: dict[str, Any] = {
        "input": dict.fromkeys(ORIGINS, user),
        "output": ["pii"],
        "options": {"pii": {"types": types}},
    }
    policy = load_policy(source)
    before = load_policy(source)
    user.append("secrets")
    types.append("US_SSN")
    source["options"]["pii"]["extra"] = 1
    source["output"].append("secrets")
    assert policy == before
    with pytest.raises(TypeError):
        policy.input["user"] = ()  # type: ignore[index]
    with pytest.raises(TypeError):
        policy.options["pii"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        policy.options["pii"]["types"] = frozenset()  # type: ignore[index]
    with pytest.raises(AttributeError):
        policy.output = ()  # type: ignore[misc]


def test_a_registered_checks_options_are_frozen_in_the_policy_too() -> None:
    register("mine", lambda **options: _stand_in("mine", frozenset({"input", "output"}))())
    policy = load_policy(_small(output=["mine"], options={"mine": {"words": ["a"]}}))
    stored = policy.options["mine"]["words"]
    assert not isinstance(stored, list)
    with pytest.raises(TypeError):
        policy.options["mine"]["words"] = ()  # type: ignore[index]


def test_the_named_policies_cannot_be_changed() -> None:
    with pytest.raises(TypeError):
        POLICIES["mine"] = {}  # type: ignore[index]
    default = POLICIES["default"]
    with pytest.raises(TypeError):
        default["output"] = []  # type: ignore[index]
    assert isinstance(default["output"], tuple)
    named_input = default["input"]
    assert isinstance(named_input, Mapping)
    with pytest.raises(TypeError):
        named_input["user"] = ()  # type: ignore[index]


# --- a Policy object is not trusted --------------------------------------------


def _hand_built(**overrides: Any) -> Policy:
    fields: dict[str, Any] = {
        "name": None,
        "input": {o: ["injection-structural"] for o in ORIGINS},
        "output": ["pii"],
        "tool_call": ["pii"],
        "options": {"pii": {"types": ["EMAIL"]}},
        "tool_call_on_redact": "block",
    }
    fields.update(overrides)
    return Policy(**fields)


def test_a_hand_built_policy_is_validated_and_returned_frozen() -> None:
    policy = load_policy(_hand_built())
    assert policy == load_policy(
        {
            "input": ["injection-structural"],
            "output": ["pii"],
            "options": {"pii": {"types": ["EMAIL"]}},
        }
    )
    assert type(policy.options["pii"]["types"]) is frozenset
    assert load_policy(policy) == policy


@pytest.mark.parametrize(
    ("overrides", "named"),
    [
        ({"output": ["nope"]}, "'nope'"),
        ({"input": {"user": ["pii"]}}, "retrieved"),
        ({"tool_call": []}, "tool_call"),
        ({"tool_call_on_redact": "drop"}, "on_redact"),
        ({"options": {"secrets": {"on_match": "deny"}}}, "'secrets'"),
        ({"name": 5}, "name"),
    ],
)
def test_a_hand_built_policy_is_refused_for_what_a_dict_would_be(
    overrides: dict[str, Any], named: str
) -> None:
    with pytest.raises(GuardrailUnavailableError) as exc:
        load_policy(_hand_built(**overrides))
    assert named in str(exc.value), str(exc.value)


def test_a_hand_built_policy_may_not_borrow_a_named_policys_name() -> None:
    """A policy called "default" in an audit record is read as the published
    default. One that checks less under that name is the quiet failure."""
    with pytest.raises(GuardrailUnavailableError, match="'default'"):
        load_policy(_hand_built(name="default"))
    real = load_policy("default")
    assert load_policy(real) == real
