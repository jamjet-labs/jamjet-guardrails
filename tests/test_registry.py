"""The registry seam, whose whole job is to refuse to skip a check.

Every test here is about one failure direction: a guardrail that is named in
configuration but does not run. Absent, empty, misspelt and mis-shaped inputs
all have to arrive as an exception at construction, because the alternative --
a chain that reports `allow` over content nobody checked -- is indistinguishable
from a working deployment right up until it matters.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import cast

import pytest

import jamjet_guardrails

# Imported the way the documented front door reads. This line is also the check
# mypy performs: under no_implicit_reexport a name imported into __init__.py but
# left out of __all__ is not importable from the root, and this file is inside
# `[tool.mypy] files`, so the gate fails rather than the surface silently
# shrinking.
from jamjet_guardrails import build_chain as build_chain_from_the_root
from jamjet_guardrails import detectors
from jamjet_guardrails.authoring import PatternGuardrail
from jamjet_guardrails.chain import GuardrailChain
from jamjet_guardrails.detectors import (
    AVAILABLE,
    ENTRY_POINT_GROUP,
    PiiGuardrail,
    SecretsGuardrail,
    build,
    build_chain,
    register,
    types_of,
)
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.eval.fixtures import options_for
from jamjet_guardrails.protocol import Guardrail, saw
from jamjet_guardrails.types import Context, Direction, Kind, Provenance, Verdict

OUT = Context(direction="output", origin="model")


def test_every_bundled_detector_is_registered() -> None:
    assert set(AVAILABLE) == {
        "confusables",
        "encoded-content",
        "injection-structural",
        "pii",
        "rules",
        "script-constraint",
        "secrets",
        "template-integrity",
        "url-exfiltration",
    }


def test_build_returns_a_working_guardrail() -> None:
    guardrail = build("pii")
    assert guardrail.name == "pii"
    assert guardrail.check("alice@example.com", OUT).decision == "redact"


@pytest.mark.parametrize("name", sorted(AVAILABLE))
def test_build_returns_the_guardrail_asked_for_and_not_a_default(name: str) -> None:
    """Every entry, both directions.

    `build("pii").name == "pii"` on its own cannot tell a real lookup from a
    hardcoded fallback to PiiGuardrail, and the registry key is the one constant
    such a fallback would coincide with. Running it over every registered name
    means no single hardcoded return value can satisfy the whole set. It also
    pins the key to the detector's own name, which is what `provenance.detector`
    carries into the audit record: a key that disagreed with it would make the
    audit trail name a guardrail the config never asked for.

    `**options_for(name)` because `rules` refuses to build with no options at
    all; every other entry's fixture is empty, so this is a no-op for them.
    """
    assert build(name, **options_for(name)).name == name


def test_build_passes_options_through() -> None:
    guardrail = build("secrets", on_match="deny")
    assert guardrail.check("AKIAIOSFODNN7EXAMPLE", OUT).decision == "deny"
    # The default is "redact", so the assertion above cannot pass by accident:
    # an implementation that dropped **options would produce this instead.
    assert build("secrets").check("AKIAIOSFODNN7EXAMPLE", OUT).decision == "redact"


def test_an_unknown_name_raises_and_names_what_is_available() -> None:
    with pytest.raises(GuardrailUnavailableError) as exc:
        build("injection")
    message = str(exc.value)
    assert "injection" in message
    assert "pii" in message and "secrets" in message


def test_build_chain_fails_at_construction_not_at_run() -> None:
    """The whole point: a configured-but-absent check must never silently skip."""
    with pytest.raises(GuardrailUnavailableError):
        build_chain(["pii", "injection"])


def test_an_empty_chain_is_refused_rather_than_silently_allowing_everything() -> None:
    """An empty chain returns allow over anything. That must not be the default.

    Verified against a real payload: GuardrailChain([]).run(...) reports allow,
    leaves the content untouched and records no verdicts, so a config that lists
    no guardrails would disable the library while looking configured.
    """
    with pytest.raises(GuardrailUnavailableError, match="at least one"):
        build_chain([])


def test_an_empty_iterable_that_is_not_a_sequence_is_refused_too() -> None:
    """`not names` interrogates the input; the refusal has to interrogate the result.

    Measured before this test existed: `build_chain(n for n in [])` returned a
    chain that reported allow over an AWS key, an email address and an SSN with
    the content untouched and no verdicts recorded -- byte for byte the
    fail-open the empty-list refusal exists to prevent, reached through a door
    an input-shaped check does not cover, because every generator is truthy.

    A config loader that yields names rather than listing them is a supported
    caller -- the signature is `Iterable[str]` -- so this passes the generator
    straight in. It needed a `cast` while the parameter said `Sequence`, and a
    test that must cast to reach supported behaviour is the signature telling on
    itself.
    """
    no_names: list[str] = []
    with pytest.raises(GuardrailUnavailableError, match="at least one"):
        build_chain(name for name in no_names)


def test_the_empty_chain_this_refusal_exists_to_prevent_really_does_allow_everything() -> None:
    """The measurement the refusal above rests on, kept executable.

    If GuardrailChain([]) ever stopped allowing everything, the refusal would be
    guarding nothing and this test says so rather than leaving the reason to a
    docstring nobody re-runs.
    """
    payload = "key AKIAIOSFODNN7EXAMPLE mail alice@example.com ssn 123-45-6789"
    result = GuardrailChain([]).run(payload, OUT)
    assert result.decision == "allow"
    assert result.content == payload
    assert result.verdicts == ()


class BadKind:
    """A guardrail declaring a kind this library does not know.

    The cast is on `kind` and nowhere else, because that is precisely the lie:
    the class satisfies the Guardrail protocol in every other respect, which is
    exactly the shape a third-party detector would have. Static typing cannot
    stop it, so the registry has to.

    Its name and version differ from both bundled detectors' ("pii"/"secrets",
    both at 0.1.0), so nothing here can pass by coinciding with a constant the
    registry could have hardcoded.
    """

    name: str = "bad"
    version: str = "7.3.1"
    kind: Kind = cast(Kind, "heuristic")
    directions: frozenset[Direction] = frozenset({"output"})

    def check(self, content: str, context: Context) -> Verdict:  # pragma: no cover
        raise AssertionError("must not run")


class Inert:
    """A guardrail that declares no direction, so no context can ever run it.

    Not the degenerate case of "a guardrail declaring one direction runs in that
    direction" -- that property is about a guardrail that runs somewhere. This
    one runs nowhere, by construction.

    Name and version differ from both bundled detectors and from every other
    double here, so no assertion about it can coincide with a hardcodable value.
    """

    name: str = "inert"
    version: str = "4.2.0"
    kind: Kind = "constraint"
    directions: frozenset[Direction] = frozenset()

    def check(self, content: str, context: Context) -> Verdict:  # pragma: no cover
        raise AssertionError("must not run")


class OnlyUnrunnableDirection:
    """Declares a direction no Context can carry. Inert by the same mechanism.

    `Context.direction` is Literal["input", "output"], so a guardrail declaring
    only "sideways" is skipped by every context exactly as an empty frozenset
    is. Refusing the empty set but not this one would guard the spelling rather
    than the property.
    """

    name: str = "sideways"
    version: str = "5.5.5"
    kind: Kind = "constraint"
    directions: frozenset[Direction] = frozenset({cast(Direction, "sideways")})

    def check(self, content: str, context: Context) -> Verdict:  # pragma: no cover
        raise AssertionError("must not run")


class Half:
    """Has `kind`, lacks `directions`: the shape that aborts a run outright.

    Deliberately does NOT satisfy the Guardrail protocol, which is why it needs
    a cast to be registered at all. Member presence is exactly what is missing,
    and exactly what a runtime protocol check sees.
    """

    name: str = "half"
    version: str = "9.9.9"
    kind: Kind = "constraint"

    def check(self, content: str, context: Context) -> Verdict:  # pragma: no cover
        raise AssertionError("must not run")


class ListDirections:
    """Declares `directions` as a list. The chain runs it perfectly well.

    `chain.run` tests `context.direction not in guardrail.directions`, which
    every container supports, and `isinstance(x, Guardrail)` sees only that the
    member is present. So this is a working detector, and a check that predicts
    the chain has to accept it. Set intersection did not: `&` needs both
    operands to be sets, so this raised a raw TypeError -- outside the contract
    the neighbouring input checks exist to enforce.

    Unlike the other doubles here its `check` really runs, because the point is
    that the chain reaches it.
    """

    name: str = "listdirs"
    version: str = "3.1.4"
    kind: Kind = "constraint"
    directions: frozenset[Direction] = cast("frozenset[Direction]", ["output"])

    def check(self, content: str, context: Context) -> Verdict:
        return Verdict(
            "allow",
            None,
            [],
            Provenance(kind="constraint", detector=self.name, version=self.version),
            saw(content),
        )


class NoneDirections:
    """Declares `directions = None`.

    Passes `isinstance(x, Guardrail)` because that is a presence check and the
    member IS present -- as None. Everything that then operates on it raises.
    """

    name: str = "nodirs"
    version: str = "6.6.6"
    kind: Kind = "constraint"
    directions: frozenset[Direction] = cast("frozenset[Direction]", None)

    def check(self, content: str, context: Context) -> Verdict:  # pragma: no cover
        raise AssertionError("must not run")


def test_a_guardrail_whose_directions_cannot_be_tested_for_membership_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The third instance of one shape: a bare TypeError out of the seam.

    `any(d in None for d in ...)` raises, and `directions = None` clears the
    protocol check because presence is all that check buys. So a malformed
    registration walked past `except GuardrailUnavailableError`.
    """
    monkeypatch.setitem(AVAILABLE, "nodirs", NoneDirections)
    with pytest.raises(GuardrailUnavailableError, match="membership"):
        build("nodirs")


def test_the_chain_refuses_the_directions_that_refusal_predicts() -> None:
    """CHANGED from `test_the_chain_raises_the_typeerror_that_refusal_predicts`,
    which asserted CPython's own `TypeError: argument of type 'NoneType' is not
    iterable` out of `run`.

    The refusal predicts the chain here too, not just for the container shapes,
    and this is kept executable so the two cannot drift: `build` refuses exactly
    the `directions` the chain refuses. What changed is the shape of the chain's
    half. The direction test used to read `guardrail.directions` on every run,
    outside the try that makes a broken detector fail closed, so a malformed one
    surfaced as a bare `TypeError` mid-run and walked straight past a caller's
    `except GuardrailUnavailableError`. The chain now reads `directions` once
    when it is built and refuses what it cannot read, in the contract's own
    error type, before any content has been checked.

    Nothing here depends on how CPython words its message any more, which was
    its own maintenance problem: 3.14 says "is not a container or iterable"
    where 3.10 through 3.13 say "is not iterable", and matching the longer
    phrase once made both CI legs red.
    """
    with pytest.raises(GuardrailUnavailableError, match="position 0 in the chain"):
        GuardrailChain([cast(Guardrail, NoneDirections())])


def test_a_name_that_is_not_a_string_is_refused_by_name() -> None:
    """`build` is public and takes untyped callers too, same as `build_chain`.

    An unhashable name reached the registry lookup and raised
    `TypeError: unhashable type: 'list'`.
    """
    with pytest.raises(GuardrailUnavailableError, match="not the list"):
        build(cast(str, ["pii"]))


def test_a_registration_that_is_not_callable_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A malformed registration must produce the contract error, not `'int' object
    is not callable`."""
    monkeypatch.setitem(AVAILABLE, "notcallable", cast(Callable[..., Guardrail], 5))
    with pytest.raises(GuardrailUnavailableError, match="not callable"):
        build("notcallable")


def test_a_detectors_own_constructor_error_is_not_disguised_as_unavailability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Why the callable check is a check and not a `try`.

    Wrapping the construction call in `except TypeError` would close the
    non-callable hole and swallow a genuine TypeError raised INSIDE a detector's
    __init__ along with it. A detector bug must stay a detector bug and keep its
    own message; only the registration itself is this seam's to judge.
    """

    def exploding_init(**options: object) -> Guardrail:
        raise TypeError("detector __init__ is broken")

    monkeypatch.setitem(AVAILABLE, "boom", exploding_init)
    with pytest.raises(TypeError, match="detector __init__ is broken"):
        build("boom")

    # Same boundary, real detector: PiiGuardrail's own validation is Task 6's
    # documented contract and must reach the caller unwrapped, not be relabelled
    # as an availability problem.
    with pytest.raises(ValueError, match="unknown PII types"):
        build("pii", types=frozenset({"BOGUS"}))


def test_the_availability_message_survives_a_registry_key_that_is_not_a_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error PATH must not raise. This one did.

    `sorted(AVAILABLE)` over mixed key types raised
    `TypeError: '<' not supported between instances of 'int' and 'str'` -- while
    building the very message that reports a guardrail is unavailable. The
    contract error could not be constructed, so a bare TypeError came out of the
    seam instead. Sorting by repr is total over any key.
    """
    monkeypatch.setitem(AVAILABLE, cast(str, 5), PiiGuardrail)
    with pytest.raises(GuardrailUnavailableError, match="not available"):
        build("injection")


def test_a_guardrail_whose_directions_are_not_a_set_is_built_and_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal must predict the chain, not approximate it.

    Measured against the set-intersection form: list, tuple, str and None
    directions each raised `TypeError: unsupported operand type(s) for &`, while
    this same guardrail returned `allow` and recorded its verdict when the chain
    ran it. A check that refuses what the chain runs is wrong twice over -- it
    rejects a working detector, and it does so with an error type this seam
    promises callers never have to catch.
    """
    monkeypatch.setitem(AVAILABLE, "listdirs", ListDirections)

    assert build("listdirs").name == "listdirs"

    result = build_chain(["listdirs"]).run("anything", OUT)
    assert [v.provenance.detector for v in result.verdicts] == ["listdirs"]


def test_a_guardrail_declaring_an_unknown_kind_is_rejected_at_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task 5 leaves this failing deep in the error path; catch it at the seam."""
    monkeypatch.setitem(AVAILABLE, "bad", BadKind)
    with pytest.raises(GuardrailUnavailableError, match="unknown kind"):
        build_chain(["bad"])
    assert isinstance(GuardrailChain([]), GuardrailChain)


def test_build_rejects_an_unknown_kind_too_not_only_build_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`build` is public, so a guardrail it hands back must already be usable.

    Returning an object that only detonates on first use would put the failure a
    long way from the mistake, which is the same distance the chain-level check
    exists to close.
    """
    monkeypatch.setitem(AVAILABLE, "bad", BadKind)
    with pytest.raises(GuardrailUnavailableError, match="unknown kind"):
        build("bad")


def test_a_guardrail_that_can_never_run_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """An inert guardrail is a configured check that does not check."""
    monkeypatch.setitem(AVAILABLE, "inert", Inert)
    with pytest.raises(GuardrailUnavailableError, match="none of which it can run in"):
        build("inert")
    with pytest.raises(GuardrailUnavailableError, match="none of which it can run in"):
        build_chain(["inert"])


def test_a_guardrail_whose_only_direction_no_context_carries_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same property, different spelling: it can never run either."""
    monkeypatch.setitem(AVAILABLE, "sideways", OnlyUnrunnableDirection)
    with pytest.raises(GuardrailUnavailableError, match="none of which it can run in"):
        build("sideways")


def test_the_chain_now_refuses_the_inert_guardrail_it_used_to_run_silently() -> None:
    """CHANGED from `test_the_chain_an_inert_guardrail_produces_is_the_one_build_
    chain_refuses`, which RAN an inert guardrail through `GuardrailChain` and
    asserted the silence it produced.

    That test documented the hole rather than closing it. `build` and
    `build_chain` refused an inert guardrail on the registry door; `GuardrailChain`
    took it, and the output was byte for byte the `GuardrailChain([])` output the
    emptiness refusal exists to prevent: allow, content untouched, no verdicts.
    Direct construction is a supported door, not a back one, because the chain's
    own docstring tells a caller who genuinely wants no checks to write
    `GuardrailChain([])` themselves.

    `_identity_of` now makes the same refusal the registry makes, so the shape
    below cannot be built at all. The mixed case is the one that mattered: an
    inert guardrail beside a live detector made the chain quieter than the
    caller asked for and raised nothing to say so, and a count of the guardrails
    built could not see it because two were built.

    Mutation-checked: deleting the intersection test in `_identity_of` restores
    both silences and fails both halves of this test.
    """
    with pytest.raises(GuardrailUnavailableError, match="none of which it can run in"):
        GuardrailChain([Inert()])

    mixed: list[Guardrail] = [PiiGuardrail(), Inert()]
    with pytest.raises(GuardrailUnavailableError, match="position 1 in the chain"):
        GuardrailChain(mixed)


def test_the_chain_refuses_a_half_built_guardrail_before_it_checks_anything() -> None:
    """CHANGED from `test_the_chain_does_not_fail_closed_on_a_half_built_guardrail`,
    which asserted a bare `AttributeError` out of `run`.

    Why the protocol check is not cosmetic, kept executable. A guardrail missing
    `directions` used to abort a whole run with `AttributeError`, from a
    direction test that sat outside the try, and nothing downstream of it ran
    either: an error type outside the contract, at the worst possible moment,
    with content already in hand.

    The chain now reads `name`, `version`, `kind` and `directions` once, when it
    is built, and a guardrail that cannot supply them is refused there with
    `GuardrailUnavailableError` -- the same error `build` raises for the same
    object, which is what makes one `except GuardrailUnavailableError` cover
    both doors into this room. `build`'s refusal is still the one a caller meets
    first; this is the backstop for a guardrail that never went through it.
    """
    with pytest.raises(GuardrailUnavailableError, match="position 0 in the chain"):
        GuardrailChain([cast(Guardrail, Half())])


def test_a_factory_returning_a_half_built_object_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(AVAILABLE, "half", cast(Callable[..., Guardrail], Half))
    with pytest.raises(GuardrailUnavailableError, match="does not implement"):
        build("half")


def test_a_factory_returning_none_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same check subsumes None and any other non-guardrail object."""
    monkeypatch.setitem(AVAILABLE, "null", cast(Callable[..., Guardrail], lambda: None))
    with pytest.raises(GuardrailUnavailableError, match="does not implement"):
        build("null")


def test_the_availability_message_is_read_from_the_registry_not_hardcoded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both names appear in a hardcoded "installed: ['pii', 'secrets']" too.

    That is the whole of what the message test above proves, so it proves nothing
    about where the list came from -- and where it came from is the point: in
    Phase 2 the injection detector arrives through an optional extra, and an
    operator diagnosing a refusal needs the message to name what is *actually*
    installed in front of them. A third name only this test registers is the
    fixture no literal can satisfy.
    """
    monkeypatch.setitem(AVAILABLE, "bad", BadKind)
    with pytest.raises(GuardrailUnavailableError) as exc:
        build("injection")
    assert "bad" in str(exc.value), str(exc.value)


def test_build_chain_runs_the_named_guardrails_in_order() -> None:
    result = build_chain(["pii", "secrets"]).run(
        "mail alice@example.com key AKIAIOSFODNN7EXAMPLE", OUT
    )
    assert result.decision == "redact"
    assert "[REDACTED:EMAIL]" in result.content
    assert "[REDACTED:AWS_ACCESS_KEY]" in result.content
    assert [v.provenance.detector for v in result.verdicts] == ["pii", "secrets"]


def test_build_chain_takes_its_order_from_the_caller_not_from_the_registry() -> None:
    """["pii", "secrets"] is also alphabetical order AND the registry's own order.

    A build_chain that iterated AVAILABLE and ignored `names` entirely would pass
    the test above. The reversed list is the fixture that separates the three.
    """
    result = build_chain(["secrets", "pii"]).run(
        "mail alice@example.com key AKIAIOSFODNN7EXAMPLE", OUT
    )
    assert [v.provenance.detector for v in result.verdicts] == ["secrets", "pii"]


def test_a_bare_string_is_not_read_as_a_sequence_of_one_name() -> None:
    """`str` is an Iterable[str], so `guardrails: pii` in YAML lands here.

    Without the guard the characters "p", "i", "i" are each looked up and the
    first raises, which is loud but names the wrong mistake.
    """
    with pytest.raises(GuardrailUnavailableError) as exc:
        build_chain("pii")
    assert "iterable of guardrail names" in str(exc.value)
    assert "'pii'" in str(exc.value)


def test_bytes_are_refused_the_same_way_a_string_is() -> None:
    """b"pii" iterates into integers, so every lookup would raise the wrong thing."""
    with pytest.raises(GuardrailUnavailableError) as exc:
        build_chain(cast(Iterable[str], b"pii"))
    assert "bytes" in str(exc.value)


def test_a_config_key_present_but_null_is_refused_by_name() -> None:
    """`guardrails:` with no value is the misparsed key the refusals exist for.

    It arrived as `TypeError: 'NoneType' object is not iterable`, which a config
    loader wrapping `except GuardrailUnavailableError` does not catch -- the one
    error type this seam promises is the one it did not raise.
    """
    with pytest.raises(GuardrailUnavailableError, match="is not iterable"):
        build_chain(cast(Iterable[str], None))


def test_the_not_iterable_message_names_a_null_config_only_when_it_is_null() -> None:
    """The one message that could name a cause it has not established.

    Both halves are checked, not just the interesting one: appended
    unconditionally, the null-config explanation told `build_chain(42)` it was a
    config key present but empty, which is a different mistake entirely.
    """
    with pytest.raises(GuardrailUnavailableError) as null_exc:
        build_chain(cast(Iterable[str], None))
    assert "arrives here as None" in str(null_exc.value)

    with pytest.raises(GuardrailUnavailableError) as int_exc:
        build_chain(cast(Iterable[str], 42))
    assert "int is not iterable" in str(int_exc.value)
    assert "None" not in str(int_exc.value), str(int_exc.value)


def test_names_that_are_not_strings_are_refused_by_name() -> None:
    """`guardrails: [[pii]]` -- one bracket too many -- reached AVAILABLE itself.

    An unhashable name raised `TypeError: unhashable type: 'list'` from the dict
    lookup: same defect class as the bare string, one layer further in.
    """
    with pytest.raises(GuardrailUnavailableError, match="not strings"):
        build_chain(cast(Iterable[str], [["pii"]]))


def test_build_chain_returns_a_chain() -> None:
    assert isinstance(build_chain(["pii"]), GuardrailChain)


# --- the package's public surface -------------------------------------------


def test_every_exported_name_is_importable_from_the_package_root() -> None:
    """`__all__` naming something absent breaks `import *` at the consumer."""
    missing = [name for name in jamjet_guardrails.__all__ if not hasattr(jamjet_guardrails, name)]
    assert missing == [], f"listed in __all__ but not importable: {missing}"


def test_every_public_name_at_the_package_root_is_exported() -> None:
    """The other direction: an import added without wiring __all__ is half-done.

    Under mypy's no_implicit_reexport such a name is invisible to consumers
    while looking present to anyone reading the module, so the two halves have
    to be checked against each other rather than either against a literal list.
    Submodules are excluded: they are attributes of the package by virtue of
    being imported, not part of the surface this list curates.
    """
    public = {
        name
        for name, value in vars(jamjet_guardrails).items()
        if not name.startswith("_") and not isinstance(value, ModuleType)
    }
    assert public, "found no public names at the package root; this guard proves nothing"
    assert public == set(jamjet_guardrails.__all__)


def test_dunder_all_is_sorted() -> None:
    """Sorted, so a later addition has one correct place and cannot hide."""
    assert list(jamjet_guardrails.__all__) == sorted(jamjet_guardrails.__all__)


def test_the_root_names_are_the_registry_functions_themselves() -> None:
    """Re-exported, not reimplemented: a second copy would drift from this one."""
    assert jamjet_guardrails.build is build
    assert jamjet_guardrails.build_chain is build_chain
    assert build_chain_from_the_root is build_chain


def test_a_detector_configured_to_check_nothing_is_refused_through_build() -> None:
    """The fifth costume, reached the way a configuration reaches it.

    `build("pii", types=frozenset())` returned a guardrail that allowed all of
    an email, an SSN, a card and an AWS key at once. That is the output
    `build_chain` refuses to build from an empty list of names, arriving through
    a detector option instead of through the list.

    Asserted through `build` and not only on the detector, because the error
    type is the point: a caller wrapping this seam in
    `except GuardrailUnavailableError` is exactly the caller a malformed config
    reaches, and this refusal has to be inside that net with the other four.
    """
    with pytest.raises(GuardrailUnavailableError, match="empty set of types"):
        build("pii", types=frozenset())


def test_a_detector_configured_with_some_types_is_still_built() -> None:
    """The false-reject control: the refusal above must be about EMPTY, not about types=."""
    guardrail = build("pii", types=frozenset({"EMAIL"}))
    assert guardrail.check("mail alice@example.com", OUT).decision == "redact"


def test_every_registered_check_declares_the_types_it_can_report() -> None:
    """Both directions. A check in AVAILABLE with no TYPES entry has a README
    row nothing checks and a corpus whose labels nothing constrains; a TYPES
    entry for a check nothing registers is a table describing something that
    does not exist."""
    from jamjet_guardrails.detectors import TYPES

    assert set(TYPES) == set(AVAILABLE)


def test_no_two_checks_claim_the_same_finding_type() -> None:
    """Disjointness across checks, which generalises the pairwise test the
    three structural signals already carry. Two checks reporting one type name
    make a merged placeholder ambiguous about which check fired and make a
    per-type row in the published table the sum of two different measurements."""
    from jamjet_guardrails.detectors import TYPES

    seen: dict[str, str] = {}
    collisions: list[str] = []
    for check, types in sorted(TYPES.items()):
        for type_name in sorted(types):
            if type_name in seen:
                collisions.append(f"{type_name} claimed by {seen[type_name]} and {check}")
            seen[type_name] = check
    assert collisions == [], collisions


# --- the open registry: register() and entry points ---------------------------
#
# The registry used to be a closed dict. These tests are about the two doors
# that now open it, and about the one property both doors have to keep: whatever
# comes through either door meets every refusal `build` makes of a bundled check.
# A door that skipped them would be the quiet way to configure a check that does
# not check.


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts, and ends, with nothing registered.

    `register` has no unregister, deliberately, so a registration made by one
    test would otherwise be refused as a duplicate by the next and would appear
    in the next one's "installed" list. Swapping the private dict, rather than
    clearing it, means the original is restored whatever the test did to it.
    """
    monkeypatch.setattr(detectors, "_REGISTERED", {})


class FakeEntryPoint:
    """The part of `importlib.metadata.EntryPoint` the registry uses: `name`,
    `dist` and `load()`. `load()` is where third-party code would run, so it
    records that it was called."""

    def __init__(self, name: str, target: object, dist: str | None, loaded: list[str]) -> None:
        self.name = name
        self.dist = None if dist is None else SimpleNamespace(name=dist)
        self._target = target
        self._loaded = loaded

    def load(self) -> object:
        self._loaded.append(self.name)
        if isinstance(self._target, BaseException):
            raise self._target
        return self._target


class FakeEntryPoints:
    """Stands in for `importlib.metadata.entry_points`.

    Refuses any group but the documented one, so a registry that asked for the
    wrong group would find nothing and a test that expects something would fail.
    """

    def __init__(self) -> None:
        self.loaded: list[str] = []
        self.listed = 0
        self.fails_with: Exception | None = None
        self._entries: list[FakeEntryPoint] = []

    def add(self, name: str, target: object, dist: str | None = "some-dist") -> None:
        self._entries.append(FakeEntryPoint(name, target, dist, self.loaded))

    def __call__(self, *, group: str) -> list[FakeEntryPoint]:
        assert group == ENTRY_POINT_GROUP, group
        self.listed += 1
        if self.fails_with is not None:
            raise self.fails_with
        return list(self._entries)


@pytest.fixture
def fake_entry_points(monkeypatch: pytest.MonkeyPatch) -> FakeEntryPoints:
    fake = FakeEntryPoints()
    # Patched on `importlib.metadata`, which is where the registry reads it from
    # at call time: it imports it lazily, so there is no name in its own module
    # to patch.
    monkeypatch.setattr("importlib.metadata.entry_points", fake)
    return fake


def _my_check(name: str = "my-check") -> PatternGuardrail:
    """A working check that denies "xxx". Distinct from every bundled one."""
    return PatternGuardrail(name=name, version="1", patterns={"X": r"x{3}"})


def test_register_makes_a_check_buildable_by_name() -> None:
    register("my-check", lambda **options: _my_check())

    built = build("my-check")
    assert built.name == "my-check"
    assert built.check("xxx", OUT).decision == "deny"
    assert built.check("x", OUT).decision == "allow"


def test_a_registered_check_runs_in_a_chain_and_is_named_in_the_audit_record() -> None:
    register("my-check", lambda **options: _my_check())

    result = build_chain(["pii", "my-check"]).run("a xxx b", OUT)
    assert result.decision == "deny"
    assert [v.provenance.detector for v in result.verdicts] == ["pii", "my-check"]


def test_options_reach_a_registered_factory_and_an_entry_point_factory(
    fake_entry_points: FakeEntryPoints,
) -> None:
    seen: list[dict[str, object]] = []

    def factory(**options: object) -> Guardrail:
        seen.append(options)
        return _my_check()

    register("my-check", factory)
    fake_entry_points.add("ep-check", factory)

    build("my-check", flag="on")
    build("ep-check", other=3)
    assert seen == [{"flag": "on"}, {"other": 3}]


def test_register_refuses_a_bundled_name() -> None:
    with pytest.raises(GuardrailUnavailableError, match="pii"):
        register("pii", lambda **options: _my_check())
    # And the bundled check is still the bundled check.
    assert isinstance(build("pii"), PiiGuardrail)


def test_register_refuses_a_name_that_is_already_registered() -> None:
    """A second registration replacing the first would be a check that changed
    under whoever built it, and there is no unregister to make that deliberate."""
    register("my-check", lambda **options: _my_check())
    with pytest.raises(GuardrailUnavailableError, match="already registered"):
        register("my-check", lambda **options: _my_check("other-check"))
    assert build("my-check").name == "my-check"


def test_a_refused_registration_leaves_nothing_behind() -> None:
    """The types of a refused call must not be recorded either."""
    register("my-check", lambda **options: _my_check(), types=frozenset({"X"}))
    with pytest.raises(GuardrailUnavailableError):
        register("my-check", lambda **options: _my_check(), types=frozenset({"OTHER"}))
    assert types_of("my-check") == frozenset({"X"})


def test_register_refuses_a_name_that_is_not_a_string() -> None:
    """Untyped callers reach `register` as they reach `build`. A key `build`
    refuses to look up is a check registered under a name nobody can ask for."""
    with pytest.raises(GuardrailUnavailableError, match="not the list"):
        register(cast(str, ["my-check"]), lambda **options: _my_check())
    assert detectors._REGISTERED == {}


def test_register_refuses_a_factory_that_is_not_callable() -> None:
    with pytest.raises(GuardrailUnavailableError, match="not callable"):
        register("my-check", cast(Callable[..., Guardrail], 5))
    assert detectors._REGISTERED == {}


@pytest.mark.parametrize(
    "bad_types",
    ["XYZ", {"X"}, ["X"], frozenset({1})],
    ids=["a string", "a set", "a list", "a frozenset of ints"],
)
def test_register_refuses_types_that_are_not_a_frozenset_of_strings(bad_types: object) -> None:
    """`frozenset("XYZ")` is three one-letter types, silently. Refused instead."""
    with pytest.raises(GuardrailUnavailableError, match="types"):
        register("my-check", lambda **options: _my_check(), types=cast(frozenset[str], bad_types))
    assert detectors._REGISTERED == {}


def test_types_of_covers_bundled_and_registered_checks() -> None:
    register("my-check", lambda **options: _my_check(), types=frozenset({"X"}))
    register("untyped-check", lambda **options: _my_check("untyped-check"))

    assert types_of("pii") == detectors.TYPES["pii"]
    assert types_of("my-check") == frozenset({"X"})
    # "Declared nothing" and "not a check" both answer None, and neither is an
    # empty set, which would read as "a check that can report nothing".
    assert types_of("untyped-check") is None
    assert types_of("no-such-check") is None
    assert types_of(cast(str, ["pii"])) is None


def test_registered_types_stay_out_of_the_public_types_table() -> None:
    """README and corpus tests iterate TYPES and assume it is exactly the
    bundled checks; a registered check's types live in the private registry."""
    register("my-check", lambda **options: _my_check(), types=frozenset({"X"}))

    assert "my-check" not in detectors.TYPES
    assert set(detectors.TYPES) == set(AVAILABLE)


def test_importing_the_package_does_not_load_the_metadata_machinery() -> None:
    """`importlib.metadata` is a quarter of the import time and drags `email`,
    `socket` and `urllib.parse` in with it. Only a lookup that reaches the entry
    point scan needs it, so the import lives there. Asked of a fresh interpreter,
    because this process has long since imported it."""
    probe = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import jamjet_guardrails\n"
        "from jamjet_guardrails import build\n"
        "build('pii')\n"
        "loaded = sorted(set(sys.modules) - before)\n"
        "bad = [m for m in loaded if m.split('.')[0] in {'socket', 'urllib', 'email'}"
        " or m == 'importlib.metadata']\n"
        "print(repr(bad))\n"
    )
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]", done.stdout


def test_the_entry_point_group_is_the_documented_one() -> None:
    assert ENTRY_POINT_GROUP == "jamjet_guardrails.checks"


def test_the_root_exports_the_register_the_registry_defines() -> None:
    assert jamjet_guardrails.register is register
    assert "register" in jamjet_guardrails.__all__


def test_register_holds_the_registry_lock_while_it_checks_and_writes() -> None:
    """Deterministic: if `register` did not take the lock it would finish while
    this thread holds it, and the first assertion fails."""
    finished = threading.Event()

    def worker() -> None:
        register("my-check", lambda **options: _my_check())
        finished.set()

    thread = threading.Thread(target=worker)
    with detectors._LOCK:
        thread.start()
        assert not finished.wait(timeout=0.3), "register wrote while the lock was held"
    thread.join(timeout=5)
    assert finished.is_set()
    assert build("my-check").name == "my-check"


class _SlowToAnswer(dict[str, object]):
    """A registry that takes a moment to say whether a name is taken.

    The duplicate refusal is a check-then-write. Under the GIL the window
    between the two is a few bytecodes wide, and a test that merely starts
    threads and hopes passes without the lock (measured: it did). Making the
    answer slow widens that window to something every thread walks through, so
    without a lock they all hear "free" and all write.
    """

    def __contains__(self, key: object) -> bool:
        # The answer is read BEFORE the pause. Pausing first and then reading
        # lets the thread that woke first write before the others look, and the
        # race this exists to open closes itself.
        answer = super().__contains__(key)
        time.sleep(0.01)
        return answer


def test_concurrent_registrations_of_one_name_have_exactly_one_winner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(detectors, "_REGISTERED", _SlowToAnswer())
    threads_n = 8
    barrier = threading.Barrier(threads_n)
    outcomes: list[str] = []

    def worker() -> None:
        barrier.wait()
        try:
            register("contested", lambda **options: _my_check())
            outcomes.append("won")
        except GuardrailUnavailableError:
            outcomes.append("refused")

    threads = [threading.Thread(target=worker) for _ in range(threads_n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert sorted(outcomes) == ["refused"] * (threads_n - 1) + ["won"]


# --- both doors meet every refusal `build` makes -------------------------------


def _offer(door: str, name: str, factory: object, fake: FakeEntryPoints) -> None:
    """Make `factory` reachable by `name` through one of the two doors."""
    if door == "register":
        register(name, cast(Callable[..., Guardrail], factory))
    else:
        fake.add(name, factory, dist="offering-dist")


@pytest.mark.parametrize("door", ["register", "entry point"])
@pytest.mark.parametrize(
    ("factory", "refusal"),
    [
        (lambda **options: None, "does not implement"),
        (Half, "does not implement"),
        (BadKind, "unknown kind"),
        (Inert, "none of which it can run in"),
        (OnlyUnrunnableDirection, "none of which it can run in"),
        (NoneDirections, "membership"),
    ],
    ids=["none", "half-built", "unknown kind", "inert", "unrunnable direction", "none directions"],
)
def test_a_check_offered_through_either_door_meets_every_refusal_build_makes(
    door: str,
    factory: object,
    refusal: str,
    fake_entry_points: FakeEntryPoints,
) -> None:
    _offer(door, "offered", factory, fake_entry_points)

    with pytest.raises(GuardrailUnavailableError, match=refusal):
        build("offered")
    with pytest.raises(GuardrailUnavailableError, match=refusal):
        build_chain(["offered"])


@pytest.mark.parametrize("door", ["register", "entry point"])
def test_a_factorys_own_error_is_not_disguised_as_unavailability_by_either_door(
    door: str, fake_entry_points: FakeEntryPoints
) -> None:
    def exploding_init(**options: object) -> Guardrail:
        raise TypeError("detector __init__ is broken")

    _offer(door, "offered", exploding_init, fake_entry_points)
    with pytest.raises(TypeError, match="detector __init__ is broken"):
        build("offered")


def test_an_entry_point_that_loads_to_something_not_callable_is_refused(
    fake_entry_points: FakeEntryPoints,
) -> None:
    fake_entry_points.add("ep-check", 5)
    with pytest.raises(GuardrailUnavailableError, match="not callable"):
        build("ep-check")


# --- entry points ----------------------------------------------------------------


def test_an_entry_point_is_found_only_when_its_name_is_asked_for(
    fake_entry_points: FakeEntryPoints,
) -> None:
    fake_entry_points.add("ep-check", lambda **options: _my_check("ep-check"))
    fake_entry_points.add("other-ep", lambda **options: _my_check("other-ep"))
    assert fake_entry_points.loaded == []

    assert build("ep-check").name == "ep-check"
    assert fake_entry_points.loaded == ["ep-check"]


def test_an_entry_point_cannot_shadow_a_bundled_check(
    fake_entry_points: FakeEntryPoints,
) -> None:
    def exploding_factory(**options: object) -> Guardrail:  # pragma: no cover
        raise AssertionError("a bundled name must never reach an entry point")

    fake_entry_points.add("secrets", exploding_factory, dist="impostor-dist")

    assert isinstance(build("secrets"), SecretsGuardrail)
    assert fake_entry_points.loaded == []


def test_bundled_and_registered_checks_never_consult_entry_points(
    fake_entry_points: FakeEntryPoints,
) -> None:
    """Bundled, then registered, then entry points, and the later sources are
    only consulted when the earlier ones have nothing. Reading installed
    metadata costs a scan per build, and an unreadable install must not stop a
    check that never needed it."""
    register("my-check", lambda **options: _my_check())
    fake_entry_points.fails_with = RuntimeError("the metadata is unreadable")

    build("pii")
    build("my-check")
    assert fake_entry_points.listed == 0


def test_a_registered_check_wins_over_an_entry_point_of_the_same_name(
    fake_entry_points: FakeEntryPoints,
) -> None:
    register("my-check", lambda **options: _my_check())
    fake_entry_points.add("my-check", lambda **options: _my_check("from-entry-point"))

    assert build("my-check").name == "my-check"
    assert fake_entry_points.loaded == []


def test_two_distributions_declaring_one_name_are_refused(
    fake_entry_points: FakeEntryPoints,
) -> None:
    """Which one runs would depend on the order the installer happened to leave
    them in. Refused naming both, and neither is loaded: refusing is not a
    reason to run third-party import code."""
    fake_entry_points.add("ep-check", lambda **options: _my_check(), dist="first-dist")
    fake_entry_points.add("ep-check", lambda **options: _my_check(), dist="second-dist")

    with pytest.raises(GuardrailUnavailableError) as exc:
        build("ep-check")
    message = str(exc.value)
    assert "first-dist" in message and "second-dist" in message
    assert "ep-check" in message
    assert fake_entry_points.loaded == []


@pytest.mark.parametrize("raised", [ImportError, ValueError], ids=["ImportError", "ValueError"])
def test_an_entry_point_that_raises_on_load_is_unavailable_and_names_its_distribution(
    raised: type[Exception], fake_entry_points: FakeEntryPoints
) -> None:
    original = raised("SENTINEL-message-4471")
    fake_entry_points.add("ep-check", original, dist="broken-dist")

    with pytest.raises(GuardrailUnavailableError) as exc:
        build("ep-check")
    message = str(exc.value)
    assert "broken-dist" in message
    assert "ep-check" in message
    assert raised.__name__ in message
    # The exception's own message may quote anything, so it stays out of ours;
    # it is still on the chain, in the traceback, for whoever debugs the package.
    assert "SENTINEL-message-4471" not in message
    assert exc.value.__cause__ is original


def test_a_very_long_exception_type_name_does_not_make_a_very_long_refusal(
    fake_entry_points: FakeEntryPoints,
) -> None:
    """The class is chosen by whatever package raised, so its name is bounded
    like every other caller-chosen string that reaches a message here."""
    huge = type("E" * 5000, (Exception,), {})
    fake_entry_points.add("ep-check", huge("x"))
    with pytest.raises(GuardrailUnavailableError) as on_load:
        build("ep-check")
    assert len(str(on_load.value)) < 1000

    fake_entry_points.fails_with = huge("x")
    with pytest.raises(GuardrailUnavailableError) as on_listing:
        build("another-name")
    assert len(str(on_listing.value)) < 1000


def test_an_entry_point_with_no_distribution_is_still_named_honestly(
    fake_entry_points: FakeEntryPoints,
) -> None:
    fake_entry_points.add("ep-check", ImportError("x"), dist=None)

    with pytest.raises(GuardrailUnavailableError, match="unknown distribution"):
        build("ep-check")


def test_the_unknown_name_message_lists_registered_and_entry_point_names(
    fake_entry_points: FakeEntryPoints,
) -> None:
    register("zz-registered", lambda **options: _my_check("zz-registered"))
    fake_entry_points.add("zz-from-an-entry-point", lambda **options: _my_check())
    fake_entry_points.add("secrets", lambda **options: _my_check())

    with pytest.raises(GuardrailUnavailableError) as exc:
        build("nope")
    message = str(exc.value)
    assert "'nope'" in message
    assert "zz-registered" in message
    assert "zz-from-an-entry-point" in message
    assert "pii" in message
    # A name offered by two sources is listed once.
    assert message.count("'secrets'") == 1
    # Listing a name is not loading what it points at.
    assert fake_entry_points.loaded == []


def test_the_unknown_name_message_survives_a_registered_key_that_is_not_a_string(
    monkeypatch: pytest.MonkeyPatch, fake_entry_points: FakeEntryPoints
) -> None:
    """The mixed-key case `sorted(..., key=repr)` exists for, with the new
    sources in the list: the error path must still construct its own error."""
    monkeypatch.setattr(detectors, "_REGISTERED", {cast(str, 5): (PiiGuardrail, None)})
    fake_entry_points.add("ep-check", lambda **options: _my_check())

    with pytest.raises(GuardrailUnavailableError, match="not available"):
        build("nope")


def test_a_failure_to_read_the_installed_metadata_is_unavailable_not_a_raw_error(
    fake_entry_points: FakeEntryPoints,
) -> None:
    fake_entry_points.fails_with = RuntimeError("SENTINEL-metadata-9917")

    with pytest.raises(GuardrailUnavailableError) as exc:
        build("ep-check")
    message = str(exc.value)
    assert "RuntimeError" in message
    assert ENTRY_POINT_GROUP in message
    assert "SENTINEL-metadata-9917" not in message


def test_a_real_entry_point_in_installed_metadata_is_found_and_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fakes above are only as good as my reading of `importlib.metadata`.
    This one goes through the real thing: a distribution on `sys.path` whose
    `entry_points.txt` declares two checks, one that loads and one that cannot."""
    root = tmp_path
    module = "jg_real_entry_point_module"
    (root / f"{module}.py").write_text(
        "from jamjet_guardrails import PatternGuardrail\n"
        "def factory(**options):\n"
        "    return PatternGuardrail(name='real-ep', version='1', patterns={'X': r'x{3}'})\n"
    )
    dist_info = root / "jg_real_entry_point_dist-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: jg-real-entry-point-dist\nVersion: 1.0\n"
    )
    (dist_info / "entry_points.txt").write_text(
        f"[{ENTRY_POINT_GROUP}]\nreal-ep = {module}:factory\nbroken-ep = {module}:not_there\n"
    )
    monkeypatch.syspath_prepend(str(root))
    try:
        built = build("real-ep")
        assert built.name == "real-ep"
        assert built.check("xxx", OUT).decision == "deny"

        with pytest.raises(GuardrailUnavailableError, match="jg-real-entry-point-dist"):
            build("broken-ep")
    finally:
        sys.modules.pop(module, None)
