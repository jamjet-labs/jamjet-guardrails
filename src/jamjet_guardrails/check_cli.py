"""``jamjet-guardrails check``: one text on stdin, one JSON verdict on stdout.

The door for shells, CI and other languages. It builds a ``Guard`` from a
policy, reads all of stdin, checks it once and prints what ``Guard.check``
decided as a single JSON object. Nothing here decides anything: the verdict is
``GuardResult.to_dict()`` and one more key, ``content``, the text to use
(``null`` on a deny).

Exit codes. ``0`` is an allow. ``1`` is a redact or a deny. ``2`` is no verdict
at all: a bad invocation, stdin that is not valid UTF-8, or a fault inside this
command. The last is a ``2`` and not a ``1`` so that a script cannot read a
crash as a deny, and never a ``0``: a run that did not decide must not look like
one that allowed. On ``2`` stdout is empty and stderr is one plain line.

What reaches the two streams. The record holds no text, only each check's name,
version and decision, the type and span of each finding, and a SHA-256 of what
the check read. On a deny ``content`` is ``null``, so nothing the caller sent is
written anywhere. On a redact ``content`` is the rewrite, which is what the
caller asked for. Every message on stderr is built from this module's own words
and from the command line, and never from stdin or from the message of an
exception: an exception's message can quote the content it was raised over, and
a library's message about a policy file quotes the file's keys and values, which
is wrong in a CI log if the path was a credentials file.

stdin is read as bytes and decoded as strict UTF-8. Nothing is repaired or
guessed: bytes that are not UTF-8, UTF-16 included, are a ``2``. A byte-order
mark decodes to the character it is and is checked with the rest, a NUL is a
character like any other, and empty input is checked and answered like any
other text. There is no size limit; all of stdin is read and checked.

stdout is written as bytes, UTF-8 whatever the terminal's locale, as one line:
the characters ``splitlines`` would also break at are escaped, so a reader that
splits on more than newline still sees one object.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Sequence
from typing import Any, NoReturn, cast

from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.guard import Guard, GuardResult
from jamjet_guardrails.policy import POLICIES
from jamjet_guardrails.scan.positions import safe_line
from jamjet_guardrails.types import _DIRECTIONS, _ORIGINS, Direction, Origin

_PROG = "jamjet-guardrails check"

# The line breaks `str.splitlines` knows that JSON does not escape. The rest of
# what it breaks at (CR, VT, FF, FS, GS, RS) is a control character, which JSON
# escapes already.
_LINE_BREAKS = {"\u0085": "\\u0085", " ": "\\u2028", " ": "\\u2029"}

_DESCRIPTION = """\
Read text on stdin, check it under a policy, and print the verdict as one JSON
object on one line. Exit 0 allows the text, 1 redacts or denies it, 2 means no
verdict was given."""

_EPILOG = """\
stdin:
  Read as bytes and decoded as strict UTF-8. Anything else, UTF-16 included,
  is exit 2: nothing is repaired or guessed. A leading byte-order mark is kept
  and checked as a character, a NUL is a character, and empty input is checked
  like any other text. The text is checked exactly as sent, a trailing newline
  included, and there is no size limit.

stdout:
  One JSON object, then one newline, in UTF-8. It is what Guard.check(...)
  .to_dict() records, which holds each check's name, version and decision, the
  type and span of each finding, and a SHA-256 of what the check read, and
  never the text itself, plus "content":

    {"decision": "allow" | "redact" | "deny",
     "items": [...], "skipped": [...], "refused": [...],
     "content": "the text to use" | null}

  "content" is the input unchanged on allow, the rewritten text on redact and
  null on deny. On a deny nothing that was sent is written to stdout or stderr.

exit codes:
  0  allow
  1  redact or deny
  2  no verdict: bad invocation, stdin that is not UTF-8, or a fault inside
     the command (stdout is empty and stderr is one line)
"""


class _Refusal(Exception):
    """This run cannot give a verdict; the message says why in words of our own."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse's own `error` prints the usage block and exits, which is
        # several lines. The line below is the one a script sees.
        raise _Refusal(message)


def _parser() -> _Parser:
    named = ", ".join(sorted(POLICIES))
    parser = _Parser(
        prog=_PROG,
        description=_DESCRIPTION,
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # An abbreviation that is unique today stops being one the day an option
        # is added, and a script that used it would then fail.
        allow_abbrev=False,
    )
    parser.add_argument(
        "--policy",
        default="default",
        metavar="NAME_OR_PATH",
        help=(
            f"a named policy ({named}) or the path of a policy file. A value ending in "
            ".json or .toml is read as a file (TOML needs Python 3.11 or later) and any "
            "other value must be a named policy, which is the rule Guard and load_policy "
            "apply. A refused policy is reported without quoting the file; "
            "load_policy(path) in Python shows the reason. (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--direction",
        choices=_DIRECTIONS,
        default="input",
        help=(
            "input checks text on its way to a model, output checks what comes back "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--origin",
        choices=_ORIGINS,
        default="user",
        help=(
            "where the text came from. On input it selects that origin's list of checks; "
            "on output it is recorded in the verdict (default: %(default)s)"
        ),
    )
    return parser


def _say(message: str) -> None:
    """One line on stderr, made safe for a log, and never a reason to stop."""
    # With stderr gone there is nothing to report to, and the exit code stands.
    with contextlib.suppress(Exception):
        sys.stderr.write(f"{_PROG}: {safe_line(message)}\n")
        sys.stderr.flush()


def _guard(spec: str) -> Guard:
    """A ``Guard`` for ``spec``, which ``load_policy`` reads as a name or as a path."""
    try:
        return Guard(spec)
    except GuardrailUnavailableError:
        # Raised outside the block and with nothing of the library's message:
        # for a policy file it quotes the file's keys, check names and values.
        pass
    named = ", ".join(sorted(POLICIES))
    raise _Refusal(
        f"cannot load policy {spec!r}: a name is one of {named}; a path ends in .json or "
        ".toml, can be read, and holds a valid policy whose checks are all installed. "
        "Call load_policy on it in Python for the reason"
    )


def _read_stdin() -> str:
    stream = sys.stdin
    if stream is None:
        raise _Refusal("stdin is closed, so there is nothing to check")
    # The byte stream where there is one, so no newline is translated and no
    # decoder of the terminal's choosing runs. A stand-in that only has text
    # (an embedding that swapped in `StringIO`) is read as the text it holds.
    source = getattr(stream, "buffer", stream)
    try:
        data = source.read()
    except (OSError, ValueError):
        raise _Refusal("cannot read stdin") from None
    if isinstance(data, str):
        return data
    try:
        return bytes(data).decode("utf-8")
    except UnicodeDecodeError as exc:
        # The offset only. The exception holds the bytes it failed on.
        offset = exc.start
    raise _Refusal(
        f"stdin is not valid UTF-8 (first bad byte at offset {offset}); nothing was checked"
    )


def _check(guard: Guard, text: str, direction: Direction, origin: Origin) -> GuardResult:
    try:
        return guard.check(text, direction=direction, origin=origin)
    except GuardrailUnavailableError:
        pass
    raise _Refusal(
        f"the policy cannot check direction {direction!r} with origin {origin!r}; "
        "nothing was decided"
    )


def _encoded(result: GuardResult) -> bytes:
    """The whole answer as bytes, built before any of it is written."""
    content = None if result.decision == "deny" else result.text
    if result.decision != "deny" and content is None:
        # No text to use is not an allow or a redact, whatever else it says.
        raise _Refusal("the verdict carried no text to use; nothing was decided")
    record: dict[str, Any] = {**result.to_dict(), "content": content}
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    for char, escaped in _LINE_BREAKS.items():
        line = line.replace(char, escaped)
    return (line + "\n").encode("utf-8")


def _write(data: bytes) -> None:
    stream = sys.stdout
    if stream is None:
        raise _Refusal("stdout is closed, so the verdict cannot be delivered")
    try:
        buffer = getattr(stream, "buffer", None)
        if buffer is not None:
            buffer.write(data)
            buffer.flush()
        else:
            stream.write(data.decode("utf-8"))
            stream.flush()
    except (OSError, ValueError):
        _discard_the_rest(stream)
        raise _Refusal("cannot write the verdict to stdout") from None


def _discard_the_rest(stream: Any) -> None:
    """Point stdout at the null device, so the flush at interpreter exit cannot fail.

    A reader that went away leaves bytes in the buffer, and the interpreter's own
    flush at exit would then print an ``Exception ignored`` message of its own
    and exit 120, which is neither of ours.
    """
    try:
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null, stream.fileno())
        finally:
            os.close(null)
    except (OSError, ValueError, AttributeError):
        pass


def _run(argv: Sequence[str]) -> int:
    args = _parser().parse_args(list(argv))
    direction = cast(Direction, args.direction)
    origin = cast(Origin, args.origin)
    # The policy before stdin: a bad policy is refused with no input in the
    # process, and a long-running producer on the other end of the pipe is not
    # read for nothing.
    guard = _guard(args.policy)
    text = _read_stdin()
    result = _check(guard, text, direction, origin)
    _write(_encoded(result))
    return 0 if result.decision == "allow" else 1


def main(argv: Sequence[str]) -> int:
    try:
        return _run(argv)
    except _Refusal as refusal:
        _say(str(refusal))
    except Exception as exc:  # noqa: BLE001 - fail closed on any fault
        # Say only what kind of fault it was. The message of an
        # exception raised while a text is being checked can hold that text.
        _say(f"internal error ({type(exc).__name__}); nothing was decided")
    return 2
