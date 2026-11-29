"""``jamjet-guardrails check``: one text on stdin, one JSON verdict on stdout.

The door for shells, CI and other languages. It builds a ``Guard`` from a
policy, reads all of stdin, checks it once and prints what ``Guard.check``
decided as a single JSON object. Nothing here decides anything: the verdict is
``GuardResult.to_dict()`` and one more key, ``content``, the text to use
(``null`` on a deny).

Exit codes. ``0`` is an allow. ``1`` is a redact or a deny. ``2`` is no verdict
at all: a bad invocation, stdin that is not UTF-8 text, a verdict that could not
be written whole, or a fault inside this command. That last is a ``2`` and not a
``1`` so that a script cannot read a crash as a deny, and never a ``0``: a run
that did not decide must not look like one that allowed. ``130`` is Ctrl-C. On
``2`` stdout is empty (or, if the write failed part way, holds no newline) and
stderr is one plain line. The code is decided only after the whole object and its
newline have been written and flushed.

That is structural. Once the arguments are parsed, ``main`` returns ``0`` or ``1``
only from the end of ``_run``, which is after the write. Anything else that ends
the run before then is a ``2``, whatever it is and wherever it comes from: loading
the policy, loading a plugin's module, a check's factory, a check, reading, or
writing. That includes ``SystemExit`` with any code, ``0`` and ``None`` among
them, which a plugin can raise from code the library does not guard and which the
interpreter would turn into an exit code of its own. Only the class is named on
stderr, never the exception's code or message, and the step that names it and
writes the line cannot change the code either: a class name that will not be read
becomes a fixed word, and whatever writing the line raises is dropped, Ctrl-C
excepted. The parser's own exit for ``--help`` is raised before that and is left
alone.

Once the write has started, a run that ends without having finished it, Ctrl-C
included, points stdout at the null device before it returns, so that the
interpreter's flush as it exits has nothing left to block on or fail at.

What reaches the two streams. The record holds no text, only each check's name,
version and decision, the type and span of each finding, and a SHA-256 of what
the check read. On a deny ``content`` is ``null``, and on a redact it is the
rewrite, so no text that was sent is printed on a deny and the redacted text is
not printed on a redact. The hash is the exception that matters: it is of the
whole input, unsalted, so a short or guessable input can be confirmed from it,
and the help and the changelog say so. Every message on stderr is built from this
module's own words, from the command line, and, for a policy that will not load,
from the library's message about that policy, which names the key or check at
fault. That last is safe because the policy is judged before stdin is read: no
text that was sent is in the process yet. A message that comes from an exception
raised while a text is being checked is never printed, only the exception's
class, because such a message can quote the content it was raised over.

stdin is read as bytes, to the true end of the input, and decoded as strict
UTF-8. A descriptor that is non-blocking (a parent can make it so, and the mode
is shared) gives "nothing yet" as ``None`` or ``EAGAIN``, which is a reason to
wait until it is readable and never the end; only an empty read is the end. The
mode is not changed. Nothing is repaired or guessed: bytes that are not UTF-8
are a ``2``, and so is a NUL byte, because UTF-16 and UTF-32 text without a
byte-order mark is valid UTF-8 full of NULs and every pattern misses it. A
byte-order mark decodes to the character it is and is checked with the rest, and
empty input is checked and answered like any other text. There is no size limit.

stdout is written as bytes, UTF-8 whatever the terminal's locale, as one line:
the characters ``splitlines`` would also break at are escaped, so a reader that
splits on more than newline still sees one object. Every byte is written: a short
write, ``None`` or ``EAGAIN`` waits until the descriptor is writable and goes on,
and anything else is a ``2``. A reader that is slow is waited on for as long as it
takes, and one that never reads holds the process until it is killed, as a
blocking write would. Only a stream with no descriptor to wait on is given up on,
after ``_STALLS`` rounds in a row that take nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import sys
import time
from collections.abc import Sequence
from typing import Any, NoReturn, cast

from jamjet_guardrails.errors import GuardrailUnavailableError
from jamjet_guardrails.guard import Guard, GuardResult
from jamjet_guardrails.policy import POLICIES, load_policy
from jamjet_guardrails.scan.positions import safe_line
from jamjet_guardrails.types import _DIRECTIONS, _ORIGINS, Direction, Origin

_PROG = "jamjet-guardrails check"

# The line breaks `str.splitlines` knows that JSON does not escape. The rest of
# what it breaks at (CR, VT, FF, FS, GS, RS) is a control character, which JSON
# escapes already.
_LINE_BREAKS = {"\u0085": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}

# How much of stdin is asked for in one read.
_CHUNK = 1 << 20
# Seconds to wait when a stream has no descriptor to wait on.
_POLL = 0.01
# Rounds in a row in which a stream that has no descriptor to wait on, and so was
# only slept for, still took nothing, after which the write is given up as a
# failure and not retried for ever. A stream with a descriptor is not counted:
# `select` said it could take bytes, and `BufferedWriter.flush` does not say how
# much it moved, so a slow reader that keeps moving looks like one that is stuck.
# The cost is accepted: a descriptor that reports writable for ever and never
# takes a byte would spin until killed, and it can never produce a verdict or
# exit 0.
_STALLS = 100
# What is kept of a message that comes from a library.
_MESSAGE_LIMIT = 2000
# What is kept of the name of a class a plugin raised.
_NAME_LIMIT = 200

_DESCRIPTION = """\
Read text on stdin, check it under a policy, and print the verdict as one JSON
object on one line. Exit 0 allows the text, 1 redacts or denies it, 2 means no
verdict was given."""

_EPILOG = """\
stdin:
  Read as bytes, to the end of the input (a slow or non-blocking pipe is waited
  on), and decoded as strict UTF-8. Anything else is exit 2: nothing is repaired
  or guessed. A NUL byte is refused, because UTF-16 and UTF-32 text is full of
  them and would be read as nonsense instead of as the text it holds. A leading
  byte-order mark is kept and checked as a character, and empty input is checked
  like any other text. The text is checked exactly as sent, a trailing newline
  included, and there is no size limit.

stdout:
  One JSON object, then one newline, in UTF-8, written in full before the exit
  code is decided. It is what Guard.check(...).to_dict() records, which holds
  each check's name, version and decision, the type and span of each finding and
  a SHA-256 of what the check read, plus "content":

    {"decision": "allow" | "redact" | "deny",
     "items": [...], "skipped": [...], "refused": [...],
     "content": "the text to use" | null}

  "content" is the input unchanged on allow, the rewritten text on redact and
  null on deny. On a deny no text that was sent is printed, and on a redact the
  redacted text is not printed. The verdict does carry a SHA-256 of the input,
  in the saw field of each check, so a short or guessable input (one id number,
  one card number) can be confirmed from it. Treat the verdict as you treat the
  input, or drop the saw fields before you store it.

exit codes:
  0  allow
  1  redact or deny
  2  no verdict: bad invocation, stdin that is not UTF-8 text, a verdict that
     could not be written whole, or a fault inside the command

  On 2, stderr is one line and stdout is empty or, if a write failed part way,
  holds a cut-off line with no newline. 130 is Ctrl-C. Treat any exit code other
  than 0 as not allowed.
"""


class _Refusal(Exception):
    """This run cannot give a verdict; the message says why."""


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        # argparse's own `error` prints the usage block and exits, which is
        # several lines. The line below is the one a script sees.
        raise _Refusal(message)


class _Once(argparse.Action):
    """An option that may be given once: a second `--policy` is not settled by taking the last."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,
    ) -> None:
        seen = f"_{self.dest}_seen"
        if getattr(namespace, seen, False):
            parser.error(f"argument {option_string}: given more than once")
        setattr(namespace, seen, True)
        setattr(namespace, self.dest, values)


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
        action=_Once,
        default="default",
        metavar="NAME_OR_PATH",
        help=(
            f"a named policy ({named}) or the path of a policy file. A value ending in "
            ".json or .toml is read as a file (TOML needs Python 3.11 or later) and any "
            "other value must be a named policy. That is the rule Guard and load_policy "
            "apply, so a file called default in the current directory is not read. A "
            "refused file is reported with the library's reason, which names the key or "
            "check that is wrong. (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--direction",
        action=_Once,
        choices=_DIRECTIONS,
        default="input",
        help=(
            "input checks text on its way to a model, output checks what comes back "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--origin",
        action=_Once,
        choices=_ORIGINS,
        default=None,
        help=(
            "where the text came from. On input it selects that origin's list of checks; "
            "on output it is recorded in the verdict. When it is not given, Guard.check "
            "decides, as it does for a caller of the library "
            "(default: user on input, model on output)"
        ),
    )
    return parser


def _say(message: str) -> None:
    """One line on stderr, made safe for a log, and never a reason to stop."""
    # With stderr gone, or replaced by something that raises, there is nothing to
    # report to and the exit code stands. Only Ctrl-C is the operator's to keep.
    try:
        sys.stderr.write(f"{_PROG}: {safe_line(message)}\n")
        sys.stderr.flush()
    except KeyboardInterrupt:
        raise
    except BaseException:  # noqa: BLE001 - reporting must not change the exit code
        return


def _fault(exc: BaseException) -> str:
    # The class only. The message of an exception raised while a text is being
    # checked can hold that text. The class is somebody else's object and its name
    # is one more thing that can raise, so a fixed word stands in for it then.
    name = "unknown"
    try:
        found: object = type(exc).__name__
        if type(found) is str:
            name = found[:_NAME_LIMIT]
    except BaseException:  # noqa: BLE001 - the name is not worth a different exit code
        name = "unknown"
    return f"internal error ({name}); nothing was decided"


def _bounded(text: str) -> str:
    return text if len(text) <= _MESSAGE_LIMIT else text[:_MESSAGE_LIMIT] + "..."


def _guard(spec: str) -> Guard:
    """A ``Guard`` for ``spec``, which ``load_policy`` reads as a name or as a path."""
    try:
        return Guard(spec)
    except GuardrailUnavailableError as exc:
        reason = str(exc)
    # The library's own message names the key or check that is wrong, and that is
    # what an operator fixing a policy file needs. The file is theirs, and no text
    # that was sent is in this process yet: the policy is judged before stdin.
    # Only a value that is neither a listed name nor a file path is ours to word.
    if spec in POLICIES or spec.endswith((".json", ".toml")):
        raise _Refusal(_bounded(reason))
    raise _Refusal(_unknown_name(spec))


def _unknown_name(spec: str) -> str:
    """Which names exist, and which of them this environment cannot use, and why."""
    usable: list[str] = []
    refused: list[str] = []
    for name in sorted(POLICIES):
        try:
            load_policy(name)
        except GuardrailUnavailableError as exc:
            refused.append(f"{name}: {exc}")
        else:
            usable.append(name)
    line = f"{spec[:200]!r} is not a named policy. The named policies are {', '.join(usable)}."
    if refused:
        line += " Listed but refused in this environment: " + "; ".join(refused) + "."
    line += " A policy file path ends in .json or .toml."
    return _bounded(line)


def _wait(stream: Any, *, writing: bool) -> bool:
    """Block until the stream's descriptor is ready, or sleep where it has none.

    ``True`` when it waited on a descriptor and ``select`` reported it ready,
    ``False`` when it could only sleep. A caller counts a round against the
    stream's stall limit only in the second case.
    """
    try:
        fd = stream.fileno()
        if writing:
            select.select([], [fd], [])
        else:
            select.select([fd], [], [])
    except (OSError, ValueError, AttributeError):
        time.sleep(_POLL)
        return False
    return True


def _read_all(source: Any) -> bytes | str:
    """Everything up to the true end of the input, which is an empty read and nothing else."""
    chunks: list[Any] = []
    while True:
        try:
            chunk = source.read(_CHUNK)
        except BlockingIOError:
            chunk = None
        if chunk is None:
            # Nothing yet, not nothing more.
            _wait(source, writing=False)
            continue
        if len(chunk) == 0:
            break
        chunks.append(chunk)
    if chunks and isinstance(chunks[0], str):
        return "".join(chunks)
    return b"".join(chunks)


def _text_of(data: bytes | str) -> str:
    if isinstance(data, str):
        nul = data.find("\x00")
    else:
        nul = data.find(b"\x00")
    if nul >= 0:
        # UTF-16 and UTF-32 without a mark are valid UTF-8 with a NUL between
        # every pair of letters, and no pattern matches them.
        raise _Refusal(
            f"stdin holds a NUL byte (first at offset {nul}), so it is not UTF-8 text; "
            "UTF-16 and UTF-32 text are full of them. Nothing was checked"
        )
    if isinstance(data, str):
        return data
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        # The offset only. The exception holds the bytes it failed on.
        offset = exc.start
    raise _Refusal(
        f"stdin is not valid UTF-8 (first bad byte at offset {offset}); nothing was checked"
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
        data = _read_all(source)
    except (OSError, ValueError):
        raise _Refusal("cannot read stdin") from None
    return _text_of(data)


def _encoded(result: GuardResult) -> bytes:
    """The whole answer as bytes, built before any of it is written."""
    content = None if result.decision == "deny" else result.text
    record: dict[str, Any] = {**result.to_dict(), "content": content}
    line = json.dumps(record, ensure_ascii=False, allow_nan=False)
    for char, escaped in _LINE_BREAKS.items():
        line = line.replace(char, escaped)
    return (line + "\n").encode("utf-8")


def _write_all(stream: Any, data: bytes) -> None:
    """Every byte of ``data`` into ``stream`` and flushed, or an ``OSError``.

    A raw file object (``python -u``, ``PYTHONUNBUFFERED``) returns the count it
    took, or ``None`` when a non-blocking descriptor had no room, and a buffered
    one raises ``BlockingIOError`` carrying how many bytes it took before it
    stopped. Neither is the end: take what was taken, wait until the descriptor
    can take more, and go on. Any other ``OSError`` is not waited for.

    A reader that is slow is waited on for as long as it takes, because after
    ``select`` reports the descriptor writable a round that moved nothing we can
    see is not proof of a stall (``BufferedWriter.flush`` hides how much it moved).
    Only a stream with no descriptor to wait on is given up on, after ``_STALLS``
    rounds that took nothing.
    """
    buffer = getattr(stream, "buffer", None)
    if buffer is None:
        # A text-only stand-in has no bytes to count.
        stream.write(data.decode("utf-8"))
        stream.flush()
        return
    view = memoryview(data)
    stalls = 0
    while len(view):
        try:
            taken = buffer.write(view)
        except BlockingIOError as exc:
            taken = getattr(exc, "characters_written", 0)
        taken = taken or 0
        view = view[taken:]
        if taken:
            stalls = 0
            continue
        if not _wait(buffer, writing=True):
            stalls += 1
            if stalls > _STALLS:
                raise OSError("the stream took nothing")
    stalls = 0
    while True:
        try:
            buffer.flush()
            return
        except BlockingIOError as exc:
            if getattr(exc, "characters_written", 0):
                # It took some and stopped: moving, however slowly, is not stalled.
                stalls = 0
                continue
            if not _wait(buffer, writing=True):
                stalls += 1
                if stalls > _STALLS:
                    raise OSError("the stream flushed nothing") from None


def _write(data: bytes) -> None:
    stream = sys.stdout
    if stream is None:
        raise _Refusal("stdout is closed, so the verdict cannot be delivered")
    try:
        _write_all(stream, data)
    except (OSError, ValueError):
        _discard_the_rest(stream)
        raise _Refusal("cannot write the verdict to stdout") from None
    except BaseException:
        # Ctrl-C, or an exit asked for from inside the stream: some of the bytes
        # may be in the buffer still, and the flush at interpreter exit would
        # block on them (a pipe nobody reads) or fail at them (a non-blocking one).
        _discard_the_rest(stream)
        raise


def _discard_the_rest(stream: Any) -> None:
    """Point stdout at the null device, so the flush at interpreter exit cannot fail.

    A reader that went away, or a file that is full, leaves bytes in the buffer,
    and the interpreter's own flush at exit would then print an ``Exception
    ignored`` message of its own and exit 120, which is neither of ours. Ctrl-C
    while the write waits on a reader that never reads leaves the same bytes, and
    on a blocking pipe the flush at exit would wait on them for ever.

    The redirect is one way and is not undone: after it, this process's stdout is
    the null device. That is right for a command that is about to exit. A caller
    that runs ``main`` in its own process and sees a write fail or stop must not
    expect to print to that stream again.
    """
    try:
        null = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(null, stream.fileno())
        finally:
            os.close(null)
    except (OSError, ValueError, AttributeError):
        pass


def _run(args: argparse.Namespace) -> int:
    """Everything after the arguments, and the only place a ``0`` or a ``1`` comes from.

    It returns after the write and not before, so a caller that gets a code from it
    knows the whole verdict was written. Whatever ends it sooner is for ``main``.
    """
    direction = cast(Direction, args.direction)
    # `None` when it was not given, and `Guard.check` says what that means: the
    # origin is not restated here, so it cannot drift from the library's.
    origin = cast("Origin | None", args.origin)
    # The policy before stdin: a bad policy is refused with no input in the
    # process, and a long-running producer on the other end of the pipe is not
    # read for nothing.
    guard = _guard(args.policy)
    text = _read_stdin()
    result = guard.check(text, direction=direction, origin=origin)
    _write(_encoded(result))
    return 0 if result.decision == "allow" else 1


def _ended_by(exc: BaseException) -> int:
    """The exit code for a run that stopped before its verdict was written.

    Working out what to say is separate from saying it, and the code is settled
    first, so that nothing raised by the reporting can change it: `exc` came from
    code that is not ours and so can be asked nothing without risk.
    """
    code = 2
    message = "internal error; nothing was decided"
    try:
        if isinstance(exc, _Refusal):
            message = str(exc)
        elif isinstance(exc, KeyboardInterrupt):
            code = 130
            message = "interrupted; nothing was decided"
        else:
            # `SystemExit` among the rest, whatever its code. Its code could be a
            # string that holds text, so only the class is named.
            message = _fault(exc)
    except BaseException:  # noqa: BLE001 - the fixed words stand in for what was lost
        code, message = 2, "internal error; nothing was decided"
    _say(message)
    return code


def main(argv: Sequence[str]) -> int:
    try:
        args = _parser().parse_args(list(argv))
    except SystemExit:
        # The parser's own, for `--help`, raised before anything is checked.
        raise
    except BaseException as exc:  # noqa: BLE001 - fail closed on any fault
        return _ended_by(exc)
    try:
        return _run(args)
    except BaseException as exc:  # noqa: BLE001 - not a verdict, so not a 0 or a 1
        return _ended_by(exc)
