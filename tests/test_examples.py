"""The examples are executed, not read.

Every script in `examples/` runs in a new interpreter from an empty directory.
It must exit 0 with nothing on stderr and print exactly what the file of the
same name in `examples/expected/` holds. A reader who runs a script sees those
lines, so an example that drifts from the library fails here rather than in a
reader's terminal.

If an expected file is wrong, regenerate it with
`python examples/<name>.py > examples/expected/<name>.txt` and READ the result
against the script's docstring before committing it. A file written from the
script's own output and never read says only that the script is deterministic.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
EXPECTED = EXAMPLES / "expected"

SCRIPTS = sorted(EXAMPLES.glob("*.py"))

# Top-level modules that open a socket. "No network call" is a claim about what
# an example does, and a script that never imports one of these cannot make it.
# The same list `tests/test_readme.py` holds the shipped source to.
_NETWORK_MODULES = frozenset(
    {
        "ftplib",
        "http",
        "httpx",
        "imaplib",
        "poplib",
        "requests",
        "smtplib",
        "socket",
        "socketserver",
        "ssl",
        "telnetlib",
        "urllib",
        "urllib3",
        "webbrowser",
        "xmlrpc",
    }
)


def test_there_are_examples_to_run() -> None:
    """A glob that came back empty would make every test below vacuous."""
    assert SCRIPTS, f"no example scripts under {EXAMPLES}"


@pytest.mark.parametrize("script", SCRIPTS, ids=[path.stem for path in SCRIPTS])
def test_the_example_prints_what_its_expected_file_holds(script: Path, tmp_path: Path) -> None:
    expected_file = EXPECTED / f"{script.stem}.txt"
    assert expected_file.is_file(), f"{script.name} has no {expected_file.relative_to(ROOT)}"
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert done.returncode == 0, f"{script.name} exited {done.returncode}:\n{done.stderr}"
    assert done.stderr == "", f"{script.name} wrote to stderr:\n{done.stderr}"
    assert done.stdout == expected_file.read_text(encoding="utf-8"), (
        f"{script.name} prints something other than {expected_file.relative_to(ROOT)}"
    )


@pytest.mark.parametrize("script", SCRIPTS, ids=[path.stem for path in SCRIPTS])
def test_the_example_prints_the_same_when_stdout_is_not_utf8(script: Path, tmp_path: Path) -> None:
    """The same output when the terminal cannot write anything but ASCII.

    Windows writes redirected stdout in the ANSI code page, and a C locale
    writes ASCII, so a script that prints a character outside it raises
    `UnicodeEncodeError` on a reader's machine while passing here. One did:
    `choose_a_policy.py` printed a Cyrillic letter. `PYTHONIOENCODING=ascii`
    stands in for both, and the expected file is the same one, so a script that
    needs a non-ASCII character prints it with `!a`, which also shows the reader
    which character it is.
    """
    env = {**os.environ, "PYTHONIOENCODING": "ascii"}
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        env=env,
        check=False,
    )
    assert done.returncode == 0, f"{script.name} exited {done.returncode}:\n{done.stderr!r}"
    assert done.stderr == b"", f"{script.name} wrote to stderr:\n{done.stderr!r}"
    assert done.stdout == (EXPECTED / f"{script.stem}.txt").read_bytes(), (
        f"{script.name} prints something else when stdout is ASCII"
    )


def test_every_script_has_an_expected_file_and_the_reverse() -> None:
    scripts = {path.stem for path in SCRIPTS}
    expected = {path.stem for path in EXPECTED.glob("*.txt")}
    assert scripts == expected, (
        f"scripts without an expected file: {sorted(scripts - expected)}; "
        f"expected files without a script: {sorted(expected - scripts)}"
    )


def test_the_examples_readme_names_every_script_and_only_scripts_that_exist() -> None:
    text = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    unnamed = [path.name for path in SCRIPTS if path.name not in text]
    assert unnamed == [], f"examples/README.md does not name {unnamed}"
    named = set(re.findall(r"`([A-Za-z0-9_]+\.py)`", text))
    missing = sorted(name for name in named if not (EXAMPLES / name).is_file())
    assert missing == [], f"examples/README.md names scripts that do not exist: {missing}"


#: The count `examples/README.md` opens with, as a word. A script added or
#: removed without the sentence changing fails here.
_COUNT_WORDS = {12: "Twelve", 13: "Thirteen", 14: "Fourteen", 15: "Fifteen"}


def test_the_examples_readme_states_how_many_scripts_there_are() -> None:
    word = _COUNT_WORDS.get(len(SCRIPTS))
    assert word is not None, f"{len(SCRIPTS)} scripts; add the word to this table"
    text = " ".join((EXAMPLES / "README.md").read_text(encoding="utf-8").split())
    assert f"{word} short scripts for jamjet-guardrails." in text, (
        f"examples/README.md does not say there are {len(SCRIPTS)} scripts"
    )


@pytest.mark.parametrize("script", SCRIPTS, ids=[path.stem for path in SCRIPTS])
def test_the_example_imports_only_the_standard_library_and_this_package(script: Path) -> None:
    """Nothing to install beyond the package, and no way to reach the network."""
    tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module, f"{script.name} imports relatively"
            modules.add(node.module.split(".")[0])
    assert "jamjet_guardrails" in modules, f"{script.name} does not use the package"
    stray = sorted(
        name
        for name in modules
        if name != "jamjet_guardrails"
        and (name not in sys.stdlib_module_names or name in _NETWORK_MODULES)
    )
    assert stray == [], f"{script.name} imports {stray}"
