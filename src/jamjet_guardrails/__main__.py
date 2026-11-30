"""``python -m jamjet_guardrails``: the ``jamjet-guardrails`` command by another name.

The console script is installed into a directory that is not always on
``PATH``. This runs the same ``main`` with the interpreter the package is
installed for, so a program can start the command without looking for it.

One difference from the script: for ``-m`` Python puts the current directory
first on the import path, so a file there named like a module this package
imports is imported in its place. In a directory you do not trust, such as a
repository you are about to ``scan``, run the script, or ``python -P -m
jamjet_guardrails`` on Python 3.11 or later.
"""

from __future__ import annotations

import sys

from jamjet_guardrails.eval.cli import main

# `sys.exit(main())`, not `main()`: the exit code is what the command reports.
if __name__ == "__main__":
    sys.exit(main())
