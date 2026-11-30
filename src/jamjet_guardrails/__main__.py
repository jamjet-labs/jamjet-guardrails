"""``python -m jamjet_guardrails``: the ``jamjet-guardrails`` command by another name.

The console script is installed into a directory that is not always on
``PATH``. This runs the same ``main`` with the interpreter the package is
installed for, so a program can start the command without looking for it.
"""

from __future__ import annotations

import sys

from jamjet_guardrails.eval.cli import main

# `sys.exit(main())`, not `main()`: the exit code is what the command reports.
if __name__ == "__main__":
    sys.exit(main())
