"""SDK client proxies: ``Guard.openai(client)`` and ``Guard.anthropic(client)``.

Nothing here imports an SDK, an HTTP client or ``asyncio``. A client is read by
duck typing when it is wrapped, so importing this package costs nothing where
neither SDK is installed, and the core package keeps ``dependencies = []``.

``_proxy`` holds what both proxies share: the attribute tree that refuses every
path it does not guard, binding a call to the SDK's own signature, the request
going in through ``Guard.messages`` and the reply coming out through one walk.
``_openai`` and ``_anthropic`` say which fields each API carries.

The versions below are the SDK releases the two pinned CI jobs install and run
``tests/test_integrations.py`` against; ``tests/test_integrations.py`` fails if
``.github/workflows/ci.yml`` pins anything else.
"""

from __future__ import annotations

#: The ``openai`` release ``Guard.openai`` is verified against in CI.
OPENAI_VERSION = "3.60.0"
#: The ``anthropic`` release ``Guard.anthropic`` is verified against in CI.
ANTHROPIC_VERSION = "2.14.0"

__all__ = ["ANTHROPIC_VERSION", "OPENAI_VERSION"]
