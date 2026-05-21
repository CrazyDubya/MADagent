"""Test runner bootstrap.

`pytest` auto-loads third-party plugins via entry points. Some installed
dependencies (e.g., langsmith) register plugins that can significantly slow
startup or hang in certain environments.

Setting `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` prevents auto-loading and keeps our
test suite deterministic. We still explicitly enable the plugins we need (e.g.,
`pytest_asyncio`) via configuration/CLI.
"""

from __future__ import annotations

import os
import sys


def _maybe_disable_pytest_plugin_autoload() -> None:
    if "pytest" not in " ".join(sys.argv):
        return
    os.environ.setdefault("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")


_maybe_disable_pytest_plugin_autoload()

