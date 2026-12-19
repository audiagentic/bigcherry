"""The ``bigcherry`` command line.

One command per stage of taking a new llama.cpp release into production:

    pull -> audit -> apply -> generate -> build
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, cast


def main(argv: list[str] | None = None) -> int:
    """Delegate package entrypoint; route durable control-plane domains."""
    effective = list(sys.argv[1:] if argv is None else argv)
    cli_main = cast(Any, importlib.import_module("bigcherry.cli.main").main)
    return int(cli_main(effective))


if __name__ == "__main__":
    raise SystemExit(main())
