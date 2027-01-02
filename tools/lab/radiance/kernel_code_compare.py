#!/usr/bin/env python3
"""Compare the GPU code of two builds of a kernel library (lab entry point).

    kernel_code_compare.py OLD.so[,OLD2.so...] NEW.so[,NEW2.so...] [--sdk DIR] [--drop-card gfx1030]

The reader is production code, bigcherry.engine_adapters.radiance_kernel_code; this keeps the lab's script and imports."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bigcherry.engine_adapters.radiance_kernel_code import (  # noqa: E402, F401
    changed_symbols, code_objects, load, main, run, same_code, symbols)

if __name__ == "__main__":
    sys.exit(main())
