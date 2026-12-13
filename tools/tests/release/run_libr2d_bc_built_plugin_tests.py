"""The lane's libr2d-bc component test: a preflight, then the listed test modules, and a failure if ANY test skipped.

CTest runs this (engines/radiance/components/libr2d-bc/CMakeLists.txt) with BC_REQUIRE_BUILT=1. A missing built plugin is a failure here, never a skip,
and so is every skipped test.

Usage: python -m tools.tests.release.run_libr2d_bc_built_plugin_tests MODULE...   (module names under tools.tests.release)
"""
import os
import sys
import unittest
from pathlib import Path


def preflight(env=os.environ):
    missing = []
    if env.get("BC_REQUIRE_BUILT") != "1":
        missing.append("BC_REQUIRE_BUILT=1 is not set")
    path = env.get("BC_LIBR2D_BC_SO")
    if not path or not Path(path).is_file():
        missing.append(f"BC_LIBR2D_BC_SO is not a file (the built libr2d-bc.so): {path!r}")
    return missing


def main(modules, env=os.environ):
    missing = preflight(env)
    if missing:
        print("libr2d-bc built-plugin tests cannot run in full:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2
    suite = unittest.defaultTestLoader.loadTestsFromNames([f"tools.tests.release.{m}" for m in modules])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.skipped:
        print("a gate that skips is not a gate; skipped:\n  " + "\n  ".join(f"{t.id()}: {why}" for t, why in result.skipped), file=sys.stderr)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
