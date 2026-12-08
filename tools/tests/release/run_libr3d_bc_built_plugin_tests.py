"""The lane's libr3d-bc component test: a preflight, then the listed test modules, and a failure if ANY test skipped.

CTest runs this (engines/radiance/components/libr3d-bc/CMakeLists.txt) with BC_REQUIRE_BUILT=1. A missing built plugin,
reference libr4d.so, pinned source tree or host compiler is a failure here, never a skip, and so is every skipped test:
the gate must run in full or fail, it cannot go quiet.

Usage: python -m tools.tests.release.run_libr3d_bc_built_plugin_tests MODULE...   (module names under tools.tests.release)
"""
import os
import shutil
import sys
import unittest
from pathlib import Path


def preflight(env=os.environ):
    """The reasons the gate cannot run in full; empty when it can."""
    missing = []
    if env.get("BC_REQUIRE_BUILT") != "1":
        missing.append("BC_REQUIRE_BUILT=1 is not set")
    for key, what in (("BC_LIBR3D_BC_SO", "the built libr3d-bc.so"), ("BC_REFERENCE_SO", "the built reference libr4d.so")):
        path = env.get(key)
        if not path or not Path(path).is_file():
            missing.append(f"{key} is not a file ({what}): {path!r}")
    build = env.get("BC_LIBR3D_BC_BUILD")
    if not build or not Path(build).is_dir():
        missing.append(f"BC_LIBR3D_BC_BUILD is not a directory: {build!r}")
    src = env.get("BC_RADIANCE_SRC")
    if not src or not (Path(src) / "libr4d").is_dir():
        missing.append(f"BC_RADIANCE_SRC is not the pinned radiance source tree (no libr4d/): {src!r}")
    cxx = env.get("BC_HOST_CXX")
    if not cxx or not (Path(cxx).is_file() or shutil.which(cxx)):
        missing.append(f"BC_HOST_CXX is not a compiler: {cxx!r}")
    return missing


def main(modules, env=os.environ):
    missing = preflight(env)
    if missing:
        print("libr3d-bc built-plugin tests cannot run in full:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 2
    suite = unittest.defaultTestLoader.loadTestsFromNames([f"tools.tests.release.{m}" for m in modules])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.skipped:
        print("a gate that skips is not a gate; skipped:\n  " + "\n  ".join(f"{t.id()}: {why}" for t, why in result.skipped),
              file=sys.stderr)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
