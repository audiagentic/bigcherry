"""Build and run the serving tests that read the layouts, with no engine build and no card (RSC52).

A layout change starts no engine build, so the tests that take their configuration from layouts/radiance (the CTest label
``layouts`` of components/serving) run here instead. The component needs only the engine's headers, which come from a
checkout of the pinned source; no kernel and no engine object is compiled.

    python3 -m bigcherry.release.layout_tests --engine NAME --source TREE --build DIR

TREE is the pinned source, checked out. ROCM_PATH names the SDK.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from ..core import paths
from ..patch import compose_check

COMPONENT = "components/serving"   # under engines/NAME
TARGET = LABEL = "layouts"


def commands(engine: str, source: Path, build: Path, clang: Path, rocm: Path,
             package: Path) -> list[list[str]]:
    """Configure, build and run, in that order."""
    return [
        ["cmake", "-G", "Ninja", "-S", str(paths.REPO_ROOT / "engines" / engine / COMPONENT), "-B", str(build), "-DBUILD_TESTING=ON",
         f"-DRADIANCE_SRC={source}", f"-Dradiance_DIR={package}", f"-DCMAKE_HIP_COMPILER={clang}",
         f"-DCMAKE_PREFIX_PATH={rocm}"],
        ["cmake", "--build", str(build), "--target", f"bc_{TARGET}_tests"],
        ["ctest", "--test-dir", str(build), "-L", f"^{LABEL}$", "--no-tests=error", "--output-on-failure",
         "-j", str(os.cpu_count() or 1)],
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    args = parser.parse_args(argv)
    source, build = args.source.resolve(), args.build.resolve()
    if not (source / "abi/rad_abi.h").is_file():
        parser.error(f"--source {source} is not a checkout of the engine source")
    clang = compose_check.compiler(args.engine)
    if clang is None:
        parser.error("no ROCm clang++ found (set ROCM_PATH)")
    rocm = compose_check.rocm_root(clang)
    shutil.rmtree(build / "package", ignore_errors=True)
    package = compose_check.source_package(source, build / "package", rocm, "gfx1100")
    env = {**os.environ, "ROCM_PATH": str(rocm), "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"}
    for command in commands(args.engine, source, build / "serving", clang, rocm, package):
        done = subprocess.run(command, env=env)
        if done.returncode != 0:
            print(f"layout-tests: FAIL: {' '.join(command[:2])} exit {done.returncode}", file=sys.stderr)
            return 1
    print("layout-tests: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
