#!/usr/bin/env python3
"""Run upstream block parity and launch-floor timing against a released plugin.

Run under the platform's GPU measurement lease, exposing exactly one gfx1100
card. --device-test names the upstream v2.11.0 spechub_device_test executable
built against the same composed source and SDK as the release.

The upstream executable supports RAD_SPECHUB_LIB_OVERRIDE for parity and
RAD_BENCH_LIB for timing. Each parity invocation selects exactly one case,
so a card-less skip cannot be hidden by another passing case.
"""
import argparse
import os
from pathlib import Path
import subprocess


PARITY = (
    "the_device_verify_row_agrees_with_the_host_row",
    "the_device_block_verify_agrees_with_the_host_row",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-test", required=True, type=Path)
    parser.add_argument("--home", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    executable = args.device_test.resolve(strict=True)
    home = args.home.resolve(strict=True)
    plugin = (home / "kernels/spechub_gfx11.so").resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    # Prevent ambient test filtering or benchmark overrides changing coverage.
    for key in tuple(env):
        if key.startswith(("RAD_BENCH_", "RAD_BLOCK_", "RAD_TRAV_")):
            env.pop(key)
    env.pop("RAD_TEST_FILTER", None)
    env.update(
        RADIANCE_HOME=str(home),
        RAD_TEST_STRICT="1",
        RAD_SPECHUB_LIB_OVERRIDE=str(plugin),
        RAD_BENCH_LIB=str(plugin),
    )

    def run(case, timing=False):
        case_env = dict(env)
        if timing:
            case_env["RAD_BLOCK_BENCH"] = "1"
        result = subprocess.run(
            [str(executable), case],
            env=case_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        (args.out / f"{case}.log").write_text(result.stdout)
        print(result.stdout, end="")
        if result.returncode:
            raise SystemExit(
                f"{case}: exit {result.returncode}; see {args.out}"
            )
        if timing and "BENCH live=" not in result.stdout:
            raise SystemExit("benchmark produced no measurements")

    for case in PARITY:
        run(case)
    run("block_verify_microbenchmark", timing=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
