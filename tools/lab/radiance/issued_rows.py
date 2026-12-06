#!/usr/bin/env python3
"""Which kernels a profiled run launched, and whether the ones it was supposed to launch did.

Equal output bytes do not show that a new kernel row ran: a row that hands a launch back to the row beneath it gives
the same bytes. Run the command under `rocprofv3 --kernel-trace`, then check the trace here:

    issued_rows.py TRACE_CSV --expect lane_moe_rows_w4 --forbid 'lane_moe_gemv'

Prints one line per kernel (launches, total microseconds). Exit 1 when an --expect pattern matched no launch or a
--forbid pattern matched one; exit 2 when the trace has no launches at all.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bigcherry.profiling.rocprof import parse_kernel_trace  # noqa: E402


def check(trace: Path, expect: list[str], forbid: list[str]) -> tuple[list[str], list[str]]:
    """The report lines and the failures for one trace."""
    stats = parse_kernel_trace(trace)
    report = [f"{k.calls:8d} launches {k.total_us:12.1f} us  {k.name}" for k in stats]
    failures = []
    for pattern in expect:
        if not any(re.search(pattern, k.name) for k in stats):
            failures.append(f"expected kernel did not run: {pattern}")
    for pattern in forbid:
        hit = [k for k in stats if re.search(pattern, k.name)]
        if hit:
            failures.append(f"forbidden kernel ran: {pattern} ({', '.join(k.name for k in hit)})")
    return report if stats else [], failures if stats else ["the trace holds no kernel launch"]


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", type=Path, help="rocprofv3 *_kernel_trace.csv")
    parser.add_argument("--expect", action="append", default=[], metavar="REGEX", help="a kernel name that must have launched")
    parser.add_argument("--forbid", action="append", default=[], metavar="REGEX", help="a kernel name that must not have launched")
    args = parser.parse_args(argv)
    report, failures = check(args.trace, args.expect, args.forbid)
    print("\n".join(report))
    for line in failures:
        print(f"issued_rows: {line}", file=sys.stderr)
    return 0 if not failures else 2 if not report else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
