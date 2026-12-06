#!/usr/bin/env python3
"""Compare two rad-kbench reports of the same cases, one library each: device time per geometry and per row-count band.

  kbench_compare.py REF.md CAND.md --op gemm_nt_q [--json OUT]

Reads each report's Speed table (`| op | kernel | library | geometry | device us | ...`), pairs rows by geometry, and prints the
candidate/reference ratio per geometry, the sums and the geometric mean by band of M (1, 2-16, 17-64, 65 and up). Ratios
below 1 mean the candidate is faster. Exit 1 when the reports share no geometry.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

BANDS = ((1, 1), (2, 16), (17, 64), (65, 1 << 30))


def speed_rows(path: Path, op: str) -> dict[str, tuple[str, float]]:
    """geometry -> (kernel, device microseconds) for the op's timed rows."""
    rows = {}
    for line in path.read_text().splitlines():
        cells = [c.strip().strip("`") for c in line.split("|")]
        if len(cells) > 6 and cells[1] == op and "M=" in cells[4]:
            try:
                rows[cells[4]] = (cells[2], float(cells[5]))
            except ValueError:
                pass
    return rows


def rows_of(geometry: str) -> int:
    return int(re.search(r"\bM=(\d+)", geometry).group(1))


def compare(ref: dict, cand: dict) -> dict:
    common = sorted(set(ref) & set(cand), key=rows_of)
    out = {"common": len(common), "only_ref": len(set(ref) - set(cand)), "only_cand": len(set(cand) - set(ref)), "points": [], "bands": []}
    for g in common:
        out["points"].append({"geometry": g, "ref_kernel": ref[g][0], "cand_kernel": cand[g][0], "ref_us": ref[g][1],
                              "cand_us": cand[g][1], "ratio": round(cand[g][1] / ref[g][1], 4)})
    for lo, hi in BANDS:
        sel = [p for p in out["points"] if lo <= rows_of(p["geometry"]) <= hi]
        if sel:
            out["bands"].append({"rows": [lo, hi if hi < 1 << 30 else None], "n": len(sel),
                                 "ref_us": round(sum(p["ref_us"] for p in sel), 1), "cand_us": round(sum(p["cand_us"] for p in sel), 1),
                                 "geomean": round(math.exp(sum(math.log(p["ratio"]) for p in sel) / len(sel)), 4)})
    return out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ref", type=Path)
    p.add_argument("cand", type=Path)
    p.add_argument("--op", required=True)
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)
    result = compare(speed_rows(args.ref, args.op), speed_rows(args.cand, args.op))
    for pt in result["points"]:
        print(f"{pt['geometry']:<56} {pt['ref_us']:9.1f} {pt['cand_us']:9.1f}  {pt['ratio']:.3f}  {pt['ref_kernel']} -> {pt['cand_kernel']}")
    for b in result["bands"]:
        hi = b["rows"][1] if b["rows"][1] else "up"
        print(f"M {b['rows'][0]}-{hi}: n={b['n']} ref {b['ref_us']} us cand {b['cand_us']} us geomean {b['geomean']}")
    print(f"common {result['common']}, only reference {result['only_ref']}, only candidate {result['only_cand']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    return 0 if result["common"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
