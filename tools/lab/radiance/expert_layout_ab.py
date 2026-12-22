#!/usr/bin/env python3
"""A/B of two libr3d-bc plugins on a real container's expert GEMM cases (rad-kbench -m): checks both sides agree, then times them ABBA.

  expert_layout_ab.py --home RELEASE_HOME --model CONTAINER --kbench BIN --ref-plugin A.so --cand-plugin B.so --out DIR [--kernels A:B:...]
                      [--op moe_gemm_q] [--rounds 2]

Why not bc_plugin_ab.py: its cases come from a recorded fixture, and no recording reaches the Qwen4 IQ8R int8 expert row; with -m the cases
are the container's own, in the layout each resolved kernel asked for (so a changed layout hook is exercised end to end: the loader converts
the container's planes and the kernel reads the converted form). Both sides get the same home (a release home's libraries) and the same
kernel list; only libr3d-bc.so differs. Holds a card: run under the lease of the card to measure (the lease's visible-device variable applies).

  correctness  one full run each side; the per-case verdict and rel_l2 (against the reference library) must be identical strings.
  timing       --timing-only runs, A B B A per round; the per-case device time of each side is the median over its runs; ratio = candidate / reference.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

DEFAULT_KERNELS = "libr4d-bc:libr3d-bc:libgeneric_gfx11:libgeneric:libr3d:libr3moe:libref"   # the shipped list order of the Qwen4 IQ8R layout


def make_home(release_home: Path, plugin: Path, dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for entry in release_home.iterdir():
        if entry.name != "kernels":
            (dest / entry.name).symlink_to(entry)
    (dest / "kernels").mkdir()
    for lib in (release_home / "kernels").iterdir():
        (dest / "kernels" / lib.name).symlink_to(plugin if lib.name == "libr3d-bc.so" else lib)
    return dest


def table_rows(text: str, heading: str):
    block = text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]
    for line in block.splitlines():
        if line.startswith("| `"):
            yield [c.strip().strip("`") for c in line.strip().strip("|").split("|")]


def correctness(report: Path, op: str):
    rows = {}
    for r in table_rows(report.read_text(encoding="utf-8"), "Correctness"):
        if r[0] == op:
            rows[(r[1], r[4])] = (r[6], r[7], r[8])   # n, verdict, rel_l2
    return rows


def timing(report: Path, op: str):
    return {(r[1], r[3]): float(r[4]) for r in table_rows(report.read_text(encoding="utf-8"), "Speed") if r[0] == op}


def kbench(args, home: Path, report: Path, extra: list[str]):
    cmd = [str(args.kbench), "-m", str(args.model), "--home", str(home), "--kernels", args.kernels, "--op", args.op, "--report", str(report),
           "--cache-dir", str(report.parent.resolve() / "kbench-cache"), *extra]
    env = {**os.environ, "RADIANCE_HOME": str(home)}
    done = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    report.with_suffix(".log").write_text(done.stdout, encoding="utf-8")
    if not report.is_file():
        sys.exit(f"{report.name}: no report (exit {done.returncode}); see {report.with_suffix('.log')}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--home", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--kbench", type=Path, required=True)
    ap.add_argument("--ref-plugin", type=Path, required=True)
    ap.add_argument("--cand-plugin", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kernels", default=DEFAULT_KERNELS)
    ap.add_argument("--op", default="moe_gemm_q")
    ap.add_argument("--rounds", type=int, default=2)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    homes = {"ref": make_home(args.home, args.ref_plugin.resolve(), args.out / "home-ref"),
             "cand": make_home(args.home, args.cand_plugin.resolve(), args.out / "home-cand")}
    for side in ("ref", "cand"):
        kbench(args, homes[side], args.out / f"correct-{side}.md", [])
    a, b = correctness(args.out / "correct-ref.md", args.op), correctness(args.out / "correct-cand.md", args.op)
    differ = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    print(f"correctness: {len(a)} reference case(s), {len(b)} candidate case(s), {len(differ)} differing")
    for k in differ:
        print("  DIFF", k, a.get(k), b.get(k))
    times = {"ref": [], "cand": []}
    order = ["ref", "cand", "cand", "ref"] * args.rounds
    for i, side in enumerate(order):
        rep = args.out / f"time-{i}-{side}.md"
        kbench(args, homes[side], rep, ["--timing-only", "--bench-warm-ms", "1500"])
        times[side].append(timing(rep, args.op))
    keys = sorted(set().union(*[set(t) for runs in times.values() for t in runs]))
    rows = []
    for k in keys:
        med = {s: statistics.median([t[k] for t in times[s] if k in t]) if any(k in t for t in times[s]) else None for s in times}
        rows.append({"kernel": k[0], "geometry": k[1], "ref_us": med["ref"], "cand_us": med["cand"],
                     "ratio": med["cand"] / med["ref"] if med["ref"] and med["cand"] else None})
    (args.out / "result.json").write_text(json.dumps({"differing": [list(k) for k in differ], "timing": rows}, indent=1), encoding="utf-8")
    for r in rows:
        print(f"{r['ref_us']:9.1f} -> {r['cand_us']:9.1f} us  x{r['ratio']:.3f}  {re.sub(r' (group|a_order|dtype|N_odd|K_odd|a_group)=\\S+', '', r['geometry'])}" if r["ratio"] else r)
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
