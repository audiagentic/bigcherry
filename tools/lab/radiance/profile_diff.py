#!/usr/bin/env python3
"""Per-rank top ops of a profile-ops window: the difference of two cumulative dumps in an engine log (RUM34).

  profile_diff.py ENGINE_LOG [--top 2] [--band REGEX]

`--profile-ops` makes the engine print, every N steps and at stop, one cumulative per-op table per rank. The first table of each
rank is the start of the window and the last its end; the difference is what the window did. Per rank this prints the ranked
ops (calls, total ms, mean wait us) summed over layers by op and geometry, and the total of ops matching --band (default: the
GEMM ops), so the ranks can be compared.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

HEAD = re.compile(r"^per-op timing, rank (\d+)\.")
ROW = re.compile(r"^\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+(dev|host)\s+(\S+)\s+([\d.]+)\s+(\S+)\s+(.*?)\s+#\d+\s+\S*$")


def tables(text: str) -> dict[int, list[dict]]:
    """rank -> the cumulative tables in log order; each is {(op, geometry): (calls, ms, wait_ms)}."""
    out: dict[int, list[dict]] = defaultdict(list)
    rank, table = None, None
    for line in text.splitlines():
        h = HEAD.match(line)
        if h:
            rank, table = int(h.group(1)), defaultdict(lambda: [0, 0.0, 0.0])
            out[rank].append(table)
            continue
        if table is None:
            continue
        if line.strip().startswith("total"):
            rank, table = None, None
            continue
        m = ROW.match(line)
        if m:
            calls, total, _, _, _, wait_us, op, geometry = m.groups()
            cell = table[(op, geometry)]
            cell[0] += int(calls)
            cell[1] += float(total)
            cell[2] += float(wait_us) * int(calls) / 1000.0
    return out


def window(first: dict, last: dict) -> dict:
    keys = set(first) | set(last)
    return {k: tuple(b - a for a, b in zip(first.get(k, (0, 0.0, 0.0)), last.get(k, (0, 0.0, 0.0)))) for k in keys}


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", type=Path)
    p.add_argument("--top", type=int, default=2)
    p.add_argument("--band", default=r"^gemm")
    args = p.parse_args(argv)
    ranks = tables(args.log.read_text(errors="replace"))
    if not ranks or any(len(t) < 2 for t in ranks.values()):
        print("need two dumps per rank in the log", file=sys.stderr)
        return 1
    band_total = {}
    for rank in sorted(ranks):
        win = window(ranks[rank][0], ranks[rank][-1])
        total = sum(v[1] for v in win.values())
        band = sum(v[1] for k, v in win.items() if re.search(args.band, k[0]))
        band_total[rank] = band
        print(f"\nrank {rank}: window total {total:.1f} ms, ops matching {args.band!r} {band:.1f} ms")
        print("  calls   total ms   wait us/call  op / geometry")
        for k, v in sorted(win.items(), key=lambda kv: -kv[1][1])[: args.top]:
            wait = v[2] * 1000.0 / v[0] if v[0] else 0.0
            print(f"  {v[0]:>6} {v[1]:>10.1f} {wait:>13.1f}  {k[0]} {k[1]}")
    best = min((t for t in band_total.values() if t > 0), default=0)
    for rank, t in sorted(band_total.items()):
        print(f"rank {rank}: band total {t:.1f} ms ({t / best:.2f}x the lowest)" if best else f"rank {rank}: no band ops")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
