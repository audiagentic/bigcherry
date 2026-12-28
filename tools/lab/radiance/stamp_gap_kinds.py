#!/usr/bin/env python3
"""ENG23 T1: split the idle gaps of stamped passes by what could remove them.

    stamp_gap_kinds.py STAMPS.csv [STAMPS.csv ...]

The input is what RADIANCE_AQL_STAMP=N writes. The engine's scripts/stampgaps.py gives a pass's wall, busy and idle
figures; this adds which gaps are which. A gap is a dispatch's start minus the latest end so far over all queues:

  between_plays  the first dispatch of a new play: a host operation lies between, so a queue may have run dry. The
                 only kind that queueing further ahead could remove.
  barrier        inside a play, before an ordered dispatch: it waited for the one before. Chained launches' subject.
  other          inside a play, not ordered: named by the dispatch it precedes.

A pass counts only when it has as many lines as its tape has records and every line has times; the rest are counted
as left out. Passes are grouped by tape length. Gaps between passes are not in the trace (one pass in N is stamped).
"""
import csv
import statistics
import sys
from collections import defaultdict

KINDS = ("between_plays", "barrier", "other")


def split_pass(rows):
    """(wall_ns, {kind: gap ns}, {(kind, kernel): gap ns}) of one pass's lines."""
    rows = sorted(rows, key=lambda r: (int(r["start_ns"]), int(r["seq"])))
    gaps = dict.fromkeys(KINDS, 0)
    named = defaultdict(int)
    end, play = None, None
    for r in rows:
        start = int(r["start_ns"])
        if end is not None and start > end:
            kind = "between_plays" if r["play"] != play else "barrier" if r["ordered"] == "1" else "other"
            gaps[kind] += start - end
            named[kind, r["kernel"]] += start - end
        end = int(r["end_ns"]) if end is None else max(end, int(r["end_ns"]))
        play = r["play"]
    return end - int(rows[0]["start_ns"]), gaps, named


def summarise(lines):
    """{records: {"passes", "left_out", "wall", "gaps": {kind: ns}, "named": [(kind, kernel, ns)]}}, medians a pass
    (the named gaps: mean a pass)."""
    passes = defaultdict(list)
    for r in lines:
        passes[r["pass"]].append(r)
    kinds = defaultdict(list)
    for rows in passes.values():
        kinds[int(rows[0]["records"])].append(rows)
    out = {}
    for records, group in kinds.items():
        whole = [rows for rows in group if len(rows) == records and all(r["start_ns"] and r["end_ns"] for r in rows)]
        entry = {"passes": len(whole), "left_out": len(group) - len(whole),
                 "most_lines": max(len(rows) for rows in group)}
        if whole:
            split = [split_pass(rows) for rows in whole]
            entry["wall"] = statistics.median(s[0] for s in split)
            entry["gaps"] = {k: statistics.median(s[1][k] for s in split) for k in KINDS}
            named = defaultdict(int)
            for s in split:
                for key, ns in s[2].items():
                    named[key] += ns
            entry["named"] = sorted(((k, n, ns / len(whole)) for (k, n), ns in named.items()), key=lambda x: -x[2])
        out[records] = entry
    return out


def main(paths):
    for path in paths:
        with open(path, newline="") as f:
            result = summarise(list(csv.DictReader(f)))
        for records, e in sorted(result.items(), key=lambda kv: -(kv[1]["passes"] + kv[1]["left_out"])):
            print(f"{path}: tape of {records} records, {e['passes']} passes, {e['left_out']} left out")
            if not e["passes"]:
                print(f"  no whole pass: the longest has {e['most_lines']} lines")
                continue
            print(f"  pass wall {e['wall'] / 1e6:.3f} ms")
            for k in KINDS:
                print(f"  {k:14s} {e['gaps'][k] / 1e6:8.3f} ms  {100 * e['gaps'][k] / e['wall']:5.1f} % of the wall")
            for kind, kernel, ns in e["named"][:12]:
                print(f"    {ns / 1e6:8.3f} ms  {kind:14s} before {kernel}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
