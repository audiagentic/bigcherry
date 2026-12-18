#!/usr/bin/env python3
"""The engine's hand-off kernels from its dispatch stamps (x-bigcherry.diagnostics.aql-stamp on the engine process), per kernel.

    aql_engine_wait.py A.csv [B.csv ...]  [--match mailbox]

For every kernel whose name contains --match (default `mailbox`), over the stamped passes: count, median device time (for the kernel
that waits for a helper, this is the engine's wait), median idle gap before it on its queue, and per pass the sum of those kernels' times.
Two files side by side show whether the engine waits longer for one helper lane than the other on equal footing.
"""
import argparse
import csv
import statistics as st
from collections import defaultdict


def load(path, match):
    passes = defaultdict(list)
    for r in csv.DictReader(open(path, newline="")):
        if r.get("start_ns") and r.get("end_ns"):
            passes[(r["pass"], r["play"], r["queue"])].append((int(r["start_ns"]), int(r["end_ns"]), r["kernel"]))
    dur, gap, per_pass, span = defaultdict(list), defaultdict(list), [], []
    for ds in passes.values():
        ds.sort()
        tot = 0.0
        for i, (s, e, k) in enumerate(ds):
            if match in k:
                name = k[:60]
                dur[name].append((e - s) / 1000)
                if i:
                    gap[name].append((s - ds[i - 1][1]) / 1000)
                tot += (e - s) / 1000
        per_pass.append(tot)
        span.append((ds[-1][1] - ds[0][0]) / 1000)
    return dur, gap, per_pass, span, len(passes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--match", default="mailbox")
    a = ap.parse_args()
    for f in a.files:
        dur, gap, per_pass, span, n = load(f, a.match)
        print(f"== {f}: {n} stamped queue-passes; span p50 {st.median(span):.0f} us; sum of '{a.match}' kernels per pass p50 {st.median(per_pass):.0f} us")
        for k in sorted(dur, key=lambda k: -sum(dur[k])):
            g = f"{st.median(gap[k]):7.1f}" if gap[k] else "      -"
            print(f"  n={len(dur[k]):5d} dur p50 {st.median(dur[k]):8.1f} us  gap-before p50 {g} us  {k}")


if __name__ == "__main__":
    main()
