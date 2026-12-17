#!/usr/bin/env python3
"""Summarise RADIANCE_AQL_STAMP csv files: per kernel, the median device time and the median gap to the dispatch before it.

    aql_stamp_summary.py FILE.csv [FILE.csv ...]

Each row is one dispatch of a stamped pass on card 0 of its process (start_ns, end_ns from the command processor). The report,
per file: kernels in dispatch order within a pass (pass, seq), their median duration in us, the median gap from the previous
dispatch's end to this dispatch's start, whether the dispatch was ordered or chained, and the pass's total span.
"""
import csv
import statistics as st
import sys
from collections import defaultdict


def main(paths):
    for path in paths:
        rows = list(csv.DictReader(open(path, newline="")))
        passes = defaultdict(list)
        for r in rows:
            passes[(r["pass"], r["play"])].append(r)
        per = defaultdict(lambda: {"dur": [], "gap": [], "ordered": set(), "chained": set()})
        spans, shapes = [], defaultdict(int)
        for ds in passes.values():
            ds.sort(key=lambda r: int(r["seq"]))
            shapes[tuple(r["kernel"] for r in ds)] += 1
            prev_end = None
            for i, r in enumerate(ds):
                s, e = int(r["start_ns"]), int(r["end_ns"])
                key = (i, r["kernel"])
                per[key]["dur"].append((e - s) / 1000)
                if prev_end is not None:
                    per[key]["gap"].append((s - prev_end) / 1000)
                per[key]["ordered"].add(r["ordered"])
                per[key]["chained"].add(r["chained"])
                prev_end = e
            spans.append((int(ds[-1]["end_ns"]) - int(ds[0]["start_ns"])) / 1000)
        print(f"== {path}: {len(rows)} dispatches in {len(passes)} stamped passes; pass span p50 {st.median(spans):.1f} us" if spans else f"== {path}: no rows")
        for (i, k), v in sorted(per.items()):
            gap = f"{st.median(v['gap']):7.1f}" if v["gap"] else "      -"
            print(f"  {i:2d} {k[:70]:70s} dur p50 {st.median(v['dur']):7.1f} us  gap-before p50 {gap} us  ordered={','.join(sorted(v['ordered']))} chained={','.join(sorted(v['chained']))}")
        print(f"  pass shapes: {len(shapes)} distinct (most common {max(shapes.values())} of {len(passes)})")


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))
