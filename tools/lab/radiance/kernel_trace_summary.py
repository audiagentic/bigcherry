#!/usr/bin/env python3
"""Per-kernel summary of a rocprofv3 kernel trace: count, median device time, median idle gap before it on its queue, launch geometry.

    kernel_trace_summary.py TRACE_kernel_trace.csv [--top 25] [--match SUBSTRING]

For the helper's private lane under rocprofv3 (tools/lab/radiance/fn-profile.sh --max-tokens 300, one trace per helper): the lane's GEMV, quant and
reduce kernels with grid, workgroup, LDS, scratch and registers, to set against the native pass's dispatch stamps (aql_stamp_summary.py).
"""
import argparse
import csv
import statistics as st
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--match", default="")
    a = ap.parse_args()
    queues = defaultdict(list)
    for r in csv.DictReader(open(a.trace, newline="")):
        if r.get("Kind", "KERNEL_DISPATCH") != "KERNEL_DISPATCH":
            continue
        queues[(r["Agent_Id"], r["Queue_Id"])].append(r)
    dur, gap, geo = defaultdict(list), defaultdict(list), {}
    for rows in queues.values():
        rows.sort(key=lambda r: int(r["Start_Timestamp"]))
        prev_end = None
        for r in rows:
            name = r["Kernel_Name"]
            s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            dur[name].append((e - s) / 1000)
            if prev_end is not None:
                gap[name].append((s - prev_end) / 1000)
            prev_end = e
            geo.setdefault(name, "grid %sx%sx%s wg %sx%sx%s lds %s scratch %s vgpr %s sgpr %s" % (
                r.get("Grid_Size_X", "?"), r.get("Grid_Size_Y", "?"), r.get("Grid_Size_Z", "?"),
                r.get("Workgroup_Size_X", "?"), r.get("Workgroup_Size_Y", "?"), r.get("Workgroup_Size_Z", "?"),
                r.get("LDS_Block_Size", "?"), r.get("Scratch_Size", "?"), r.get("VGPR_Count", "?"), r.get("SGPR_Count", "?")))
    names = [n for n in dur if a.match in n]
    for n in sorted(names, key=lambda n: -sum(dur[n]))[: a.top]:
        g = f"{st.median(gap[n]):6.1f}" if gap[n] else "     -"
        print(f"n={len(dur[n]):6d} dur p50 {st.median(dur[n]):8.1f} us  gap p50 {g} us  {geo[n]}\n     {n[:150]}")


if __name__ == "__main__":
    main()
