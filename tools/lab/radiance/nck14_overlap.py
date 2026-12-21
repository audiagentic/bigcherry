"""Measure simultaneous int8 GEMM and two-shot all-reduce from rocprofv3 kernel traces.

Use a single process, one agent per TP rank. The intervals are dispatch
durations, including stalls, so overlap does not imply a wall-time gain.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if start < 0 or end < start:
            raise ValueError("invalid kernel interval")
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def duration(intervals):
    return sum(end - start for start, end in union(intervals))


def measure(rows):
    agents = defaultdict(lambda: ([], []))
    for row in rows:
        if row.get("Kind", "KERNEL_DISPATCH") != "KERNEL_DISPATCH":
            continue
        name = row["Kernel_Name"]
        compute, reduce = agents[row["Agent_Id"]]
        if "gemm_i8a8" in name:
            events = compute
        elif "ar_twoshot" in name:
            events = reduce
        else:
            continue
        events.append(
            (int(row["Start_Timestamp"]), int(row["End_Timestamp"]), row["Queue_Id"])
        )
    results = {}
    for agent, (compute, reduce) in agents.items():
        if not compute and not reduce:
            continue
        if not compute or not reduce:
            raise ValueError(f"incomplete dispatch trace on {agent}")
        ar = sorted(reduce)
        overlaps = []
        cursor = 0
        for start, end, queue in sorted(compute):
            while cursor < len(ar) and ar[cursor][1] <= start:
                cursor += 1
            for j in range(cursor, len(ar)):
                lo, hi, other = ar[j]
                if lo >= end:
                    break
                if queue != other and hi > start:
                    overlaps.append((max(start, lo), min(end, hi)))
        results[agent] = {
            "gemm_ms": duration(x[:2] for x in compute) / 1e6,
            "reduce_ms": duration(x[:2] for x in ar) / 1e6,
            "concurrent_ms": duration(overlaps) / 1e6,
            "concurrent_intervals": len(union(overlaps)),
            "queues": sorted({x[2] for x in compute + reduce}),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    with args.csv.open(newline="") as f:
        data = measure(csv.DictReader(f))
    if len(data) != 3:
        raise SystemExit("expected three active TP agents")
    print(json.dumps(data, indent=2))
