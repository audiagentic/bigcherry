"""Group a Radiance timing dump by rank, lane capacity, operator and weight."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import re
import sys


def profile(path, steady=False):
    first = {}
    rank = capacity = None
    stats = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for line in path.open(errors="replace"):
        if m := re.match(r"HY01 helper rows (\d+) requests", line):
            capacity = int(m[1])
        if m := re.match(r"per-op timing, rank (\d+)", line):
            rank = int(m[1])
            # Engine tables are cumulative. A helper destructor reports each
            # lane once, so retain those even for equal lane capacities.
            if capacity is None:
                for key in list(stats):
                    if key[0] == rank:
                        first.setdefault(key, stats.pop(key))
            continue
        fields = line.split()
        if rank is None or len(fields) < 8 or fields[3] not in ("dev", "host"):
            continue
        if not fields[0].isdigit() or " #" not in line:
            continue
        name = fields[6]
        weight = re.sub(r"blk\.\d+\.", "", fields[-1])
        if name == "moe_gemm_q":
            weight = "gate_up" if "a_order=token" in line else "down"
        group = stats[rank, capacity, fields[3], name, weight]
        calls, ms = int(fields[0]), float(fields[1])
        group[0] += calls
        group[1] += ms
        group[2] += float(fields[5]) * calls
        group[3] = max(group[3], float(fields[2]))
    if steady:
        if not first:
            raise ValueError("Need at least two engine timing dumps")
        for key, group in list(stats.items()):
            if key in first:
                for i in range(3):
                    group[i] -= first[key][i]
            if not group[0]:
                del stats[key]
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--steady", action="store_true", help="subtract the first cumulative engine table")
    args = parser.parse_args()
    out = csv.writer(sys.stdout, dialect="excel-tab", lineterminator="\n")
    out.writerow(("log", "rank", "capacity", "site", "operator", "weight", "calls",
                  "total_ms", "mean_us", "idle_before_us", "peak_cumulative_group_mean_us"))
    for path in args.logs:
        data = profile(path, args.steady)
        if not data:
            raise SystemExit(f"No profile in {path.name}")
        for key, (calls, ms, gap, peak) in sorted(data.items(), key=lambda s: -s[1][1]):
            out.writerow((path.name, *key, calls, round(ms, 3), round(1000 * ms / calls, 3),
                          round(gap / calls, 3), peak))


if __name__ == "__main__":
    main()
