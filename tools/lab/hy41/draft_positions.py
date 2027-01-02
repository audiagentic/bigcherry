"""Report conditional acceptance and realised prefix yield from Hy4.1 /stats."""
import argparse
import csv
import json
import sys
from pathlib import Path

from draft_report import group, workloads


def delta(before, after, depth):
    """Each accepted prefix can reach the next position at most once."""
    a, b = before["draft_positions"], after["draft_positions"]
    if (before["started_at"] != after["started_at"] or not 1 <= depth <= 7
            or not len(a) <= len(b) <= depth):
        raise ValueError("engine restart or mismatched depth")
    rows = []
    for i in range(depth):
        def diff(key):
            return (b[i][key] if i < len(b) else 0) - (a[i][key] if i < len(a) else 0)
        reached, hit = diff("reached"), diff("accepted")
        if not 0 <= hit <= reached or (rows and reached > rows[-1][1]):
            raise ValueError("invalid position counters")
        rows.append((reached, hit))
    return rows


def trials(folder):
    for n in (1, 4, 8):
        first = 10 if n == 1 else 0
        info = group(folder, n, first_single_trial=10)
        yield f"free{n}", [folder / f"free{n}-{i}" for i in range(first, first + 3)], info[6]
    for _, task, _, _, accepted, *_ in workloads(folder):
        yield task, [folder / f"{task}-{i}" for i in range(3)], accepted


def profile(folder, depth):
    start = None
    for task, files, accepted in trials(folder):
        counts = []
        for base in files:
            before, after = (json.loads(base.with_suffix(ext).read_text()) for ext in (".before", ".after"))
            if start is None:
                start = before["started_at"]
            if before["started_at"] != start:
                raise ValueError("mixed starts")
            counts.append(delta(before, after, depth))
        root = sum(c[0][0] for c in counts)
        total = sum(hit for c in counts for _, hit in c)
        for i in range(depth):
            reached = sum(c[i][0] for c in counts)
            hit = sum(c[i][1] for c in counts)
            # Response usage and /stats can straddle a final callback. Report
            # the discrepancy explicitly, never reassign hits to positions.
            yield dict(task=task, position=i + 1, reached=reached, accepted=hit,
                       conditional_pct=round(100 * hit / reached, 2) if reached else "",
                       prefix_pct=round(100 * hit / root, 2) if root else "",
                       stats_minus_usage=total - accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("depth", type=int, choices=range(1, 8))
    args = parser.parse_args()
    rows = list(profile(args.folder, args.depth))
    writer = csv.DictWriter(sys.stdout, list(rows[0]), delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
