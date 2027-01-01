"""Summarize the locked trace without exporting virtual addresses."""
import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path


def summarize(lines):
    counts = defaultdict(Counter)
    tables = {}
    for line in lines:
        if "HYWATCH " not in line:
            continue
        if "HYWATCH rank=" not in line:
            raise ValueError("monitor rejected a dispatch")
        fields = dict(re.findall(r"(\w+)=(\w+)", line))
        rank, op, width, routes, live, covered = (
            int(fields[k]) for k in ("rank", "op", "width", "routes", "live", "covered")
        )
        if (rank not in (1, 2) or width not in (1536, 3072) or not 128 < routes <= 16384
                or routes % 16 or covered != routes or not 0 <= live <= routes):
            raise ValueError("invalid tile coverage")
        addr = int(fields["table"], 16)
        serial = int(fields["allocation"])
        key = (rank, op)
        if not addr or not serial or tables.setdefault(key, (addr, serial)) != (addr, serial):
            raise ValueError("weight table moved or untracked")
        c = counts[rank, width]
        c.update(calls=1, slots=routes, live=live, full=int(routes == live))
        for k in ("moved", "stale", "changed", "unknown", "outside"):
            c[k] += int(fields[k])
        if c["stale"] or c["changed"]:
            raise ValueError("device table mismatch")
    if set(counts) != {(r, w) for r in (1, 2) for w in (1536, 3072)}:
        raise ValueError("need both widths on both observed ranks")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    with parser.parse_args().log.open(errors="replace") as f:
        summary = summarize(f)
    keys = ["calls", "slots", "live", "full", "moved", "stale", "changed", "unknown", "outside"]
    print("rank", "width", *keys, sep="\t")
    for (r, w), row in sorted(summary.items()):
        print(r, w, *(row[k] for k in keys), sep="\t")
