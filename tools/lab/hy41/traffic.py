"""Per-request Hy4.1 rank counters from two loopback /stats snapshots.

Use a single client group on an otherwise idle engine. All-reduce bytes count logical
payload. Stream bytes estimate nonresident expert demand, not PCIe counters.
"""
import argparse
import csv
import json
import sys
from pathlib import Path
from urllib.request import urlopen

COUNTERS = (
    "routed", "routed_resident", "stream_bytes", "promotions", "demotions",
    "h2d_bytes", "d2h_bytes", "prefetch_bytes", "staged_bytes", "ar_calls", "ar_bytes",
)


def snapshot(port, path):
    with urlopen(f"http://127.0.0.1:{port}/stats", timeout=10) as reply:
        path.write_bytes(reply.read())


def delta(before, after):
    a, b = before["link"], after["link"]
    if not (a["world"] == b["world"] == len(a["ranks"]) == len(b["ranks"]) == 3):
        raise ValueError("expected three ranks in both snapshots")
    rows = []
    for rank, (start, end) in enumerate(zip(a["ranks"], b["ranks"])):
        if start["units"] != end["units"]:
            raise ValueError(f"rank {rank} changed expert allocation")
        d = {key: end[key] - start[key] for key in COUNTERS}
        if min(d.values()) < 0 or d["routed_resident"] > d["routed"]:
            raise ValueError(f"inconsistent or reset rank {rank} counters")
        pct = 100 * d["routed_resident"] / d["routed"] if d["routed"] else None
        rows.append(dict(rank=rank, vram_start=start["units_vram"], vram_end=end["units_vram"],
                         hit_pct=round(pct, 2) if pct is not None else "", **d))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", nargs="+", type=Path, help="NAME.before with matching NAME.after")
    args = parser.parse_args()
    writer = None
    for path in args.before:
        if path.suffix != ".before":
            parser.error("expected NAME.before")
        rows = delta(json.loads(path.read_text()), json.loads(path.with_suffix(".after").read_text()))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, ["request", *rows[0]], delimiter="\t", lineterminator="\n")
            writer.writeheader()
        writer.writerows(dict(request=path.stem, **row) for row in rows)


if __name__ == "__main__":
    main()
