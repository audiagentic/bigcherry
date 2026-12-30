"""Report Qwen4 timings from tools/lab/hy41/profile_report.py TSVs."""
import csv
from collections import defaultdict
from pathlib import Path
import sys

COLLECTIVES = {"all_reduce", "ar_hc_write", "ar_gather_hc_write"}


def summarize(path):
    times = defaultdict(lambda: defaultdict(float))
    steps = defaultdict(int)
    with path.open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["capacity"] or row["site"] != "dev":
                raise ValueError("expected Qwen4 device-only TP profile")
            rank, op = row["rank"], row["operator"]
            calls = int(row["calls"])
            if op == "hc_enter":
                steps[rank] += calls
            bucket = times[rank]
            bucket["ops"] += float(row["total_ms"])
            bucket["idle"] += calls * float(row["idle_before_us"]) / 1000
            if op in COLLECTIVES:
                bucket["collectives"] += float(row["total_ms"])
            if op == "moe_gemm_q":
                bucket["experts"] += float(row["total_ms"])
    if not times or len(set(steps.values())) != 1:
        raise ValueError("missing or mismatched rank profiles")
    for rank, values in sorted(times.items()):
        n = steps[rank]
        if not n or not values["experts"] or not values["collectives"]:
            raise ValueError("incomplete profile")
        yield (path.stem, rank, n, *(round(values[key]/n, 3) for key in
                                    ("ops", "idle", "collectives", "experts")))


if __name__ == "__main__":
    out = csv.writer(sys.stdout, dialect="excel-tab", lineterminator="\n")
    out.writerow(("arm", "rank", "steps", "device_ms", "lane_idle_ms",
                  "collective_ops_ms", "expert_gemm_ms"))
    for name in sys.argv[1:]:
        out.writerows(summarize(Path(name)))
