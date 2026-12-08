"""Helper TRACE evidence from one engine session, shared by harvest and the lab report.

The engine assigns a single consumer rank to each layer (moe_remote_shm.h:
consumer_of(layer, world)). Group by (layer, enter), never by the raw device
clock alone: different consumer GPUs can report the same tick. The wait is
the maximum observed completion wait, not a sum across parallel helpers.
Single-helper groups are real observations too. Use trace_level=1 to avoid
sampling gaps; no TRACE record does not prove a zero-wait layer.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path


def pct(values, p):
    v = sorted(values)
    return v[min(len(v) - 1, int(p * len(v)))] if v else None


def read_steps(paths, small_rows: int = 8) -> list:
    groups = collections.defaultdict(dict)
    for path in paths:
        with open(path, errors="replace") as log:
            for line in log:
                if not line.startswith("TRACE,"):
                    continue
                f = line.strip().split(",")
                d = {f[i]: f[i + 1] for i in range(1, len(f) - 1, 2)}
                key = (int(d["layer"]), int(d["enter"]))
                lane = int(d["lane"])
                prior = groups[key].get(lane)
                if prior is not None and prior != d:
                    raise ValueError(f"conflicting TRACE records for layer/tick {key}, lane {lane}")
                groups[key][lane] = d
    steps = []
    for (layer, _enter), records in groups.items():
        ds = list(records.values())
        rows = int(ds[0]["rows"])
        if any(int(d["rows"]) != rows for d in ds):
            raise ValueError(f"inconsistent TRACE rows for layer {layer}, tick {_enter}")
        steps.append({
            "large": rows > small_rows, "rows": rows, "paired": len(ds) > 1,
            "layer": layer, "records": ds,
            "local_min": min(float(d["local_us"]) for d in ds),
            "local_max": max(float(d["local_us"]) for d in ds),
            "wait": max(float(d["wait_us"]) for d in ds),
            "helper_max": max(float(d["helper_gpu_us"]) for d in ds),
            "helper_min": min(float(d["helper_gpu_us"]) for d in ds),
            "wall_ns": max((int(d["wall_ns"]) for d in ds if "wall_ns" in d), default=None),
        })
    return steps


def _band_summary(steps, rounds):
    """Observed layer groups only; zero-route/unsampled layers have no denominator."""
    paired = [s for s in steps if s["paired"]]
    waits = [s["wait"] for s in steps]
    result = {
        "layer_steps": len(steps),
        "exposed_wait_us_p50": pct(waits, .5),
        "exposed_wait_us_p95": pct(waits, .95),
        "exposed_wait_us_sum_per_round": sum(waits) / rounds,
        "helper_gpu_us_p50": pct([s["helper_max"] for s in steps], .5),
        "publish_to_wait_us_p50": pct([s["local_max"] for s in steps], .5),
        "helper_imbalance_p50": pct([(s["helper_max"] - s["helper_min"]) / s["helper_max"]
                                     for s in paired if s["helper_max"] > 0], .5),
        "single_helper_share": (len(steps) - len(paired)) / len(steps) if steps else None,
    }
    # Keep helper-clock stage durations separate from engine-clock mailbox stamps.
    # Max within an observed group, rather than adding parallel helper durations.
    for field in ("act_us", "gemm_us", "write_us", "publish_us",
                  "wait_bookkeeping_us", "finish_us", "combine_engine_wait_us"):
        values = []
        for s in steps:
            if field in ("act_us", "gemm_us", "write_us"):
                valid = [float(d[field]) for d in s["records"]
                         if field in d and float(d.get("act_us", 0)) > 0]
            else:
                valid = [float(d[field]) for d in s["records"]
                         if field in d and d.get("mailbox_stamp_ok") == "1"]
            if valid:
                values.append(max(valid))
        result[field + "_p50"] = pct(values, .5)
        result[field + "_samples"] = len(values)
    return result


def window_summary(steps, rounds, slack_ns: int = 300_000_000) -> dict:
    """One attribution per observed group; actual round windows precede slack."""
    out: dict = {}
    for r in rounds:
        out.setdefault(r["streams"], {"steps": [], "rounds": 0})["rounds"] += 1
    for s in steps:
        stamp = s["wall_ns"]
        if stamp is None:
            continue
        actual = [r for r in rounds if r["wall_start_ns"] <= stamp <= r["wall_end_ns"]]
        candidates = actual or [r for r in rounds
                                if r["wall_end_ns"] < stamp <= r["wall_end_ns"] + slack_ns]
        if candidates:
            r = max(candidates, key=lambda r: r["wall_start_ns"])
            out[r["streams"]]["steps"].append(s)
    result = {}
    for n, acc in sorted(out.items()):
        st = acc["steps"]
        small = [s for s in st if not s["large"]]
        large = [s for s in st if s["large"]]
        result[str(n)] = {
            "rounds": acc["rounds"],
            "rows_p50": pct([s["rows"] for s in st], .5),
            "rows_p95": pct([s["rows"] for s in st], .95),
            "rows_max": max((s["rows"] for s in st), default=0),
            "small_lane_share": len(small) / len(st) if st else None,
            **_band_summary(st, acc["rounds"]),
            "small_rows": _band_summary(small, acc["rounds"]),
            "large_rows": _band_summary(large, acc["rounds"]),
        }
    return result


def summarise_cell(cell_dir: Path, small_rows: int = 8) -> dict | None:
    """Windowed helper evidence of one cell, or None if the trace is unavailable."""
    record = cell_dir / "stream-bench.json"
    logs = sorted(cell_dir.glob("helper*.log"))
    if not record.is_file() or not logs:
        return None
    steps = read_steps(logs, small_rows)
    if not steps or not any(s["wall_ns"] is not None for s in steps):
        return None
    return window_summary(steps, json.loads(record.read_text(encoding="utf-8"))["rounds"])
