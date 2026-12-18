#!/usr/bin/env python3
"""Split the engine's wait for its helpers from the helpers' own service time (card-free reducer).

Input: the helper logs of one lane trace run (`experiment.diagnostics.lanes.trace_level=N`, see
engines/radiance/components/moe-remote/ENG05_MAILBOX_TRACE.md), one file per helper, in helper order.
Each helper prints a `TRACE,key,value,...` line per traced request. The engine writes the same wait-entry tick
(`enter`, its own clock) into every request of one layer step, so the lines of the helpers that served that step
are paired on it. With one helper every traced step counts and the spread is zero.

Per request (all microseconds):
  total      = local_us + wait_us   engine publish until the engine saw this helper's done word
  helper     = helper_gpu_us        the helper's own start to done (the helper's clock)
  round trip = total - helper       pickup + notification, an upper bound: local_us also holds engine work
                                    between the publish and the wait
Per step: the slowest and fastest helper by `total`, and their spread. The helper that is slowest most often,
and how much of the engine's wait_us the spread explains, tell whether the wait is the round trip or the slowest
of the helpers.

usage: helper_trace_split.py LOG [LOG ...] [--json]
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FIELDS = ("layer", "local_us", "wait_us", "helper_gpu_us", "enter")


def parse_trace(line: str) -> dict[str, float] | None:
    if not line.startswith("TRACE,"):
        return None
    parts = line.rstrip("\n").split(",")[1:]
    if len(parts) % 2:
        return None
    kv = dict(zip(parts[0::2], parts[1::2]))
    try:
        row = {k: float(kv[k]) for k in FIELDS}
    except (KeyError, ValueError):
        return None
    return row if row["enter"] else None


def read_helper(path: Path) -> list[dict[str, float]]:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        r = parse_trace(line)
        if r:
            rows.append(r)
    return rows


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))]


def summarise(logs: list[list[dict[str, float]]]) -> dict:
    steps: dict[float, dict[int, dict[str, float]]] = defaultdict(dict)
    for h, rows in enumerate(logs):
        for r in rows:
            steps[r["enter"]][h] = r
    per_helper = {h: {"total": [], "helper": [], "round_trip": [], "slowest": 0} for h in range(len(logs))}
    waits: list[float] = []
    spreads: list[float] = []
    explained: list[float] = []
    layers: dict[int, list[float]] = defaultdict(list)
    paired = 0
    for group in steps.values():
        if len(group) < min(2, len(logs)):   # several helpers: only steps at least two served; one: every step
            continue
        paired += 1
        totals = {h: r["local_us"] + r["wait_us"] for h, r in group.items()}
        for h, r in group.items():
            per_helper[h]["total"].append(totals[h])
            per_helper[h]["helper"].append(r["helper_gpu_us"])
            per_helper[h]["round_trip"].append(totals[h] - r["helper_gpu_us"])
        slow = max(totals, key=totals.get)
        per_helper[slow]["slowest"] += 1
        spread = totals[slow] - min(totals.values())
        wait = max(r["wait_us"] for r in group.values())
        waits.append(wait)
        spreads.append(spread)
        explained.append(min(1.0, spread / wait) if wait > 0 else 0.0)
        layers[int(next(iter(group.values()))["layer"])].append(wait)
    out = {
        "steps": len(steps),
        "paired_steps": paired,
        "engine_wait_us": {"p50": pct(waits, .5), "p95": pct(waits, .95)},
        "helper_spread_us": {"p50": pct(spreads, .5), "p95": pct(spreads, .95)},
        "spread_share_of_wait_p50": pct(explained, .5),
        "helpers": {},
        "layers": {str(k): round(statistics.median(v), 2) for k, v in sorted(layers.items())},
    }
    for h, d in per_helper.items():
        out["helpers"][str(h)] = {
            "requests": len(d["total"]),
            "total_us_p50": pct(d["total"], .5),
            "helper_gpu_us_p50": pct(d["helper"], .5),
            "round_trip_us_p50": pct(d["round_trip"], .5),
            "slowest_share": (d["slowest"] / paired) if paired else 0.0,
        }
    return out


def render(s: dict) -> str:
    lines = [
        f"steps {s['steps']}, paired across helpers {s['paired_steps']}",
        f"engine wait_us (slowest helper)  p50 {s['engine_wait_us']['p50']:.1f}  p95 {s['engine_wait_us']['p95']:.1f}",
        f"spread slowest-fastest helper    p50 {s['helper_spread_us']['p50']:.1f}  p95 {s['helper_spread_us']['p95']:.1f}"
        f"  (p50 share of wait {s['spread_share_of_wait_p50']:.0%})",
        "helper  requests  total_p50  helper_gpu_p50  round_trip_p50  slowest",
    ]
    for h, d in s["helpers"].items():
        lines.append(f"{h:>6}  {d['requests']:>8}  {d['total_us_p50']:>9.1f}  {d['helper_gpu_us_p50']:>14.1f}"
                     f"  {d['round_trip_us_p50']:>14.1f}  {d['slowest_share']:>6.0%}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    as_json = "--json" in argv
    paths = [Path(a) for a in argv if not a.startswith("--")]
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    logs = [read_helper(p) for p in paths]
    if not any(logs):
        print("helper_trace_split: no TRACE lines in the logs", file=sys.stderr)
        return 1
    s = summarise(logs)
    print(json.dumps(s, indent=2) if as_json else render(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
