#!/usr/bin/env python3
"""What a handed-off layer costs the engine when the helper gets no route: from a rocprofv3 kernel trace of the engine.

A layer the helper owns an expert in runs the hand-off ops on every step: the publish kernel, the scatter that follows it,
the inject-prepare kernel, the inject kernel and the consumption finish kernel. This reads one engine process's kernel trace
(`rocprofv3 --kernel-trace -f csv`, bigcherry.rocprof.wrap_command) and prints, for each of them, the median device
time and the median idle gap before it on its queue, so the sum is the per-layer cost the run paid and each part is
visible: kernel work against dispatch gap.

Use it on a run where the helper gets no calls (a helper budget that owns few experts), so every handed-off layer is an
empty one. Usage: handoff_layer_cost.py TRACE.csv (a rocprofv3 trace or the engine's aql-stamp file) [--agent AGENT_ID] [--json]
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PUBLISH = "mailbox_publish"
OPS = (("publish", PUBLISH), ("scatter", None), ("inject_prepare", "mailbox_inject_prepare"),
       ("inject", "mailbox_inject"), ("finish", "mailbox_add_finish"))


def load(path: Path, agent: str | None) -> dict[tuple[str, str], list[tuple[int, int, str]]]:
    """Dispatches by (agent, queue), each (start, end, name), in start order. Reads a rocprofv3 kernel trace, or the engine's
    own dispatch times (x-bigcherry.diagnostics.aql-stamp: pass,seq,queue,kernel,...,start_ns,end_ns), told apart by the header."""
    queues: dict[tuple[str, str], list[tuple[int, int, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if "Kind" in row:
                if row.get("Kind") != "KERNEL_DISPATCH" or (agent and row["Agent_Id"] != agent):
                    continue
                queues[(row["Agent_Id"], row["Queue_Id"])].append(
                    (int(row["Start_Timestamp"]), int(row["End_Timestamp"]), row["Kernel_Name"]))
            elif row.get("start_ns") and row.get("end_ns"):   # a stamp line without times is a dispatch that was not timed
                queues[("card0", row["queue"])].append((int(row["start_ns"]), int(row["end_ns"]), row["kernel"]))
    for rows in queues.values():
        rows.sort()
    return queues


def reduce(queues) -> dict[str, dict[str, float]]:
    """Per op: count, median duration and median gap before, in microseconds. The scatter is whatever kernel follows a
    publish on its queue; the other ops are matched by kernel name."""
    dur: dict[str, list[float]] = defaultdict(list)
    gap: dict[str, list[float]] = defaultdict(list)
    names: dict[str, set[str]] = defaultdict(set)
    for rows in queues.values():
        for i, (start, end, name) in enumerate(rows):
            op = None
            if PUBLISH in name:
                op = "publish"
            elif i and PUBLISH in rows[i - 1][2]:
                op = "scatter"
            else:
                for label, token in OPS:
                    if token and token in name and (label != "inject" or "inject_prepare" not in name):
                        op = label
                        break
            if op is None:
                continue
            dur[op].append((end - start) / 1000.0)
            gap[op].append(((start - rows[i - 1][1]) / 1000.0) if i else 0.0)
            names[op].add(name)
    out: dict[str, dict[str, float]] = {}
    for label, _ in OPS:
        if dur[label]:
            out[label] = {"n": len(dur[label]), "dur_us_p50": statistics.median(dur[label]),
                          "gap_before_us_p50": statistics.median(gap[label]), "kernel": sorted(names[label])[0]}
    out["layer_total"] = {"n": min((v["n"] for v in out.values()), default=0),
                          "us": sum(v["dur_us_p50"] + v["gap_before_us_p50"] for v in out.values())}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", type=Path)
    parser.add_argument("--agent", help="the engine card's Agent_Id (default: every agent in the trace)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    result = reduce(load(args.trace, args.agent))
    if "publish" not in result:
        print("handoff_layer_cost: no mailbox_publish dispatch in the trace (wrong process or agent?)", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, sort_keys=True))
        return 0
    print(f"{'op':16}{'n':>8}{'dur p50 us':>13}{'gap before p50 us':>20}  kernel")
    for label, _ in OPS:
        if label in result:
            r = result[label]
            print(f"{label:16}{r['n']:>8}{r['dur_us_p50']:>13.2f}{r['gap_before_us_p50']:>20.2f}  {r['kernel'][:60]}")
    print(f"{'per layer':16}{'':>8}{result['layer_total']['us']:>13.2f}   (duration + gap before, summed over the ops above)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
