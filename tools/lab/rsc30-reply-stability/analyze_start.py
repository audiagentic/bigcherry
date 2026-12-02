#!/usr/bin/env python3
"""analyze_start.py RUN KIND SERIES: one full-driver start against stockp-1 pass A (replies and cached counts); appends a row to SERIES.jsonl:
deviating turns per pass, pass and request index of the first deviation, seconds from that pass's first request to it."""
import json, sys
run, kind, series = sys.argv[1:4]
D = os.environ["RUNS"].rstrip("/") + "/"
def load(r): return [json.loads(l) for l in open(D + r + "/replies.jsonl")]
ref = {(x["convo"], x["turn"]): x for x in load("stockp-1") if x["phase"] == "A"}
rows = load(run); out = {"run": run, "kind": kind, "turns": {}, "first": None, "not_comparable": 0}
for p in "AB":
    t = 0.0; dev = []
    for x in [r for r in rows if r["phase"] == p]:
        r = ref[(x["convo"], x["turn"])]; t += x["wall_s"]
        if x["cached"] != r["cached"]: out["not_comparable"] += 1; continue
        if x["reply"] != r["reply"]:
            dev.append((x["convo"], x["turn"]))
            if out["first"] is None: out["first"] = {"pass": p, "convo": x["convo"], "turn": x["turn"], "seconds": round(t, 1)}
    out["turns"][p] = len(dev)
out["deviates"] = sum(out["turns"].values()) > 0
open(D + series + ".jsonl", "a").write(json.dumps(out) + "\n")
print(run, kind, "deviating turns A/B", out["turns"], "first", out["first"], "not comparable", out["not_comparable"])
