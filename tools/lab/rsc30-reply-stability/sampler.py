#!/usr/bin/env python3
"""sampler.py OUT.jsonl [INTERVAL_S]: read-only amd-smi sampler (board watts, gfx clock, temperatures per gpu) until SIGTERM.
On exit writes OUT.summary.json: per gpu mean/peak watts, mean/peak gfx clock, peak temperatures. Never writes any control."""
import json, signal, subprocess, sys, time
out, every = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
stop = False
def bye(*_):
    global stop; stop = True
signal.signal(signal.SIGTERM, bye); signal.signal(signal.SIGINT, bye)
def val(x):
    return x.get("value") if isinstance(x, dict) else None
rows = []
with open(out, "w") as f:
    while not stop:
        t = time.time()
        try:
            d = json.loads(subprocess.run(["amd-smi", "metric", "--json", "-g", "all", "--power", "--clock", "--temperature"],
                                          capture_output=True, text=True, timeout=10).stdout)["gpu_data"]
        except Exception as e:
            d = []
        for g in d:
            row = {"t": round(t, 2), "gpu": g.get("gpu"), "watts": val(g.get("power", {}).get("socket_power")),
                   "gfx_mhz": val(g.get("clock", {}).get("gfx_0", {}).get("clk")),
                   "temps_c": {k: val(v) for k, v in g.get("temperature", {}).items() if isinstance(v, dict)}}
            rows.append(row); f.write(json.dumps(row) + "\n")
        f.flush(); time.sleep(max(0, every - (time.time() - t)))
summ = {}
for g in sorted({r["gpu"] for r in rows}):
    rs = [r for r in rows if r["gpu"] == g]
    w = [r["watts"] for r in rs if isinstance(r["watts"], (int, float))]; c = [r["gfx_mhz"] for r in rs if isinstance(r["gfx_mhz"], (int, float))]
    tp = {}
    for r in rs:
        for k, v in r["temps_c"].items():
            if isinstance(v, (int, float)): tp[k] = max(tp.get(k, v), v)
    summ[str(g)] = {"samples": len(rs), "watts_mean": round(sum(w) / len(w), 1) if w else None, "watts_peak": max(w) if w else None,
                    "gfx_mhz_mean": round(sum(c) / len(c)) if c else None, "gfx_mhz_peak": max(c) if c else None, "temp_peak_c": tp}
open(out.replace(".jsonl", "") + ".summary.json", "w").write(json.dumps(summ, indent=1))
