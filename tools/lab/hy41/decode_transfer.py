"""Bracket a decode-only interval inside one synchronized writing group."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from free_clients import generate
from traffic import delta, snapshot


def interval(a, b, clients):
    if (b["steps_prefill"] != a["steps_prefill"] or b["steps_mixed"] != a["steps_mixed"]
            or a["running"] != clients or b["running"] != clients):
        raise ValueError("sample crossed a client or prompt boundary")
    steps = b["steps_decode"] - a["steps_decode"]
    if steps < 8:
        raise ValueError("short decode interval")
    return steps, delta(a, b)


def measure(out, port, clients):
    base = out / f"decode{clients}"
    gate = Barrier(clients + 1)
    with ThreadPoolExecutor(max_workers=clients) as pool:
        jobs = [pool.submit(generate, port, clients, 9, i, gate, prefill=False) for i in range(clients)]
        gate.wait(timeout=30)
        start = None
        while not any(job.done() for job in jobs):
            time.sleep(0.12)
            path = base.with_suffix(".poll")
            snapshot(port, path)
            stats = json.loads(path.read_text())
            if stats["running"] != clients:
                start = None
                continue
            if start is None or any(stats[k] != start[k] for k in ("steps_mixed", "steps_prefill")):
                start = stats
                continue
            if stats["steps_decode"] - start["steps_decode"] >= 32:
                steps, ranks = interval(start, stats, clients)
                base.with_suffix(".before").write_text(json.dumps(start))
                path.replace(base.with_suffix(".after"))
                print("decode", clients, steps, [r["stream_bytes"] for r in ranks], flush=True)
                break
        for job in jobs:
            job.result()
    if not base.with_suffix(".after").exists():
        raise ValueError("no stable decode interval")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--port", type=int, default=18417)
    args = cli.parse_args()
    for n in (1, 4, 8):
        measure(args.out, args.port, n)
