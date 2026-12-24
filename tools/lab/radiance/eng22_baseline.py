"""Capture one ENG22 arm on an isolated server. Run with PYTHONPATH=tools.

Use the same seed list, token cap and prompt order on each launch of ABBA.
The two /stats snapshots bracket a completed workload. Profile draft and
verify separately on an instrumented launch, matched by the stream times.
"""

import argparse
import concurrent.futures
import json
import math
import statistics
import threading
from time import sleep
import urllib.request
from pathlib import Path

from bigcherry.bench.stream_bench import one_stream

PROMPTS = {
    "pattern": "Print the exact phrase 'blue red green' 250 times, one copy per line.",
    "creative": "Invent 40 bizarre inventions for an underwater city. Give each a unique "
                "name, a mechanism and an unexpected failure. Avoid repeating any wording.",
}


def snapshot(url):
    # SSE completion can precede Scheduler::publish. Idle snapshots are
    # throttled to 20 ms in 2.12. Allow five intervals outside stream timing.
    sleep(0.1)
    with urllib.request.urlopen(url.rstrip("/") + "/stats", timeout=15) as response:
        stats = json.load(response)
    if stats["running"] or stats["waiting"] or stats["preempted"]:
        counts = {k: stats[k] for k in ("running", "waiting", "preempted")}
        raise ValueError(f"server has outstanding requests at a round boundary: {counts}")
    return stats


def counters(before, after, clients):
    if before["started_at"] != after["started_at"]:
        raise ValueError("server restarted during round")
    fields = ("steps_decode", "steps_mixed", "step_ns_decode", "rows_unspec", "total_requests")
    delta = {key: after[key] - before[key] for key in fields}
    if min(delta.values()) < 0 or delta["total_requests"] != clients:
        raise ValueError("counter reset or unexpected request count")
    if not delta["steps_decode"] or not delta["step_ns_decode"]:
        raise ValueError("no timed pure decode steps")
    previous = before["draft_positions"]
    current = after["draft_positions"]
    if len(previous) > len(current):
        raise ValueError("draft history reset")
    positions = []
    for i, end in enumerate(current):
        start = previous[i] if i < len(previous) else {"reached": 0, "accepted": 0}
        reached = end["reached"] - start["reached"]
        accepted = end["accepted"] - start["accepted"]
        if not 0 <= accepted <= reached or (i and reached > positions[-1]["accepted"]):
            raise ValueError("inconsistent draft counts")
        positions.append(dict(reached=reached, accepted=accepted))
    steps = delta["steps_decode"]
    return {
        **delta, "started_at": after["started_at"], "positions": positions, "max_num_seqs": after["max_num_seqs"],
        "decode_ms_per_step": delta["step_ns_decode"] / steps / 1e6,
        "accepted_per_generation_step": sum(p["accepted"] for p in positions)
                                        / (steps + delta["steps_mixed"]),
    }


def truncated_yield(positions, depth):
    """Expected tokens per proposing sequence for a fixed chain shortened to depth."""
    if depth < 0 or depth > len(positions):
        raise ValueError("depth outside observations")
    survival = total = 1.0
    for pos in positions[:depth]:
        if not pos["reached"]:
            raise ValueError("unobserved conditional acceptance")
        survival *= pos["accepted"] / pos["reached"]
        total += survival
    return total


def screen(positions, costs, width, control_depth):
    """Rank truncations of a fixed depth at one settled width.

    costs maps depth to repeated measured ms/step on this same layout and
    width. These projections omit prefill and tail drain. A positive result
    warrants an ABBA run, never a config change on its own.
    """
    if width < 1 or control_depth not in costs or len(costs[control_depth]) < 2:
        raise ValueError("need a positive width and repeated control timings")
    if any(p["reached"] for p in positions[control_depth:]):
        raise ValueError("observed drafts beyond control depth")
    rates = {}
    for depth, timings in costs.items():
        if depth > control_depth or not timings or any(
                not math.isfinite(ms) or ms <= 0 for ms in timings):
            raise ValueError("expected truncation and measured positive step costs")
        expected = truncated_yield(positions, depth)
        rates[depth] = [1000 * width * expected / ms for ms in timings]
    control = rates[control_depth]
    spread = max(control) - min(control)
    baseline = statistics.median(control)
    return {k: dict(projected_tps=statistics.median(v), control_spread=spread,
                    above_spread=statistics.median(v) > baseline + spread)
            for k, v in rates.items()}


def measure(url, model, clients, kind, seed, temperature, tokens, draft_metrics=False):
    barrier = threading.Barrier(clients, timeout=15)

    def submit(i):
        prompt = f"Task {seed}-{clients}-{i}. " + PROMPTS[kind]
        barrier.wait()
        return one_stream(url, model, i, prompt, tokens, temperature, 180, seed + i)

    before = snapshot(url)
    if before["max_num_seqs"] < clients:
        raise ValueError(f"only {before['max_num_seqs']} slots for {clients} clients")
    if before["model"] != model:
        raise ValueError("server model differs from benchmark request")
    if draft_metrics:
        from lab.radiance import nck18_mtp
        start_metrics = nck18_mtp.metrics(url.rstrip("/"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as pool:
        streams = list(pool.map(submit, range(clients)))
    for result in streams:
        if not result.ok or result.usage_source != "server":
            raise ValueError(f"stream {result.stream} failed: {result.error}")
    stats = counters(before, snapshot(url), clients)
    elapsed = max(r.t_end for r in streams) - min(r.t_start for r in streams)
    if draft_metrics:
        # Verified widths belong to the adaptive window. The confidence
        # controller reports its decisions separately in the engine log.
        evidence = nck18_mtp.summarize(start_metrics, nck18_mtp.metrics(url.rstrip("/")),
                                       elapsed, [s.tokens for s in streams])
        stats["draft_metrics"] = evidence
    keys = ("stream", "tokens", "prompt_tokens", "start_wall_ns", "first_wall_ns",
            "end_wall_ns", "text_sha256", "finish_reason", "gaps_ms")
    return {
        **stats, "clients": clients, "kind": kind, "seed": seed, "temperature": temperature,
        "model": model, "max_tokens": tokens, "wall_s": elapsed,
        "tokens_per_s": sum(r.tokens for r in streams) / elapsed,
        "streams": [{k: getattr(r, k) for k in keys} for r in streams],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 41, 101])
    parser.add_argument("--draft-metrics", action="store_true",
                        help="capture per-round verification depth and hybrid proposal counters")
    args = parser.parse_args()
    cases = [(0, 0)] + [(0.8, s) for s in args.seeds]
    with args.output.open("x") as out:
        for clients in (4, 1, 8):
            for kind in PROMPTS:
                for temperature, seed in cases:
                    row = measure(args.url, args.model, clients, kind, seed, temperature, args.tokens, args.draft_metrics)
                    print(json.dumps(dict(row, arm=args.arm), allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
