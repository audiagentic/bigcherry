"""Measure an already leased, otherwise idle Nano server at one draft depth."""

import argparse
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

if __package__:
    from .gate_e_load import REAL
else:
    from gate_e_load import REAL

COUNTERS = (
    "engine_steps_decode_total",
    "engine_steps_mixed_total",
    "engine_step_seconds_decode_total",
    "draft_tokens_total",
    "draft_accepted_total",
    "kv_cache_max_tokens",
)


HYBRID = ("draft_hybrid_lookup_total", "draft_hybrid_head_total", "draft_hybrid_unahead_total")


def metrics(base):
    with urllib.request.urlopen(base + "/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    result = {}
    for name in COUNTERS:
        (line,) = [line for line in lines if line.startswith(f"radiance:{name}{{")]
        result[name] = float(line.split()[-1])
    # Radiance omits the hybrid family until the first proposal.
    for name in HYBRID:
        values = [line for line in lines if line.startswith(f"radiance:{name}{{")]
        if len(values) > 1:
            raise ValueError(f"ambiguous counter {name}")
        result[name] = float(values[0].split()[-1]) if values else 0.0
    result["depths"] = verify_depths(lines)
    return result


def verify_depths(lines):
    """Radiance exposes these counters only with an adaptive draft window."""
    depths = {}
    for line in lines:
        if not line.startswith("radiance:draft_verify_depth_total{"):
            continue
        match = re.search(r'[{,]depth="([0-9]+)"[,}]', line)
        if not match:
            raise ValueError("missing verification depth")
        depth = int(match[1])
        value = float(line.split()[-1])
        if depth in depths or depth < 1 or value < 0 or not value.is_integer():
            raise ValueError("invalid or ambiguous verification depth counter")
        depths[depth] = int(value)
    return depths


def summarize(before, after, elapsed, replies):
    delta = {k: after[k] - before[k] for k in COUNTERS}
    steps = delta["engine_steps_decode_total"]
    mixed = delta["engine_steps_mixed_total"]
    proposed = delta["draft_tokens_total"]
    accepted = delta["draft_accepted_total"]
    if steps <= 0 or not 0 <= accepted <= proposed or mixed < 0:
        raise ValueError("invalid server counters")
    total = sum(replies)
    hybrid = {k: after.get(k, 0) - before.get(k, 0) for k in HYBRID}
    if min(hybrid.values()) < 0:
        raise ValueError("hybrid counters reset during measurement")
    start, end = before.get("depths", {}), after.get("depths", {})
    depths = {d: end.get(d, 0) - start.get(d, 0) for d in sorted(start.keys() | end.keys())}
    if any(n < 0 for n in depths.values()):
        raise ValueError("verification depth counters reset during measurement")
    verifies = sum(depths.values())
    return {
        **hybrid,
        "verify_depth_counts": depths,
        "mean_verify_depth": sum(d * n for d, n in depths.items()) / verifies if verifies else None,
        "output_tokens": total,
        "wall_tps": total / elapsed,
        "decode_ms_step": 1000 * delta["engine_step_seconds_decode_total"] / steps,
        "decode_steps": steps,
        "mixed_steps": mixed,
        "tokens_per_step": (total - len(replies)) / (steps + mixed),
        "proposed": proposed,
        "accepted": accepted,
        "acceptance": accepted / proposed if proposed else None,
        "cache_tokens": after["kv_cache_max_tokens"],
    }


def run(port, count, streams=(1, 4)):
    base = f"http://127.0.0.1:{port}"

    def request(index):
        body = {
            "model": "nemochonk",
            "messages": [{"role": "user", "content": REAL[index % 6]}],
            "temperature": temperature,
            "seed": 7123 + index,
            "max_tokens": count,
            "ignore_eos": True,
        }
        req = urllib.request.Request(
            base + "/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=90) as response:
            tokens = json.load(response)["usage"]["completion_tokens"]
        if tokens != count:
            raise ValueError(f"short response at prompt {index}")
        return tokens

    with ThreadPoolExecutor(max(streams)) as pool:
        for temperature in (0, 1):
            for clients in streams:
                before = metrics(base)
                start = time.monotonic()
                replies = []
                # Three complete waves at four or eight clients balance all six prompts.
                for first in range(0, 6 if clients == 1 else 3 * clients, clients):
                    replies.extend(pool.map(request, range(first, first + clients)))
                elapsed = time.monotonic() - start
                result = summarize(before, metrics(base), elapsed, replies)
                yield {"temperature": temperature, "clients": clients, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--streams", type=int, choices=(1, 4, 8), nargs="+", default=[1, 4])
    args = parser.parse_args()
    for row in run(args.port, args.tokens, args.streams):
        print(json.dumps(row, allow_nan=False), flush=True)
