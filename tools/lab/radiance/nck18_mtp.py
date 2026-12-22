"""Measure an already leased, otherwise idle Nano server at one draft depth."""

import argparse
import json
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


def metrics(base):
    with urllib.request.urlopen(base + "/metrics", timeout=10) as response:
        lines = response.read().decode().splitlines()
    result = {}
    for name in COUNTERS:
        (line,) = [line for line in lines if line.startswith(f"radiance:{name}{{")]
        result[name] = float(line.split()[-1])
    return result


def summarize(before, after, elapsed, replies):
    delta = {k: after[k] - before[k] for k in COUNTERS}
    steps = delta["engine_steps_decode_total"]
    mixed = delta["engine_steps_mixed_total"]
    proposed = delta["draft_tokens_total"]
    accepted = delta["draft_accepted_total"]
    if steps <= 0 or not 0 <= accepted <= proposed or mixed < 0:
        raise ValueError("invalid server counters")
    total = sum(replies)
    return {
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


def run(port, count):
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

    with ThreadPoolExecutor(4) as pool:
        for temperature in (0, 1):
            for clients in (1, 4):
                before = metrics(base)
                start = time.monotonic()
                replies = []
                # Three complete waves of four give each prompt two appearances.
                for first in range(0, 6 if clients == 1 else 12, clients):
                    replies.extend(pool.map(request, range(first, first + clients)))
                elapsed = time.monotonic() - start
                result = summarize(before, metrics(base), elapsed, replies)
                yield {"temperature": temperature, "clients": clients, **result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    for row in run(args.port, args.tokens):
        print(json.dumps(row, allow_nan=False), flush=True)
