"""NCK02 TP1 smoke against a running leased server. Emit JSONL metrics without response text.

Use the four Gate E prompts for a short wall-clock sample, then deterministic cold token
requests. Use --lengths 8192 262144 only with the sparse pitch experiment.
The caller owns the exclusive lease, server, config selection and evidence.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from gate_e_load import REAL


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("--lengths", type=int, nargs="+", default=[8192, 32768])
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    def request(route, **fields):
        body = dict(model="nemochonk", temperature=0, **fields)
        req = urllib.request.Request(
            base + "/v1/" + route,
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        before = time.monotonic()
        with urllib.request.urlopen(req, timeout=3600) as response:
            data = json.load(response)
        return data, time.monotonic() - before

    def metrics():
        with urllib.request.urlopen(base + "/metrics", timeout=10) as response:
            lines = response.read().decode().splitlines()
        return tuple(
            sum(float(line.split()[-1]) for line in lines if line.startswith(prefix))
            for prefix in (
                "radiance:engine_step_seconds_decode_total",
                "radiance:engine_steps_decode_total",
            )
        )

    def chat(i):
        data, seconds = request(
            "chat/completions",
            messages=[{"role": "user", "content": REAL[i]}],
            max_tokens=256,
            ignore_eos=True,
        )
        count = data["usage"]["completion_tokens"]
        if count != 256:
            raise RuntimeError(f"short request {i}, got {count} tokens")
        return count, round(seconds, 3)

    with ThreadPoolExecutor(4) as pool:
        for clients in (1, 4):
            seconds, steps = metrics()
            start = time.monotonic()
            replies = list(pool.map(chat, range(clients)))
            elapsed = time.monotonic() - start
            end_seconds, end_steps = metrics()
            delta = end_steps - steps
            print(
                json.dumps(
                    {
                        "clients": clients,
                        "replies": replies,
                        "wall_tps": round(sum(x[0] for x in replies) / elapsed, 2),
                        "decode_ms_step": round(
                            1000 * (end_seconds - seconds) / delta, 3
                        )
                        if delta
                        else None,
                    }
                ),
                flush=True,
            )

    for n in args.lengths:
        if not 256 <= n <= 1048576:
            parser.error("length outside Nano context")
        tokens = [501 + n // 256] + [1000 + (j * 317 + n) % 30000 for j in range(n - 3)]
        data, seconds = request("completions", prompt=tokens, max_tokens=1)
        usage = data["usage"]
        if usage["prompt_tokens"] != len(tokens) or usage["completion_tokens"] != 1:
            raise RuntimeError(f"unexpected token accounting {usage}")
        if usage.get("prompt_tokens_details", {}).get("cached_tokens"):
            raise RuntimeError("cold prompt reused cached tokens")
        print(
            json.dumps({"target": n, "usage": usage, "first_s": round(seconds, 3)}),
            flush=True,
        )


if __name__ == "__main__":
    main()
