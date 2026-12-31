"""Compare unconstrained Hy4.1 writing at equal concurrency on an isolated engine."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from capacity import post
from traffic import snapshot

TOPICS = (
    "a community garden", "a bicycle workshop", "a town library",
    "a coastal walking track", "a children's museum", "an outdoor market",
    "a community theatre", "a neighbourhood cafe",
)


def generate(port, clients, trial, index, barrier):
    prompt = (
        f"Project {clients * 100 + trial * 10 + index}. "
        f"Write an extensive numbered list of 100 ways to improve {TOPICS[index]}. "
        "Give a full sentence with specific implementation details for each item."
    )
    body = {
        "model": "hy41",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    barrier.wait(timeout=30)
    with post(body, port=port) as reply:
        data = json.load(reply)
    t, u = data["timings"], data["usage"]
    text = data["choices"][0]["message"]["content"]
    if not text or u["prompt_tokens_details"]["cached_tokens"] or u["completion_tokens"] != 128:
        raise ValueError((prompt, u))
    return {
        "prompt": u["prompt_tokens"], "output": u["completion_tokens"],
        "digest": hashlib.sha256(text.encode()).hexdigest(),
        "ttft": t["ttft_ms"], "rate": t["predicted_per_second"],
        "accepted": t.get("draft_n_accepted", 0), "proposed": t.get("draft_n", 0),
    }


def sample(out, port, clients, trial):
    base = out / f"free{clients}-{trial}"
    gate = Barrier(clients + 1)
    snapshot(port, base.with_suffix(".before"))
    with ThreadPoolExecutor(max_workers=clients) as pool:
        jobs = [pool.submit(generate, port, clients, trial, i, gate) for i in range(clients)]
        start = time.monotonic()
        gate.wait(timeout=30)
        rows = [job.result() for job in jobs]
        wall = time.monotonic() - start
    snapshot(port, base.with_suffix(".after"))
    result = {
        "clients": clients, "trial": trial, "rows": rows, "wall": wall,
        "total_tps": clients * 128 / wall,
    }
    with (out / f"free{clients}-{trial}.json").open("x") as f:
        json.dump(result, f)
    print("free", clients, trial, round(result["total_tps"], 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--port", type=int, default=18417)
    args = cli.parse_args()
    for clients in (1, 4, 8):
        for trial in range(3):
            sample(args.out, args.port, clients, trial)
