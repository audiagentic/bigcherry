"""Compare concurrent Hy4.1 writing or uncached prompt throughput on an isolated engine."""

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


def generate(port, clients, trial, index, barrier, prefill, limit=128):
    prompt = (
        f"Project {clients * 100 + trial * 10 + index}. "
        f"Write an extensive numbered list of 100 ways to improve {TOPICS[index]}. "
        "Give a full sentence with specific implementation details for each item."
    )
    if prefill:
        prompt = f"Batch {clients * 100 + trial * 10 + index}. " + "".join(
            f"Section {i}. This line describes the weather. Today it is cloudy.\n"
            for i in range(96)
        ) + "What is the weather? Reply with one word."
    limit = 1 if prefill else limit
    body = {
        "model": "hy41",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": limit,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    barrier.wait(timeout=30)
    with post(body, port=port) as reply:
        data = json.load(reply)
    t, u = data["timings"], data["usage"]
    text = data["choices"][0]["message"]["content"]
    if (not prefill and not text) or u["prompt_tokens_details"]["cached_tokens"] or u["completion_tokens"] != limit:
        raise ValueError((prompt, u))
    return {
        "prompt": u["prompt_tokens"], "output": u["completion_tokens"],
        "digest": hashlib.sha256(text.encode()).hexdigest(),
        "ttft": t["ttft_ms"], "rate": t["prompt_per_second" if prefill else "predicted_per_second"],
        "accepted": t.get("draft_n_accepted", 0), "proposed": t.get("draft_n", 0),
    }


def sample(out, port, clients, trial, prefill, limit=128):
    mode = "batch" if prefill else "free"
    base = out / f"{mode}{clients}-{trial}"
    gate = Barrier(clients + 1)
    snapshot(port, base.with_suffix(".before"))
    with ThreadPoolExecutor(max_workers=clients) as pool:
        jobs = [pool.submit(generate, port, clients, trial, i, gate, prefill, limit) for i in range(clients)]
        start = time.monotonic()
        gate.wait(timeout=30)
        rows = [job.result() for job in jobs]
        wall = time.monotonic() - start
    # Allow the engine to publish its final step counters outside the timed interval.
    time.sleep(0.15)
    snapshot(port, base.with_suffix(".after"))
    result = {
        "clients": clients, "trial": trial, "rows": rows, "wall": wall,
        "total_tps": sum(row["prompt" if prefill else "output"] for row in rows) / wall,
    }
    with base.with_suffix(".json").open("x") as f:
        json.dump(result, f)
    print(mode, clients, trial, round(result["total_tps"], 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--prefill", action="store_true", help="measure concurrent uncached prompts through first token")
    cli.add_argument("--burst", action="store_true", help="twelve short four-writer groups for admission timing")
    args = cli.parse_args()
    if args.burst:
        if args.prefill:
            cli.error("--burst uses writing prompts")
        args.out.mkdir(exist_ok=False)
        for trial in range(20, 32):
            sample(args.out, args.port, 4, trial, False, limit=8)
        sys.exit(0)
    for clients in (1, 4, 8):
        for trial in range(3):
            sample(args.out, args.port, clients, trial, args.prefill)
