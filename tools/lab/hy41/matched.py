"""Constrained decode and concurrency probes for the isolated Hy4.1 lab server."""

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def request(seed, length):
    rng = random.Random(seed)
    # Alternating digits and separators give the grammar one possible string.
    target = "/".join(str(rng.randrange(10)) for _ in range(length + 1))
    body = {
        "model": "hy41",
        "temperature": 0,
        "max_tokens": length,
        "return_tokens": True,
        "prompt": f"Transcribe record {seed} exactly.\n{target}\nAnswer:",
        "grammar": "root ::= " + json.dumps(target),
    }
    return body, target


def generate(port, seed, length):
    body, expected = request(seed, length)
    req = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urlopen(req, timeout=360) as reply:
        data = json.load(reply)
    choice = data["choices"][0]
    text = choice["text"]
    ids = choice["token_ids"]
    usage = data["usage"]
    if (
        not text
        or not expected.startswith(text)
        or len(ids) != length
        or usage["completion_tokens"] != length
        or usage["prompt_tokens_details"]["cached_tokens"]
    ):
        raise ValueError((seed, text, usage, len(ids)))
    return {
        "seed": seed,
        "prompt": usage["prompt_tokens"],
        "ids": ids,
        "digest": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
        "rate": data["timings"]["predicted_per_second"],
    }


def sample(out, port, clients, trial, length):
    base = f"c{clients}-{trial}"

    def snap(suffix):
        with urlopen(f"http://127.0.0.1:{port}/stats", timeout=10) as reply:
            (out / (base + suffix)).write_bytes(reply.read())

    snap(".before")
    with ThreadPoolExecutor(max_workers=clients) as pool:
        start = time.monotonic()
        rows = list(
            pool.map(
                lambda i: generate(port, clients * 1000 + trial * 10 + i, length),
                range(clients),
            )
        )
        elapsed = time.monotonic() - start
    snap(".after")
    summary = {
        "clients": clients,
        "trial": trial,
        "tokens": length,
        "wall": elapsed,
        "total_tps": clients * length / elapsed,
        "rows": rows,
    }
    (out / (base + ".json")).write_text(json.dumps(summary))
    print(
        base,
        round(summary["total_tps"], 2),
        [round(r["rate"], 2) for r in rows],
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--port", type=int, default=18417)
    cli.add_argument("--clients", type=int, nargs="+", default=[1, 4, 8])
    cli.add_argument("--trials", type=int, default=3)
    cli.add_argument("--tokens", type=int, default=128)
    args = cli.parse_args()
    for clients in args.clients:
        for trial in range(args.trials):
            sample(args.out, args.port, clients, trial, args.tokens)
