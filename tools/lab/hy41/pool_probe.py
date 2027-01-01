"""Submit distinct retrieval requests together against one shared INT8 pool."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Barrier

from capacity import prepare, run
from growth import sample

POOL = 1 << 20
OUTPUT = 6


def shares(total, clients, unequal):
    if clients not in (4, 8) or total > POOL or total % (2 * clients):
        raise ValueError("choose 4 or 8 clients and a pool divisible by twice the client count")
    part = total // clients
    values = [part // 2, part + part // 2] * (clients // 2) if unequal else [part] * clients
    if min(values) < 8192:
        raise ValueError("each request needs at least 8192 positions")
    return values


def verify(result, expected, length):
    usage = result["usage"]
    if usage["prompt_tokens"] != length - OUTPUT or usage["prompt_tokens_details"]["cached_tokens"]:
        raise ValueError("unexpected input length or a warm prompt")
    if not 0 < usage["completion_tokens"] <= OUTPUT or result["answer"] != expected:
        raise ValueError(f"expected {expected}, received {result['answer']!r}")


def prefix(total, clients, unequal, index, cycle):
    # Preserve the original four-client reproduction on the first pass.
    tag = f"{cycle}-" if cycle else ""
    return f"Record {tag}{total}-{clients}-{int(unequal)}-{index}.\n"


def group(args):
    lengths = shares(args.total, args.clients, args.unequal)
    keys = [f"LEMON-{7120 + i}" for i in range(args.clients)]
    # The unique leading line prevents reusing the same many-thousand-token
    # prefix. Measure the final templated length after inserting this line.
    bodies = [
        prepare(size - OUTPUT, key, 33 + 4 * i, OUTPUT, port=args.port,
                lead=prefix(args.total, args.clients, args.unequal, i, args.cycle), verbatim=args.verbatim)
        for i, (size, key) in enumerate(zip(lengths, keys))
    ]
    gate = Barrier(args.clients + 1)

    def submit(index):
        gate.wait(timeout=30)
        reply = run(bodies[index], port=args.port)
        (args.out / f"reply-{index}.json").write_text(json.dumps(reply) + "\n")
        verify(reply, keys[index], lengths[index])

    args.out.mkdir()
    with (args.out / "samples.jsonl").open("x") as trace, ThreadPoolExecutor(args.clients) as pool:
        jobs = [pool.submit(submit, i) for i in range(args.clients)]
        start = time.monotonic()
        gate.wait(timeout=30)
        while True:
            row = sample(args.port, start, expected_ranks=args.ranks)
            print(json.dumps(row), file=trace, flush=True)
            if not wait(jobs, timeout=5).not_done:
                break
        elapsed = time.monotonic() - start
        for job in jobs:
            job.result()
    print(json.dumps({"clients": args.clients, "budgets": lengths, "wall": elapsed}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--port", type=int, default=18417)
    cli.add_argument("--ranks", type=int, choices=(1, 3), default=3, help="Use 1 for the external helper control")
    cli.add_argument("--total", type=int, default=POOL)
    cli.add_argument("--clients", type=int, choices=(4, 8), required=True)
    cli.add_argument("--cycle", type=int, default=0, help="Vary the first prompt block across cold soak cycles")
    cli.add_argument("--unequal", action="store_true")
    cli.add_argument("--verbatim", action="store_true", help="Explicitly request case preservation in a separate trial")
    group(cli.parse_args())
