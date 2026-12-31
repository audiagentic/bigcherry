"""Key retrieval with an exact cached-prefix requirement, KV and movement samples from a single isolated lab engine."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from urllib.request import urlopen

from capacity import post, prepare, run
from traffic import COUNTERS


def sample(port, start):
    with urlopen(f"http://127.0.0.1:{port}/stats", timeout=25) as reply:
        data = json.load(reply)
    result = {
        k: data[k]
        for k in ("kv_bytes_used", "kv_bytes_carved", "kv_tokens_used", "steps")
    }
    result["elapsed"] = round(time.monotonic() - start, 3)
    result["ranks"] = [
        {k: rank[k] for k in (*COUNTERS, "units_vram")}
        for rank in data["link"]["ranks"]
    ]
    if len(result["ranks"]) != 3:
        raise ValueError("requires a three-rank engine")
    return result


def measure(args, body, trace, reply):
    with (args.out / trace).open("x") as out, ThreadPoolExecutor(1) as pool:
        start = time.monotonic()

        def record():
            print(json.dumps(sample(args.port, start)), file=out, flush=True)

        record()
        job = pool.submit(run, body, port=args.port)
        while not wait([job], timeout=5).done:
            record()
        result = job.result()
        record()
    (args.out / reply).write_text(json.dumps(result) + "\n")
    return result


def warm_tail(args, body):
    # Keep the exact prefix. Rebuilding at a smaller target moves the key
    # earlier and invalidates all subsequent cached pages.
    text = body["messages"][0]["content"]
    body["messages"][0]["content"] = text[:-4096] + (
        "\nWrite 100 numbered sentences about tomorrow's weather, "
        "varying the detail and location in every sentence."
    )
    body["max_tokens"] = 128
    for field in ("stream", "return_progress", "stream_options"):
        body.pop(field, None)
    with post(body, "/input_tokens", port=args.port) as response:
        count = json.load(response)["input_tokens"]
    if not args.tokens - 4096 <= count <= args.tokens - 128:
        raise ValueError("warm tail outside the intended window")
    if sample(args.port, time.monotonic())["kv_tokens_used"] < count - 4096:
        raise ValueError("too little KV remains for the warm follow-up")
    result = measure(args, body, "warm.jsonl", "warm.json")
    usage = result["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if (
        usage["prompt_tokens"] != count
        or cached < count - 4096
        or usage["completion_tokens"] != 128
    ):
        raise ValueError("incomplete or uncached warm decode")
    print("warm", count, cached, result["timings"]["predicted_per_second"], flush=True)


def trial(args):
    prompt = args.tokens - 6
    body = prepare(prompt, args.key, args.position, 6, port=args.port)
    args.out.mkdir()
    result = measure(args, body, "movement.jsonl", "reply.json")
    usage = result["usage"]
    if (
        usage["prompt_tokens"] != prompt
        or usage["prompt_tokens_details"]["cached_tokens"] != args.expected_cached
    ):
        raise ValueError("length or expected cached prefix check failed")
    print(
        args.tokens,
        result["answer"],
        result["timings"]["prompt_per_second"],
        flush=True,
    )
    if args.warm_tail:
        warm_tail(args, body)
    if result["answer"] != args.key:
        raise ValueError("retrieval failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--port", type=int, default=18417)
    cli.add_argument(
        "--tokens", type=int, choices=(131072, 262144, 524288, 1048576), required=True
    )
    cli.add_argument("--expected-cached", type=int, default=0, help="Exact prefix hits required (zero for cold)")
    cli.add_argument("--warm-tail", action="store_true")
    cli.add_argument("--position", type=int, default=67)
    cli.add_argument("--key", default="LEMON-7193")
    args = cli.parse_args()
    if not 0 < args.position < 100:
        cli.error("position must be a percentage inside the prompt")
    if not 0 <= args.expected_cached < args.tokens - 6:
        cli.error("expected prefix must be shorter than the prompt")
    trial(args)
