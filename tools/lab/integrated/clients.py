"""Cold, distinct synchronized chat requests against a leased Qwen4 lab service."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import threading
import time
import urllib.request


def batch(folder, count, label):
    barrier = threading.Barrier(count, timeout=20)
    def send(i):
        body = dict(model="qwen4", temperature=0, max_tokens=128,
                    chat_template_kwargs={"enable_thinking": False},
                    messages=[dict(role="user", content=(
                        f"Garden {label}-{count}-{i}. Write a numbered list of 100 ways to "
                        "improve a community garden. Give detailed instructions for each item."))])
        req = urllib.request.Request("http://127.0.0.1:36080/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type":"application/json"})
        barrier.wait()
        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=180) as res:
            reply = json.load(res)
        end = time.monotonic()
        if not reply["choices"][0]["message"]["content"] or reply["usage"]["completion_tokens"] != 128:
            raise ValueError(f"short response {i}")
        (folder / f"{label}-{count}-{i}.json").write_text(json.dumps(reply))
        return start, end, reply["usage"]["completion_tokens"], reply["timings"]["ttft_ms"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        rows = list(pool.map(send, range(count)))
    wall = max(r[1] for r in rows) - min(r[0] for r in rows)
    return dict(clients=count, trial=label, seconds=wall, aggregate=sum(r[2] for r in rows)/wall,
                slowest_first_ms=max(r[3] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    for trial in ("A", "B"):
        for n in (1, 4, 8):
            print(json.dumps(batch(args.out, n, trial)), flush=True)
