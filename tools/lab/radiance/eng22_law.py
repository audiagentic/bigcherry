"""ENG22 decode probes. Run against one isolated managed server under lease."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from lab.radiance.nck18_mtp import metrics
from lab.radiance.eng22_baseline import PROMPTS, counters, snapshot

OPENINGS = (
    "On a windswept island far from the shipping lanes, we discovered a",
    "There are many ways to surprise your friends. My favorite is to",
    "One unexpected consequence of building cities under the ocean would be",
    "The secret to a great story is often found in the",
)
LOADS = (1, 4, 8, 3, 5, 7)
WIDTH = 8
END = -1


def post(url, endpoint, body):
    req = Request(url.rstrip("/") + "/v1/" + endpoint, json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=180) as response:
            return json.load(response)["choices"][0]
    except HTTPError as exc:
        raise RuntimeError(exc.read().decode()[:600]) from exc


def token_ids(choice, limit):
    ids = choice["token_ids"]
    if len(ids) > limit or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("invalid token ids")
    if choice["finish_reason"] not in ("stop", "length") or (
            len(ids) < limit and choice["finish_reason"] != "stop"):
        raise ValueError("incomplete completion")
    return ids


def greedy_trace(choice):
    ids = token_ids(choice, 256)
    rows = choice["logprobs"]["content"]
    if not ids or [row["id"] for row in rows] != ids:
        raise ValueError("token and logprob rows differ")
    trace = []
    for token, row in zip(ids, rows):
        top = [[a["id"], a["logprob"]] for a in row["top_logprobs"]]
        if (len(top) != 5 or len(dict(top)) != 5 or token not in dict(top)
                or not all(math.isfinite(lp) for _, lp in top)):
            raise ValueError("invalid top five")
        trace.append([token, top])
    return trace


def measured(url, model, n, run, *, reference=False):
    before = snapshot(url)
    if before["model"] != model or before["max_num_seqs"] < WIDTH:
        raise ValueError("unexpected model or slot budget")
    start = metrics(url)["draft_tokens_total"]
    rows = run()
    stats = counters(before, snapshot(url), n)
    if not reference and (not stats["positions"] or not stats["positions"][0]["reached"]):
        raise ValueError("no draft observed")
    proposed = metrics(url)["draft_tokens_total"] - start
    if not proposed.is_integer() or (proposed != 0 if reference else proposed <= 0):
        raise ValueError("invalid proposal count")
    stats["proposed"] = int(proposed)
    return dict(stats=stats, rows=rows)


def greedy(url, model, *, reference=False):
    prompts = [f"Task 0-8-{i}. " + PROMPTS["pattern" if i < 4 else "creative"]
               for i in range(WIDTH)]
    for load in ((1,) if reference else LOADS):
        barrier = threading.Barrier(load, timeout=30)

        def submit(i):
            barrier.wait()
            choice = post(url, "chat/completions", dict(
                model=model, seed=i, temperature=0, max_tokens=256, return_token_ids=True,
                logprobs=True, top_logprobs=5, messages=[dict(role="user", content=prompts[i])]))
            return dict(prompt=i, trace=greedy_trace(choice))

        with ThreadPoolExecutor(load) as pool:
            for start in range(0, WIDTH, load):
                indices = [(start + j) % WIDTH for j in range(load)]
                yield dict(load=load, **measured(
                    url, model, load, lambda: list(pool.map(submit, indices)), reference=reference))


def sample(url, model, arm, start, count, *, replicate=False, fresh=False):
    if arm not in range(3) or start < 0 or count <= 0 or start + count > 1000:
        raise ValueError("invalid sample window")
    if replicate and (model != "glimmer" or arm not in (0, 2) or start or count != 200):
        raise ValueError("replication uses fixed Glimmer stock and short samples")
    if fresh and (replicate or model != "flashnext" or start or count != 1000):
        raise ValueError("fresh Flash-Next requires 1000 seeds per prompt")
    barrier = threading.Barrier(WIDTH, timeout=30)

    def submit(index):
        prompt = 0 if replicate else index % len(OPENINGS)
        seed = (40001 if fresh else 20001 if replicate else 1) + arm * 4000 + index
        if index < first + WIDTH:
            barrier.wait()
        choice = post(url, "completions", dict(
            model=model, prompt=OPENINGS[prompt], temperature=0.8, seed=seed,
            max_tokens=24, return_token_ids=True))
        ids = token_ids(choice, 24)
        return dict(prompt=prompt, seed=seed, ids=ids, finish=choice["finish_reason"])

    first = start * len(OPENINGS)
    n = 4000 if replicate else count * len(OPENINGS)
    if n < WIDTH:
        raise ValueError("too few samples to fill all slots")
    with ThreadPoolExecutor(WIDTH) as pool:
        yield dict(start=start, count=4000 if replicate else count, **measured(
            url, model, n, lambda: list(pool.map(submit, range(first, first + n)))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["greedy", "sample", "reference", "replicate", "flash"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--arm", required=True, type=int, choices=range(3))
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    runs = (greedy(args.url, args.model, reference=args.mode == "reference") if args.mode in ("greedy", "reference") else
            sample(args.url, args.model, args.arm, args.start, args.count,
                   replicate=args.mode == "replicate", fresh=args.mode == "flash"))
    with args.output.open("x") as out:
        for row in runs:
            print(json.dumps(dict(model=args.model, arm=args.arm, **row), allow_nan=False),
                  file=out, flush=True)
            print(args.mode, len(row["rows"]), row["stats"]["rows_unspec"],
                  [p["reached"] for p in row["stats"]["positions"]], flush=True)


if __name__ == "__main__":
    main()
