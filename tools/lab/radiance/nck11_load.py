"""Cold concurrent Nano sessions. Run only against a dedicated leased owner."""

import argparse
import hashlib
import json
import math
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

PREFILL = "radiance:prefilling_sequences"
ITL = "vllm:inter_token_latency_seconds_bucket"
RUN = "vllm:num_requests_running"
QUEUE = "vllm:num_requests_waiting"
CACHE = "vllm:kv_cache_usage_perc"
LIMIT = "radiance:kv_cache_max_tokens"
FAULTS = (
    "vllm:num_preemptions_total",
    "radiance:preempt_forced_total",
    "radiance:kv_stream_misses_total",
    "radiance:kv_stream_bytes_total",
    "radiance:stream_overflow_total",
)
COUNTERS = (
    *FAULTS,
    "radiance:engine_steps_decode_total",
    "radiance:engine_step_seconds_total",
    "radiance:decode_tokens_total",
    "radiance:prefill_tokens_total",
    "radiance:engine_step_seconds_decode_total",
    "radiance:draft_tokens_total",
    "radiance:draft_accepted_total",
)
METRICS = {PREFILL, RUN, QUEUE, CACHE, LIMIT, *COUNTERS}


def parse_metrics(text):
    values = {}
    for line in text.splitlines():
        name = line.partition("{")[0]
        if name == ITL:
            name += "/" + re.search(r'le="([^"]+)"', line)[1]
        elif name not in METRICS:
            continue
        value = float(line.split()[-1])
        if name in values or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid or multiple series for {name}")
        values[name] = value
    if METRICS - values.keys():
        raise ValueError(f"missing metrics {METRICS - values.keys()}")
    return values


def itl_upper_bound(before, after, quantile):
    # Histogram buckets are cumulative. A quantile in +Inf has no finite upper bound.
    buckets = sorted(
        (float(k.split("/")[1]), v - before[k])
        for k, v in after.items()
        if k.startswith(ITL + "/")
    )
    if not buckets or not math.isinf(buckets[-1][0]) or not buckets[-1][1]:
        return None
    counts = [n for _, n in buckets]
    if counts[0] < 0 or counts != sorted(counts):
        raise ValueError("inconsistent inter-token histogram")
    target = math.ceil(counts[-1] * quantile)
    return next((le for le, n in buckets if n >= target and math.isfinite(le)), None)


def sample(url):
    with urllib.request.urlopen(url + "/metrics", timeout=30) as response:
        counters = parse_metrics(response.read().decode())
    for path in Path("/sys/class/drm").glob("card[0-9]*/device/mem_info_vram_used"):
        counters["vram_bytes_" + path.parent.resolve().name] = int(path.read_text())
    return counters


def payload(size, output, key, prefix=()):
    # The first token changes across clients and rounds, including mixed lengths.
    if not 0 <= key < 30000 or not 1 <= output < size:
        raise ValueError("invalid client key or token budget")
    if len(prefix) >= size - output:
        raise ValueError("shared prefix leaves no unique tail")
    prompt = [
        *prefix,
        *(1000 + (key + 317 * j) % 30000 for j in range(size - output - len(prefix))),
    ]
    return json.dumps(
        {
            "model": "nemochonk",
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": output,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        separators=(",", ":"),
    ).encode()


def read_stream(lines, clock=time.monotonic):
    usage = first = last = None
    pause = 0
    done = False
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if event.get("error"):
            raise RuntimeError(event["error"])
        if event.get("usage"):
            usage = event["usage"]
        if any(c.get("text") for c in event.get("choices") or ()):
            now = clock()
            if first is None:
                first = now
            else:
                pause = max(pause, now - last)
            last = now
    if not done or not usage or first is None:
        raise RuntimeError("incomplete completion stream")
    return {"usage": usage, "first": first, "last": last, "max_gap_s": pause}


def client(url, body, start):
    req = urllib.request.Request(
        url + "/v1/completions", body, {"Content-Type": "application/json"}
    )
    start.wait(timeout=60)
    sent = time.monotonic()
    with urllib.request.urlopen(req, timeout=7200) as reply:
        record = read_stream(reply)
    return dict(
        record,
        sent=sent,
        finished=time.monotonic(),
        sha256=hashlib.sha256(body).hexdigest(),
    )


def summarize(sizes, output, replies, before, peak, after, shared=0):
    if not sizes or len(replies) != len(sizes):
        raise ValueError("missing reply")
    reasons = []
    for size, r in zip(sizes, replies, strict=True):
        u = r["usage"]
        if (
            u["prompt_tokens"] != size - output
            or u["completion_tokens"] != output
            or not valid_cache(u["prompt_tokens_details"]["cached_tokens"], shared)
        ):
            reasons.append(
                "short or cached request"
                if not shared
                else "short request or shared prefix miss"
            )
    if len({r["sha256"] for r in replies}) != len(sizes):
        reasons.append("duplicate request")
    delta = {k: after[k] - before[k] for k in COUNTERS}
    if any(delta[k] for k in FAULTS) or min(delta.values()) < 0:
        reasons.append("preemption, streaming, overflow or counter reset")
    overlap = min(r["last"] for r in replies) - max(r["first"] for r in replies)
    if peak["decoding"] != len(sizes) or peak[RUN] != len(sizes) or overlap <= 0:
        reasons.append("simultaneous decode unconfirmed")
    if before[RUN] or before[QUEUE] or after[RUN] or after[QUEUE]:
        reasons.append("owner not idle at boundary")
    if sum(sizes) > before[LIMIT]:
        reasons.append("sum of context budgets exceeds pool")
    elapsed = max(r["finished"] for r in replies) - min(r["sent"] for r in replies)

    def p95(end):
        return sorted(r[end] - r["sent"] for r in replies)[
            math.ceil(len(replies) * 0.95) - 1
        ]

    tokens = sum(r["usage"]["completion_tokens"] for r in replies)
    steps = delta["radiance:engine_steps_decode_total"]
    decode = delta["radiance:engine_step_seconds_decode_total"]
    drafts = delta["radiance:draft_tokens_total"]
    return {
        "step_ms": 1000 * decode / steps if steps else None,
        "draft_acceptance": delta["radiance:draft_accepted_total"] / drafts
        if drafts
        else None,
        "prompt_wall_tps": sum(r["usage"]["prompt_tokens"] for r in replies)
        / (max(r["first"] for r in replies) - min(r["sent"] for r in replies)),
        "itl_p50_upper_s": itl_upper_bound(before, after, 0.50),
        "itl_p95_upper_s": itl_upper_bound(before, after, 0.95),
        "sizes": sizes,
        "shared_prefix": shared,
        "replies": replies,
        "peak": peak,
        "delta": delta,
        "wall_s": elapsed,
        "wall_tps": tokens / elapsed,
        "overlap_s": max(0, overlap),
        "p95_first_s": p95("first"),
        "p95_finished_s": p95("finished"),
        "qualified_sessions": 0 if reasons else len(sizes),
        "rejected": reasons,
    }


def valid_cache(cached, shared):
    return cached == 0 if not shared else 0 < cached <= shared


def aborts(url):
    with urllib.request.urlopen(url + "/metrics", timeout=10) as res:
        rows = [
            int(float(line.split()[-1]))
            for line in res
            if line.startswith(b"vllm:request_success_total{")
            and b'finished_reason="abort"' in line
        ]
    if len(rows) != 1:
        raise ValueError("expected one abort series")
    return rows[0]


def cancel_and_resume(url, prefix, log):
    """Abort after visible output, wait for server acknowledgement, then replay."""
    start = sample(url)
    if start[RUN] or start[QUEUE]:
        raise RuntimeError("owner already busy")
    baseline = aborts(url)
    body = {
        "model": "nemochonk",
        "prompt": prefix,
        "temperature": 0,
        "ignore_eos": True,
    }

    def request(**fields):
        return urllib.request.Request(
            url + "/v1/completions",
            json.dumps(dict(body, **fields)).encode(),
            {"Content-Type": "application/json"},
        )

    with urllib.request.urlopen(
        request(stream=True, max_tokens=512), timeout=7200
    ) as response:
        for line in response:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            if any(c.get("text") for c in json.loads(line[5:]).get("choices") or ()):
                break
        else:
            raise RuntimeError("no visible token to cancel")
    closed = time.monotonic()
    while True:
        point = sample(url)
        if not point[RUN] and not point[QUEUE] and aborts(url) == baseline + 1:
            break
        if time.monotonic() - closed > 30:
            raise TimeoutError("client cancellation unconfirmed")
        time.sleep(0.1)
    print(json.dumps({"abort_ack_s": time.monotonic() - closed}), file=log, flush=True)
    with urllib.request.urlopen(
        request(stream=False, max_tokens=2), timeout=7200
    ) as response:
        usage = json.load(response)["usage"]
    print(json.dumps({"resume": usage}), file=log, flush=True)
    if (
        usage["prompt_tokens"] != len(prefix)
        or usage["completion_tokens"] != 2
        or not valid_cache(usage["prompt_tokens_details"]["cached_tokens"], len(prefix))
    ):
        raise RuntimeError("prefix resume unconfirmed")
    end = sample(url)
    if any(end[k] != start[k] for k in FAULTS):
        raise RuntimeError("fault during cancel or resume")


def run(url, sizes, output, key, path, reuse=False):
    prefix = []
    if reuse:
        length = min(sizes) - output - 1024
        if length < 2048 or output < 512:
            raise ValueError(
                "reuse needs room for a prefix, unique tail and cancellation"
            )
        prefix = [32000 + (key + 317 * j) % 30000 for j in range(length)]
    bodies = [payload(size, output, key + i, prefix) for i, size in enumerate(sizes)]
    start = threading.Barrier(len(sizes) + 1)
    with path.open("x") as log, ThreadPoolExecutor(len(sizes)) as pool:
        before = sample(url)
        if sum(sizes) > before[LIMIT]:
            # The closing checks already reject oversubscription. Avoid
            # filling millions of tokens for an ineligible capacity point.
            result = {
                "sizes": sizes,
                "qualified_sessions": 0,
                "rejected": ["sum of context budgets exceeds pool"],
            }
            print(json.dumps({"before": before, "result": result}), file=log)
            print(json.dumps(result), flush=True)
            return False
        if reuse:
            cancel_and_resume(url, prefix, log)
            before = sample(url)
        if before[RUN] or before[QUEUE]:
            raise RuntimeError("owner already busy")
        print(json.dumps({"before": before}), file=log, flush=True)
        peak = {**before, "decoding": 0}
        jobs = [pool.submit(client, url, body, start) for body in bodies]
        start.wait(timeout=60)
        while True:
            pending = wait(jobs, timeout=0.25).not_done
            point = sample(url)
            if not point[PREFILL]:
                peak["decoding"] = max(peak["decoding"], point[RUN])
            for k, v in point.items():
                peak[k] = max(peak.get(k, 0), v)
            print(
                json.dumps(
                    {
                        "at": time.monotonic(),
                        "running": point[RUN],
                        "waiting": point[QUEUE],
                        "prefill": point[PREFILL],
                        "kv": point[CACHE],
                    }
                ),
                file=log,
                flush=True,
            )
            if not pending:
                break
        result = summarize(
            sizes, output, [j.result() for j in jobs], before, peak, point, len(prefix)
        )
        print(json.dumps({"result": result}), file=log)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in result.items()
                    if k not in ("replies", "peak", "delta")
                }
            ),
            flush=True,
        )
        return not result["rejected"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        choices=(32768, 131072, 262144, 1048576),
        required=True,
    )
    p.add_argument("--output", type=int, default=512)
    p.add_argument(
        "--reuse",
        action="store_true",
        help="cancel, resume, then fan out a shared prefix",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if len(args.sizes) > 16 or args.output < 2:
        p.error("use at most 16 clients and at least 2 output tokens")
    return run(
        f"http://127.0.0.1:{args.port}",
        args.sizes,
        args.output,
        args.seed,
        args.out,
        args.reuse,
    )


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
