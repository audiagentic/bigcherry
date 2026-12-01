"""The `reuse` workload kind: one fixed, open-loop cache-reuse schedule sent to a running server.

Every request's complete prompt is a token-id array fixed before the run (assistant turns included) and leaves at a
fixed offset from its phase's start, whatever the earlier replies did, so every arm is sent the same traffic.

The earlier replies come from one *reference* generation (``make_fixture``): one request at a time on the production
arm, temperature 0, fixed reply length. A scored arm generates its own replies, which are not fed back. Where an arm's
reply differs from the reference, a real client would have sent that arm's reply and the server could have reused it;
this trace sends the reference's, so the reference tokens past the first difference cannot be reused. That loss is
reported per turn and per run (``reply_reuse_lost_tokens``), next to how many replies matched exactly.

Early prefix sharing is reported only as upper bounds from the prompts themselves: the longest head each request has in
common with one other request, in whole cache blocks. Per request the maximum over the other requests, never their sum.
It ignores publication, resume points, room and scheduling, and is not a speed claim.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .served_model import served_model

FIXTURE_SCHEMA = "bigcherry.reuse-fixture.v1"
RETURN_KINDS = ("return", "hot-return")


class ReuseError(ValueError):
    pass


# --- the schedule: a pure function of the workload's parameters ---

def plan(cfg: dict) -> list[dict]:
    """The turns in sending order. Each is its parent's prompt and reply (if it has a parent) followed by `segments`,
    (name, tokens) pairs: a name used twice is the same tokens, which is what requests share."""
    rng = random.Random(cfg["seed"])
    interval = float(cfg["send_interval_s"])
    turns: list[dict] = []
    last: dict[int, str] = {}

    def add(phase: str, offset: float, kind: str, segments: list, conv: int | None = None,
            parent: str | None = None) -> str:
        turn_id = f"t{len(turns):04d}"
        turns.append({"id": turn_id, "phase": phase, "offset_s": round(offset, 3), "kind": kind, "conv": conv,
                      "parent": parent, "segments": segments})
        return turn_id

    system = ("system", int(cfg["shared_tokens"]))
    for c in range(cfg["conversations"]):
        last[c] = add("prime", c * interval, "first", [system, (f"conv{c}", int(cfg["first_tokens"]))], c)
    slot = 0

    def back(c: int, kind: str) -> None:
        nonlocal slot
        last[c] = add("return", slot * interval, kind, [(f"turn{len(turns)}", int(cfg["turn_tokens"]))], c, last[c])
        slot += 1

    for p in range(cfg["passes"]):
        order = list(range(cfg["conversations"]))
        rng.shuffle(order)
        for i, c in enumerate(order):
            back(c, "return")
            if cfg["oneshot_every"] and (i + 1) % cfg["oneshot_every"] == 0:
                add("return", slot * interval, "oneshot", [(f"oneshot{len(turns)}", int(cfg["oneshot_tokens"]))])
                slot += 1
            # a hot conversation comes back again after a short gap, once a pass
            if i >= cfg["hot_gap"] and order[i - cfg["hot_gap"]] < cfg["hot"]:
                back(order[i - cfg["hot_gap"]], "hot-return")
        # one head, requests that arrive at fixed offsets after the first of them
        start = slot * interval
        task = (f"task{p}", int(cfg["task_tokens"]))
        add("return", start, "fan-leader", [system, task, (f"fan{p}", int(cfg["tail_tokens"]))])
        for k, after in enumerate(cfg["follower_offsets_s"]):
            add("return", start + after, "fan-follower", [system, task, (f"fan{p}f{k}", int(cfg["tail_tokens"]))])
        slot += int(max(cfg["follower_offsets_s"], default=0) / interval) + 2
        burst = (f"burst{p}", int(cfg["task_tokens"]))
        for k in range(cfg["burst"]):
            add("return", slot * interval, "burst", [system, burst, (f"burst{p}r{k}", int(cfg["tail_tokens"]))])
        slot += 2
    return sorted(turns, key=lambda t: (t["phase"] != "prime", t["offset_s"], t["id"]))


# --- HTTP ---

def post(url: str, path: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(url.rstrip("/") + path, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def get_text(url: str, path: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(url.rstrip("/") + path, timeout=timeout) as response:
        return response.read().decode()


def snapshot(url: str) -> dict:
    """The engine's counters as it reports them, kept whole."""
    return {"at": time.time(), "metrics": get_text(url, "/metrics"),
            "sessions": json.loads(get_text(url, "/sessions")), "stats": json.loads(get_text(url, "/stats"))}


def metric(snap: dict, name: str, label: str | None = None) -> float | None:
    """The sum of a Prometheus counter's samples, or the value of one label of its first sample."""
    found = re.findall(r"^" + re.escape(name) + r"(\{[^}]*\})? (\S+)$", snap["metrics"], re.M)
    if not found:
        return None
    if label is None:
        return sum(float(value) for _, value in found)
    m = re.search(r"\b" + label + r'="([^"]*)"', found[0][0])
    return None if m is None else m.group(1)


def block_tokens(snap: dict) -> int:
    value = metric(snap, "vllm:cache_config_info", "block_size")
    if not value or int(value) < 1:
        raise ReuseError("the server reports no cache block size")
    return int(value)


def completion(url: str, model: str, prompt: list[int], reply_tokens: int, timeout: float) -> dict:
    result = post(url, "/v1/completions",
                  {"model": model, "prompt": prompt, "max_tokens": reply_tokens, "temperature": 0,
                   "ignore_eos": True, "return_token_ids": True}, timeout)
    try:
        usage = result["usage"]
        out = {"prompt_tokens": int(usage["prompt_tokens"]), "completion_tokens": int(usage["completion_tokens"]),
               "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
               "reply": [int(t) for t in result["choices"][0]["token_ids"]],
               "ttft_ms": (result.get("timings") or {}).get("ttft_ms")}
    except (KeyError, TypeError, IndexError) as exc:
        raise ReuseError(f"completion response lacks usage or token ids: {exc!r}") from exc
    return out


# --- the fixture: the schedule with its tokens ---

def corpus_ids(url: str, model: str, text: str, need: int, timeout: float = 120.0) -> list[int]:
    ids: list[int] = []
    for start in range(0, len(text), 200_000):
        ids += post(url, "/tokenize", {"model": model, "prompt": text[start:start + 200_000],
                                       "add_special_tokens": False}, timeout)["tokens"]
        if len(ids) >= need:
            return ids
    raise ReuseError(f"the corpus holds {len(ids)} tokens, the schedule needs {need}")


def make_fixture(url: str, cfg: dict, text: str, *, timeout: float = 900.0,
                 progress: Callable[[str], None] = lambda _: None) -> dict:
    """The reference generation: every turn once, one at a time, in sending order."""
    turns = plan(cfg)
    sizes: dict[str, int] = {}
    for turn in turns:
        for name, count in turn["segments"]:
            sizes.setdefault(name, count)
    model = served_model(url)
    ids = corpus_ids(url, model, text, sum(sizes.values()))
    segments, at = {}, 0
    for name, count in sizes.items():
        segments[name] = ids[at:at + count]
        at += count
    done: dict[str, dict] = {}
    out = []
    for turn in turns:
        parent = done.get(turn["parent"])
        prompt = (parent["prompt"] + parent["reply"] if parent else []) + [
            t for name, _ in turn["segments"] for t in segments[name]]
        got = completion(url, model, prompt, cfg["reply_tokens"], timeout)
        if got["prompt_tokens"] != len(prompt) or len(got["reply"]) != cfg["reply_tokens"]:
            raise ReuseError(f"{turn['id']}: server counted {got['prompt_tokens']} prompt tokens of {len(prompt)}, "
                             f"replied {len(got['reply'])} of {cfg['reply_tokens']}")
        done[turn["id"]] = {**{k: v for k, v in turn.items() if k != "segments"},
                            "prompt": prompt, "reply": got["reply"]}
        out.append(done[turn["id"]])
        progress(f"reference {len(out)}/{len(turns)} {turn['kind']} {len(prompt)} tokens")
    return {"schema": FIXTURE_SCHEMA, "model": model, "workload_config": cfg, "turns": out}


def load_fixture(path: Path, cfg: dict) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    fixture = json.loads(raw)
    if fixture.get("schema") != FIXTURE_SCHEMA or fixture.get("workload_config") != cfg:
        raise ReuseError("the fixture was not made from this workload version and parameters")
    return fixture, raw


# --- sending ---

def send_phase(url: str, model: str, turns: list[dict], reply_tokens: int, timeout: float) -> list[dict]:
    """Each turn on its own thread at its offset from one start, whatever the others are doing."""
    rows: list[dict] = [{} for _ in turns]
    epoch = time.monotonic() + 0.2

    def one(i: int, turn: dict) -> None:
        time.sleep(max(0.0, epoch + turn["offset_s"] - time.monotonic()))
        sent = time.monotonic() - epoch
        row = {"id": turn["id"], "phase": turn["phase"], "kind": turn["kind"], "conv": turn["conv"],
               "parent": turn["parent"], "planned_s": turn["offset_s"], "sent_s": round(sent, 4), "error": None}
        try:
            got = completion(url, model, turn["prompt"], reply_tokens, timeout)
            reply = got.pop("reply")
            match = next((k for k, (a, b) in enumerate(zip(reply, turn["reply"])) if a != b),
                         min(len(reply), len(turn["reply"])))
            row.update(got, reply_len=len(reply), reply_match_tokens=match,
                       reply_exact=reply == turn["reply"],
                       reply_sha256=hashlib.sha256(json.dumps(reply).encode()).hexdigest())
        except (OSError, ValueError) as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"[:300]
        row["end_s"] = round(time.monotonic() - epoch, 4)
        rows[i] = row

    threads = [threading.Thread(target=one, args=(i, t), daemon=True) for i, t in enumerate(turns)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return rows


def drain(url: str, settle_s: float) -> dict:
    """A snapshot once the cache has stopped moving: two reads `settle_s` apart agree (bounded)."""
    previous = snapshot(url)
    for _ in range(20):
        time.sleep(settle_s)
        current = snapshot(url)
        if current["sessions"].get("moved") == previous["sessions"].get("moved"):
            return current
        previous = current
    raise ReuseError("the cache was still moving after the last reply")


# --- accounting ---

def common_prefix(a: list[int], b: list[int]) -> int:
    low, high = 0, min(len(a), len(b))
    while low < high:   # slices compare in C
        mid = (low + high + 1) // 2
        if a[low:mid] == b[low:mid]:
            low = mid
        else:
            high = mid - 1
    return low


def account(fixture: dict, rows: list[dict], block: int) -> None:
    """Adds to each row what the schedule alone cannot say: reply reuse the trace takes away, and the two early-sharing
    upper bounds. Both bounds are for a request's one best other request."""
    turns = {t["id"]: t for t in fixture["turns"]}
    by_id = {r["id"]: r for r in rows}

    def whole(n: int) -> int:
        return n - n % block

    for row in rows:
        turn = turns[row["id"]]
        prompt = turn["prompt"]
        row["prompt_sha256"] = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        parent = by_id.get(turn["parent"])
        row["reply_reuse_lost_tokens"] = 0
        row["whole_return"] = None
        if parent is not None and not parent["error"] and not row["error"]:
            before = turns[turn["parent"]]
            had = len(before["prompt"])
            row["reply_reuse_lost_tokens"] = whole(had + len(before["reply"])) - whole(had + parent["reply_match_tokens"])
            row["whole_return"] = row["cached_tokens"] >= whole(had)
            row["parent_unfinished"] = parent["end_s"] > row["sent_s"] and parent["phase"] == row["phase"]
        structural, flight, leader = 0, 0, None
        for other in rows:
            if other is row:
                continue
            shared = whole(min(common_prefix(prompt, turns[other["id"]]["prompt"]), len(prompt) - 1))
            structural = max(structural, shared)
            if (other["phase"] == row["phase"] and (other["sent_s"], other["id"]) < (row["sent_s"], row["id"])
                    and other["end_s"] > row["sent_s"] and shared > flight):
                first = None if other["error"] or other["ttft_ms"] is None else other["sent_s"] + other["ttft_ms"] / 1e3
                flight, leader = shared, "unknown" if first is None else (
                    "reading" if first > row["sent_s"] else "writing")
        row["share_structural_bound_tokens"] = structural
        row["share_in_flight_bound_tokens"] = 0 if row["error"] else max(0, flight - row["cached_tokens"])
        row["share_in_flight_leader"] = leader


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    at = (len(ordered) - 1) * q
    low = int(at)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


# --- the one place that knows which engine counters describe a cache tier ---
# (the snapshots are kept whole; a feature that comes to report its own data replaces only this part)

def tier_facts(before: dict, after: dict) -> dict:
    moved = [s["sessions"].get("moved") or {} for s in (before, after)]

    def delta(name: str) -> float:
        a, b = metric(before, name), metric(after, name)
        if a is None or b is None:
            raise ReuseError(f"the server does not report {name}")
        return b - a

    enabled = metric(after, "vllm:cache_config_info", "enable_prefix_caching")
    host_mib = metric(after, "vllm:cache_config_info", "prefix_cache_mib")
    if enabled not in ("True", "False") or host_mib is None:
        raise ReuseError("the server does not report its prefix cache configuration")
    method = after["sessions"].get("cache_method") or "copy-all"
    arm = ("no-cache" if enabled == "False" else "gpu" if int(host_mib) == 0 else f"gpu+ram {method}")
    return {"arm": arm, "host_mib": int(host_mib),
            "evictions": delta("radiance:prefix_cache_evictions_total"),
            "to_host": moved[1].get("to_host", 0) - moved[0].get("to_host", 0),
            "restored_tokens": moved[1].get("restored_tokens", 0) - moved[0].get("restored_tokens", 0),
            "failures": moved[1].get("failures", 0) - moved[0].get("failures", 0)}


def arm_reasons(facts: dict, rows: list[dict], pressure: bool) -> list[str]:
    """Why this run does not measure its arm. `pressure`: the workload is meant not to fit in VRAM."""
    cached = sum(r.get("cached_tokens") or 0 for r in rows)
    reasons = []
    if facts["failures"]:
        reasons.append("TIER_FAILURES")
    if facts["arm"] == "no-cache" and cached:
        reasons.append("NO_CACHE_ARM_REUSED")
    if facts["arm"] in ("no-cache", "gpu"):
        if facts["to_host"] or facts["restored_tokens"]:
            reasons.append("HOST_TIER_ACTIVE_WHEN_OFF")
    elif pressure and not (facts["to_host"] and facts["restored_tokens"]):
        reasons.append("HOST_TIER_NOT_EXERCISED")
    if pressure and facts["arm"] == "gpu" and not facts["evictions"]:
        reasons.append("NO_PRESSURE")
    return reasons


# --- one run ---

def run(url: str, cfg: dict, fixture: dict) -> tuple[dict, dict, dict[str, bytes], list[str]]:
    """(metrics, details, extra record inputs, reasons the run is invalid)."""
    model = served_model(url)
    if model != fixture["model"]:
        raise ReuseError(f"the fixture is for {fixture['model']}, the server serves {model}")
    start = snapshot(url)
    block = block_tokens(start)
    rows: list[dict] = []
    snaps = {"start": start}
    for phase in ("prime", "return"):
        turns = [t for t in fixture["turns"] if t["phase"] == phase]
        rows += send_phase(url, model, turns, cfg["reply_tokens"], cfg["request_timeout_s"])
        snaps[phase] = drain(url, cfg["settle_s"])
    account(fixture, rows, block)

    measured = [r for r in rows if r["phase"] == "return"]
    good = [r for r in measured if not r["error"]]
    reasons = []
    prompts = {t["id"]: len(t["prompt"]) for t in fixture["turns"]}
    if any(r["error"] for r in rows):
        reasons.append("REQUEST_ERRORS")
    if any(not r["error"] and (r["prompt_tokens"] != prompts[r["id"]] or r["reply_len"] != cfg["reply_tokens"])
           for r in rows):
        reasons.append("WORK_DIFFERS_FROM_FIXTURE")
    if any((r["sent_s"] - r["planned_s"]) * 1e3 > cfg["send_jitter_limit_ms"] for r in rows):
        reasons.append("SEND_LATE")
    if any(r.get("parent_unfinished") for r in rows):
        reasons.append("SENT_BEFORE_PREVIOUS_TURN_ENDED")
    # Cache behaviour is judged over the measured phase; priming is left out of it.
    facts = tier_facts(snaps["prime"], snaps["return"])
    reasons += arm_reasons(facts, measured, bool(cfg["pressure"]))

    metrics: dict[str, dict] = {}

    def put(name: str, value: float, unit: str, direction: str, samples: int | None = None) -> None:
        metrics[name] = {"median": round(float(value), 3), "unit": unit, "direction": direction,
                         **({"samples": samples} if samples is not None else {})}

    for label, kinds in (("return", RETURN_KINDS), ("oneshot", ("oneshot",)),
                         ("fanout", ("fan-leader", "fan-follower", "burst"))):
        ttft = [r["ttft_ms"] for r in good if r["kind"] in kinds and r["ttft_ms"] is not None]
        if ttft:
            put(f"ttft_{label}_p50_ms", statistics.median(ttft), "ms", "lower", len(ttft))
            put(f"ttft_{label}_p95_ms", percentile(ttft, 0.95), "ms", "lower", len(ttft))

    def delta(name: str) -> float:
        return (metric(snaps["return"], name) or 0.0) - (metric(snaps["prime"], name) or 0.0)

    steps = delta("radiance:engine_steps_decode_total")
    if steps:
        put("decode_ms_per_step", 1e3 * delta("radiance:engine_step_seconds_decode_total") / steps, "ms", "lower",
            int(steps))
    computed = delta("radiance:prefill_tokens_total")
    put("prefill_computed_tokens", computed, "tokens", "lower")
    busy = delta("radiance:engine_step_seconds_total") - delta("radiance:engine_step_seconds_decode_total")
    if busy > 0:
        put("prefill_engine_tps", computed / busy, "tok/s", "higher")   # over the steps that were not decode only
    put("prefill_cached_tokens", sum(r["cached_tokens"] for r in good), "tokens", "higher")
    returns = [r for r in good if r["whole_return"] is not None]
    put("prefill_whole_returns", sum(r["whole_return"] for r in returns), "requests", "higher", len(returns))
    put("prefill_reply_reuse_lost_tokens", sum(r["reply_reuse_lost_tokens"] for r in good), "tokens", "lower")

    details = {
        "block_tokens": block, "tier": facts, "requests": rows,
        "replies_exact": sum(bool(r.get("reply_exact")) for r in rows), "replies": len(rows),
        "share_bound": "upper bounds from the prompts alone, per request against one other request; not a speed claim",
        "share_structural_bound_tokens": sum(r["share_structural_bound_tokens"] for r in measured),
        "share_in_flight_bound_tokens": sum(r["share_in_flight_bound_tokens"] for r in measured),
    }
    inputs = {"engine_snapshots": (json.dumps(snaps, sort_keys=True) + "\n").encode()}
    return metrics, details, inputs, reasons
