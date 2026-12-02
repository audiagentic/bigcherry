"""The `reuse` workload kind: one fixed, open-loop cache-reuse schedule sent to a running server.

Every request's complete prompt is a token-id array fixed before the run (assistant turns included) and leaves at a
fixed offset from its phase's start, whatever the earlier replies did, so every arm is sent the same traffic.

The earlier replies come from one *reference* generation (``make_fixture``): one request at a time on the production
arm, temperature 0, fixed reply length. A scored arm generates its own replies, which are not fed back. Where an arm's
reply differs from the reference, a real client would have sent that arm's reply and the server could have reused it;
this trace sends the reference's, so the reference tokens past the first difference cannot be reused. That loss is
reported per turn and per run (``reply_reuse_lost_tokens``), next to how many replies matched exactly.

A workload sized from the server (``pool_multiple``) takes its conversation count from the reference server's VRAM
pool, its send intervals from the prefill rate the reference generation measured, and states the host tier the
RAM-tier arms need so that the working set stays within ``ram_fraction`` of VRAM and RAM together (``derive``). The
fixture keeps those derived values; a run on a server with another pool, or a RAM-tier arm with another host size, is
invalid.

Early prefix sharing is reported only as upper bounds from the prompts themselves: the longest head each request has in
common with one other request, in whole cache blocks. Per request the maximum over the other requests, never their sum.
It ignores publication, resume points, room and scheduling, and is not a speed claim.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .served_model import served_model

FIXTURE_SCHEMA = "bigcherry.reuse-fixture.v2"
MIB = 1 << 20
RETURN_KINDS = ("return", "hot-return")


class ReuseError(ValueError):
    pass


# --- the schedule: a pure function of the workload's parameters ---

def long_conversations(cfg: dict, conversations: int) -> list[int]:
    """The `long_conversations` ones among `conversations`, spread evenly through the priming order, past the first
    `hot` ones: a hot conversation's next turn is sent soon after, and a long one cannot be recomputed that soon."""
    n = int(cfg.get("long_conversations", 0))
    first = int(cfg.get("hot", 0))
    if n and conversations - first < n:
        raise ReuseError(f"{conversations} conversations are too few for {n} long ones")
    return [first + (i + 1) * (conversations - first) // (n + 1) for i in range(n)]

def returning(conversations: int, sample: int) -> list[int]:
    """`sample` conversations spread evenly over the order they were primed in, oldest first; all if 0."""
    if not sample or sample >= conversations:
        return list(range(conversations))
    return sorted({round(i * (conversations - 1) / (sample - 1)) for i in range(sample)})


def plan(cfg: dict, derived: dict | None = None) -> list[dict]:
    """The turns in sending order. Each is its parent's prompt and reply (if it has a parent) followed by `segments`,
    (name, tokens) pairs: a name used twice is the same tokens, which is what requests share. A workload sized from
    the server takes its conversation count and intervals from `derived` (see derive); turn ids do not depend on the
    intervals."""
    sized = "pool_multiple" in cfg
    if sized and derived is None:
        raise ReuseError("a workload sized from the server needs its derived values")
    src = derived if sized else cfg
    rng = random.Random(cfg["seed"])
    interval = float(src["send_interval_s"])
    prime_interval = float(src.get("prime_interval_s", interval))
    conversations = int(src["conversations"])
    long_ones = set(long_conversations(cfg, conversations))
    # every long conversation comes back, whatever the sample
    back_again = sorted(set(returning(conversations, int(cfg.get("return_sample", 0)))) | long_ones)
    hot = set([c for c in back_again if c not in long_ones][:int(cfg["hot"])])
    turns: list[dict] = []
    last: dict[int, str] = {}

    def add(phase: str, offset: float, kind: str, segments: list, conv: int | None = None,
            parent: str | None = None) -> str:
        turn_id = f"t{len(turns):04d}"
        turns.append({"id": turn_id, "phase": phase, "offset_s": round(offset, 3), "kind": kind, "conv": conv,
                      "parent": parent, "segments": segments})
        return turn_id

    system = ("system", int(cfg["shared_tokens"]))
    for c in range(conversations):
        own = int(src["long_tokens"]) if c in long_ones else int(cfg["first_tokens"])
        last[c] = add("prime", c * prime_interval, "first", [system, (f"conv{c}", own)], c)
    slot = 0

    def back(c: int, kind: str) -> None:
        nonlocal slot
        last[c] = add("return", slot * interval, kind, [(f"turn{len(turns)}", int(cfg["turn_tokens"]))], c, last[c])
        slot += 1

    for p in range(cfg["passes"]):
        order = list(back_again)
        rng.shuffle(order)
        for i, c in enumerate(order):
            back(c, "return")
            if cfg["oneshot_every"] and (i + 1) % cfg["oneshot_every"] == 0:
                add("return", slot * interval, "oneshot", [(f"oneshot{len(turns)}", int(cfg["oneshot_tokens"]))])
                slot += 1
            # a hot conversation comes back again after a short gap, once a pass
            if i >= cfg["hot_gap"] and order[i - cfg["hot_gap"]] in hot:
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


def pool_tokens(snap: dict) -> int:
    value = metric(snap, "radiance:kv_cache_max_tokens")
    if not value or value < 1:
        raise ReuseError("the server reports no VRAM pool size (radiance:kv_cache_max_tokens)")
    return int(value)


def host_bytes_per_token(snap: dict, block: int) -> float:
    """What one token of cache takes in the host tier: the cache's bytes over the blocks it holds, on every rank."""
    sessions = snap["sessions"]
    blocks = sum((sessions.get("blocks_sum_overlapping") or {}).values())
    held = sessions.get("bytes_sum_overlapping") or 0
    if blocks < 1 or held < 1:
        raise ReuseError("the server reports no cache bytes and blocks to size the host tier from")
    return held / blocks / block


# --- sizing from the server ---

def long_tokens(cfg: dict, max_session: int) -> int:
    """A long conversation's first prompt: `long_fraction` of the longest session the server takes."""
    return int(float(cfg["long_fraction"]) * max_session) if cfg.get("long_conversations") else 0


def conversation_count(cfg: dict, pool: int, long_first: int = 0) -> int:
    """Enough conversations that the working set (the shared head once, each conversation's own prompt and reply)
    is `pool_multiple` times the VRAM pool."""
    own = int(cfg["first_tokens"]) + int(cfg["reply_tokens"])
    n = int(cfg.get("long_conversations", 0))
    rest = float(cfg["pool_multiple"]) * pool - int(cfg["shared_tokens"]) - n * (long_first + int(cfg["reply_tokens"]))
    return n + max(1, math.ceil(rest / own))


def derive(cfg: dict, *, pool: int, conversations: int, prefill_tps: float, reply_s: float,
           bytes_per_token: float, turns: list[dict], long_first: int = 0) -> dict:
    """The values a workload sized from the server runs with. Intervals are what the slowest arm (no cache: every
    prompt computed in full) needs per turn, with a margin: a turn's prefill plus its share of a reply's decode time.
    The host tier is what keeps the working set within `ram_fraction` of VRAM and RAM together."""
    def mean_prompt(phase: str) -> float:
        lengths = [len(t["prompt"]) for t in turns if t["phase"] == phase]
        return sum(lengths) / len(lengths)

    def per_turn(phase: str, margin: float) -> float:
        return margin * (mean_prompt(phase) / prefill_tps + float(cfg["decode_share"]) * reply_s)

    n = int(cfg.get("long_conversations", 0))
    working = (int(cfg["shared_tokens"]) + conversations * (int(cfg["first_tokens"]) + int(cfg["reply_tokens"]))
               + n * (long_first - int(cfg["first_tokens"])))
    host_tokens = max(0.0, working / float(cfg["ram_fraction"]) - pool)
    return {"pool_tokens": pool, "conversations": conversations, "working_set_tokens": working,
            **({"long_tokens": long_first} if n else {}),
            "prefill_tps": round(prefill_tps, 1), "reply_s": round(reply_s, 3),
            "host_bytes_per_token": round(bytes_per_token, 1),
            # a stated host_kv_mib replaces the ram_fraction rule; what the rule gives is kept beside it
            "host_kv_mib": int(cfg.get("host_kv_mib") or math.ceil(host_tokens * bytes_per_token / MIB)),
            **({"host_kv_mib_by_rule": math.ceil(host_tokens * bytes_per_token / MIB)} if cfg.get("host_kv_mib") else {}),
            "prime_interval_s": round(per_turn("prime", float(cfg["prime_margin"])), 3),
            "send_interval_s": round(per_turn("return", float(cfg["send_margin"])), 3)}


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

def served_max_tokens(url: str) -> int:
    """The longest session the server takes (GET /v1/models, max_model_len)."""
    models = json.loads(get_text(url, "/v1/models")).get("data") or []
    longest = models[0].get("max_model_len") if models else None
    if not isinstance(longest, int) or longest <= 0:
        raise ReuseError("the server states no max_model_len to size the long conversations from")
    return longest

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
    """The reference generation: every turn once, one at a time, in sending order. A workload sized from the server
    sizes itself from this server first and measures its prefill rate on the primes; the turns keep their ids and get
    the derived intervals at the end."""
    sized = "pool_multiple" in cfg
    derived = None
    if sized:
        start = snapshot(url)
        pool = pool_tokens(start)
        # provisional intervals: the ids and prompts do not depend on them
        longest = long_tokens(cfg, served_max_tokens(url)) if cfg.get("long_conversations") else 0
        derived = {"conversations": conversation_count(cfg, pool, longest), "long_tokens": longest,
                   "send_interval_s": 1.0, "prime_interval_s": 1.0}
    turns = plan(cfg, derived)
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
    computed = prefill_s = reply_s = 0.0
    primes = 0
    for turn in turns:
        parent = done.get(turn["parent"])
        prompt = (parent["prompt"] + parent["reply"] if parent else []) + [
            t for name, _ in turn["segments"] for t in segments[name]]
        began = time.monotonic()
        got = completion(url, model, prompt, cfg["reply_tokens"], timeout)
        took = time.monotonic() - began
        if turn["phase"] == "prime" and got["ttft_ms"]:
            computed += got["prompt_tokens"] - got["cached_tokens"]
            prefill_s += got["ttft_ms"] / 1e3
            reply_s += max(0.0, took - got["ttft_ms"] / 1e3)
            primes += 1
        if got["prompt_tokens"] != len(prompt) or len(got["reply"]) != cfg["reply_tokens"]:
            raise ReuseError(f"{turn['id']}: server counted {got['prompt_tokens']} prompt tokens of {len(prompt)}, "
                             f"replied {len(got['reply'])} of {cfg['reply_tokens']}")
        done[turn["id"]] = {**{k: v for k, v in turn.items() if k != "segments"},
                            "prompt": prompt, "reply": got["reply"]}
        out.append(done[turn["id"]])
        progress(f"reference {len(out)}/{len(turns)} {turn['kind']} {len(prompt)} tokens")
    fixture = {"schema": FIXTURE_SCHEMA, "model": model, "workload_config": cfg, "turns": out}
    if not sized:
        return fixture
    if not primes or prefill_s <= 0 or computed <= 0:
        raise ReuseError("the reference server reported no prefill time to size the intervals from")
    end = snapshot(url)
    derived = derive(cfg, pool=pool, conversations=derived["conversations"], prefill_tps=computed / prefill_s,
                     reply_s=reply_s / primes, bytes_per_token=host_bytes_per_token(end, block_tokens(end)),
                     turns=out, long_first=derived["long_tokens"])
    if pool_tokens(end) != pool:
        raise ReuseError(f"the server's pool changed during the reference generation ({pool} -> {pool_tokens(end)})")
    timed = {t["id"]: t for t in plan(cfg, derived)}
    for turn in out:
        turn["offset_s"] = timed[turn["id"]]["offset_s"]
    out.sort(key=lambda t: (t["phase"] != "prime", t["offset_s"], t["id"]))
    progress(f"derived {json.dumps(derived)}")
    return {**fixture, "derived": derived}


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

    # The longest head a prompt has in common with any other is with a neighbour in sorted order.
    ordered = sorted(range(len(rows)), key=lambda i: turns[rows[i]["id"]]["prompt"])
    longest = [0] * len(rows)
    for a, b in zip(ordered, ordered[1:]):
        n = common_prefix(turns[rows[a]["id"]]["prompt"], turns[rows[b]["id"]]["prompt"])
        longest[a], longest[b] = max(longest[a], n), max(longest[b], n)

    for i, row in enumerate(rows):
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
        structural = whole(min(longest[i], len(prompt) - 1))
        flight, leader = 0, None
        for other in rows:
            if (other is row or other["phase"] != row["phase"] or other["end_s"] <= row["sent_s"]
                    or (other["sent_s"], other["id"]) >= (row["sent_s"], row["id"])):
                continue
            shared = whole(min(common_prefix(prompt, turns[other["id"]]["prompt"]), len(prompt) - 1))
            if shared > flight:
                first = None if other["error"] or other["ttft_ms"] is None else other["sent_s"] + other["ttft_ms"] / 1e3
                flight, leader = shared, "unknown" if first is None else (
                    "reading" if first > row["sent_s"] else "writing")
        row["share_structural_bound_tokens"] = structural
        row["share_in_flight_bound_tokens"] = 0 if row["error"] else max(0, flight - row["cached_tokens"])
        row["share_in_flight_leader"] = leader


#: Early prefix publications' times, by the prompt position published to; only an engine with early publication has them.
#: All-step totals plus mutually exclusive overlap classes (when emitted by the tier experiment).
PUBLISH_KINDS = ("publish_to_8k", "publish_to_32k", "publish_to_128k", "publish_over_128k")
OVERLAP_KINDS = ("copy", "restore", "both")
TAIL_THRESHOLDS_MS = (40, 45)


def histogram_bins(before: dict, after: dict, kind: str,
                   field: str = "step_time_histogram") -> list[list[int]] | None:
    """Sparse 1%-width bins for a phase, not cumulative totals. None means not instrumented."""
    raw = [(s.get("stats") or {}).get(field) for s in (before, after)]
    if not all(isinstance(h, dict) for h in raw) or kind not in raw[1]:
        return None
    if kind not in raw[0] and raw[1][kind]:
        return None
    if any(h.get("ratio") != raw[0].get("ratio") or h.get("min_ns") != raw[0].get("min_ns")
           for h in raw[1:]):
        raise ReuseError(f"{field} changed bin geometry during phase")
    counts: dict[int, int] = {}
    for hist, sign in ((raw[0], -1), (raw[1], 1)):
        for b, n in hist.get(kind, []):
            counts[int(b)] = counts.get(int(b), 0) + sign * int(n)
    if any(n < 0 for n in counts.values()):
        raise ReuseError(f"{field}/{kind} counters went backwards")
    return [[b, n] for b, n in sorted(counts.items()) if n]


def histogram_percentiles(bins: list[list[int]], ratio: float, min_ns: float, *, include_max: bool = False) -> dict:
    """Geometric-middle approximation, consistent with the original step percentile calculation."""
    total = sum(n for _, n in bins)
    if not total:
        return {"steps": 0}
    out = {"steps": total}
    for q in (0.50, 0.95, 0.99):
        seen = 0
        for b, n in bins:
            seen += n
            if seen >= q * total:
                ns = min_ns * ratio ** (b - 0.5) if b > 0 else min_ns
                out[f"p{round(q * 100)}_ms"] = round(ns / 1e6, 4)
                break
    # Last occupied bin midpoint is an estimate, not an exact observed maximum.
    if include_max:
        b = bins[-1][0]
        out["max_bin_ms"] = round((min_ns * ratio ** (b - 0.5) if b > 0 else min_ns) / 1e6, 4)
    return out


def step_percentiles(before: dict, after: dict, kind: str) -> dict | None:
    bins = histogram_bins(before, after, kind)
    if bins is None:
        return None
    h = after["stats"]["step_time_histogram"]
    return histogram_percentiles(bins, float(h["ratio"]), float(h["min_ns"]))


def _tail_count(bins: list[list[int]], threshold_ms: int, ratio: float, min_ns: float) -> int:
    """Count bins entirely above threshold. A straddling bin is excluded (conservative)."""
    cutoff_ns = threshold_ms * 1e6
    return sum(n for b, n in bins
               if (min_ns * ratio ** (b - 1) if b > 0 else 0) > cutoff_ns)


def _decode_overlap(before: dict, after: dict, bins: dict) -> dict | None:
    all_bins = bins.get("decode")
    if all_bins is None or not all(f"decode_{kind}" in bins for kind in OVERLAP_KINDS):
        return None
    counts = {int(b): int(n) for b, n in all_bins}
    for kind in OVERLAP_KINDS:
        for b, n in bins[f"decode_{kind}"]:
            counts[b] = counts.get(b, 0) - n
    if any(n < 0 for n in counts.values()):
        raise ReuseError("overlap histogram exceeds all-decode histogram")
    classes = {"none": [[b, n] for b, n in sorted(counts.items()) if n],
               **{kind: bins[f"decode_{kind}"] for kind in OVERLAP_KINDS}}
    h = after["stats"]["step_time_histogram"]
    ratio, min_ns = float(h["ratio"]), float(h["min_ns"])
    return {kind: {"bins": raw, **histogram_percentiles(raw, ratio, min_ns),
                   "over_ms": {str(ms): _tail_count(raw, ms, ratio, min_ns)
                               for ms in TAIL_THRESHOLDS_MS}}
            for kind, raw in classes.items()}


def phase_facts(before: dict, after: dict) -> dict:
    """Per-phase raw histograms, derived overlap tails, occupancy and tier counter deltas."""
    def moved(name: str) -> float:
        a, b = ((s["sessions"].get("moved") or {}).get(name, 0) for s in (before, after))
        return b - a

    def stall(name: str) -> float:
        a, b = ((s["sessions"].get("stall") or {}).get(name, 0) for s in (before, after))
        return b - a

    reported = (after.get("stats") or {}).get("step_time_histogram") or {}
    kinds = ("decode", "mixed", "prefill", "flush",
             *(k for k in PUBLISH_KINDS if k in reported),
             *(f"{base}_{kind}" for base in ("decode", "mixed")
               for kind in (*OVERLAP_KINDS, "issued") if f"{base}_{kind}" in reported))
    bins = {kind: got for kind in kinds if (got := histogram_bins(before, after, kind)) is not None}
    out = {"steps": {k: step_percentiles(before, after, k) for k in kinds},
           "step_bins": bins,
           "flushes": stall("flushes"), "flush_ms": round(stall("flush_ms"), 3),
           "to_host_bytes": moved("copy_bytes"), "restored_tokens": moved("restored_tokens")}
    overlap = _decode_overlap(before, after, bins)
    if overlap is not None:
        out["decode_overlap"] = overlap
    issued = [(s["sessions"].get("moved") or {}).get("issued_entries") for s in (before, after)]
    if all(isinstance(i, dict) for i in issued):
        out["issued_entries"] = {k: n - issued[0].get(k, 0) for k, n in issued[1].items()}

    occupancy = [(s.get("stats") or {}).get("occupancy") or {} for s in (before, after)]
    out["occupancy"] = {k: {"before": occupancy[0][k], "after": occupancy[1][k]}
                        for k in ("host_bytes", "host_cap_bytes")
                        if k in occupancy[0] and k in occupancy[1]}
    # All fields sourced from the same /stats and /sessions snapshots as the step bins.
    for key, path in (("host_drops", ("sessions", "moved", "host_drops")),
                      ("held_back", ("sessions", "moved", "held_back")),
                      ("paced", ("sessions", "moved", "paced")),
                      ("store_full", ("stats", "linear", "evictions", "store_full"))):
        values = []
        for snap in (before, after):
            value = snap
            for item in path:
                value = value.get(item, {}) if isinstance(value, dict) else {}
            values.append(value if isinstance(value, (int, float)) else None)
        if all(v is not None for v in values):
            out[key] = {"before": values[0], "after": values[1], "delta": values[1] - values[0]}

    window = ((after.get("sessions") or {}).get("moved") or {}).get("copy_ms_max_window")
    if isinstance(window, (int, float)):
        out["copy_ms_max"] = window
    landed = histogram_bins(before, after, "restore_landed", "restore_landed_hist")
    if landed is not None:
        h = after["stats"]["restore_landed_hist"]
        out["restore_landed"] = {"bins": landed, **histogram_percentiles(
            landed, float(h["ratio"]), float(h["min_ns"]), include_max=True)}
    return out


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
    sized = fixture.get("derived")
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
    if sized:
        # Every arm has the same VRAM cap. A host tier takes its copy staging out of VRAM, so a host-tier arm's pool is
        # smaller than the reference's: that is part of what the tier costs, recorded, not made up. Without a host
        # tier the pool must be the reference's exactly; with one it must not be larger.
        facts["pool_tokens"] = pool_tokens(start)
        facts["pool_tokens_fixture"] = sized["pool_tokens"]
        if (facts["pool_tokens"] > sized["pool_tokens"]
                or (not facts["host_mib"] and facts["pool_tokens"] != sized["pool_tokens"])):
            reasons.append("POOL_DIFFERS")
        if facts["host_mib"] and facts["host_mib"] != sized["host_kv_mib"]:
            reasons.append("HOST_SIZE_DIFFERS")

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

    # decode-only steps and mixed ones (prefill and decode rows), over the measured phase
    for kind, name in (("decode", "decode_step"), ("mixed", "decode_mixed_step")):
        got = step_percentiles(snaps["prime"], snaps["return"], kind)
        if got and got.get("steps"):
            for q in ("p50", "p95", "p99"):
                put(f"{name}_{q}_ms", got[f"{q}_ms"], "ms", "lower", got["steps"])

    # Return phase overlap tails are comparable across arms. Unsupported older engines
    # leave these keys absent (never replace missing telemetry with zero).
    phase_return = phase_facts(snaps["prime"], snaps["return"])
    if "decode_overlap" in phase_return:
        all_bins = phase_return["step_bins"]["decode"]
        h = snaps["return"]["stats"]["step_time_histogram"]
        for ms in TAIL_THRESHOLDS_MS:
            count = _tail_count(all_bins, ms, float(h["ratio"]), float(h["min_ns"]))
            put(f"decode_step_over_{ms}ms", count, "steps", "lower")
        for kind, values in phase_return["decode_overlap"].items():
            if values["steps"]:
                put(f"decode_step_{kind}_p99_ms", values["p99_ms"], "ms", "lower",
                    values["steps"])
            for ms, count in values["over_ms"].items():
                put(f"decode_step_{kind}_over_{ms}ms", count, "steps", "lower")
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
        "block_tokens": block, "tier": facts, "requests": rows, "derived": sized,
        "phases": {"prime": phase_facts(snaps["start"], snaps["prime"]),
                   "return": phase_facts(snaps["prime"], snaps["return"])},
        "replies_exact": sum(bool(r.get("reply_exact")) for r in rows), "replies": len(rows),
        "share_bound": "upper bounds from the prompts alone, per request against one other request; not a speed claim",
        "share_structural_bound_tokens": sum(r["share_structural_bound_tokens"] for r in measured),
        "share_in_flight_bound_tokens": sum(r["share_in_flight_bound_tokens"] for r in measured),
    }
    inputs = {"engine_snapshots": (json.dumps(snaps, sort_keys=True) + "\n").encode()}
    return metrics, details, inputs, reasons
