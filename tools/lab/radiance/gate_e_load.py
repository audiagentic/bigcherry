#!/usr/bin/env python3
"""Gate E load sample against a running server: fixed prompts, so one release's numbers compare with the next.

    python3 gate_e_load.py PORT

Two small prompt sets, reported side by side:

  easy  eight short "list facts about the number N" completions. Repetitive text that drafts very well: the best case,
        and the load behind the earlier 8-stream records for the three-card 27B (about 700 tok/s, 2026-12-09)
  real  eight different chat tasks (code, debugging, review, summary, reasoning, SQL, design, translation), as a
        client would send them

Prints one line of key=value pairs. For each set (<set> is easy or real):

  <set>1_tps       tokens/s, one request at a time (the set's first four prompts)
  <set>8_tps       tokens/s over all eight at once
  <set>1_ms_step   decode milliseconds per engine step in the single-request run (from the engine's metrics)
  <set>1_tok_step  tokens per decode step in the same run (above 1 when drafting)
  <set>1_first_s   longest time to first token of the four single requests
  <set>1_pause_s   longest gap between output events within one of them
  <set>1_other_s   seconds of that run outside decode steps: a stall shows here and not in ms_step

Then:

  mixed_first_s    time to first token for a long prompt arriving beside up to four real replies
  mixed_pause_s    longest gap between output events for those replies over their whole lifetime
  mixed_active     replies with output on both sides of the join, over requested replies
  mixed_p95_ms     p95 event gap intersecting the long prefill, or na if none
  mixed_worst_ms   longest such gap, or na if none
  mixed_done_s     mean elapsed time for the short replies to finish
  repeat           how many of the four real single requests gave the same text a second time (temperature 0)
  failed           request errors and short replies counted; the exit code is 1 when this is not zero

The rates are recorded, not judged: a threshold belongs to a baseline measured with this same file.
"""
import json
import math
import statistics
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TOKENS = 256
EASY = tuple(f"Stream {i}: list facts about the number {i + 11}.\n" for i in range(8))
REAL = (
    "Write a Python class for a thread-safe LRU cache with a time-to-live per entry. Include get, put and eviction, "
    "explain the locking choice, and give three tests that would catch a race.",
    "This function sometimes returns the wrong total when orders are refunded twice. Find the bug, fix it, and say how "
    "you would stop it coming back.\n\ndef total(orders, refunds):\n    seen = {}\n    for r in refunds:\n        "
    "seen[r['order']] = seen.get(r['order'], 0) + r['amount']\n    return sum(o['amount'] - seen.get(o['id'], 0) "
    "for o in orders)\n",
    "Review this change as a colleague would. A service used to open one database connection per request. The new "
    "version keeps one global connection, adds retries with no delay around every query, and catches every exception "
    "so the endpoint always returns 200. Say what will go wrong in production and what you would ask for instead.",
    "Summarise this incident report for a manager, then list the follow-up actions with owners left blank. At 02:10 "
    "the nightly import started. At 02:40 the job queue passed 40,000 entries. Workers began timing out at 02:55 "
    "because each import row triggered a search-index rebuild. An engineer paused the import at 03:30, but the "
    "rebuilds already queued ran until 05:15. Customers saw stale search results for three hours.",
    "A train leaves at 09:15 travelling 80 km/h. A second leaves the same station at 10:00 on a parallel track at "
    "110 km/h. When and how far from the station does the second overtake the first? Show the working, then check it.",
    "Given tables customers(id, country), orders(id, customer_id, created_at, total) and refunds(order_id, amount), "
    "write one SQL query giving monthly net revenue per country for the last twelve months, and explain the joins.",
    "We are adding offline support to a note-taking app that syncs across phones and laptops. Compare last-write-wins, "
    "operational transforms and CRDTs for this, recommend one, and describe the data model you would use.",
    "Translate into German and French, keeping the tone of a friendly support reply: 'Thanks for your patience. We "
    "found why your export failed, fixed it this morning, and your file is ready to download. If anything looks "
    "wrong, reply to this message and we will take another look.' Then explain two choices you made.",
)


def long_prompt():
    return "Read these notes, then answer in one line what they have in common.\n\n" + "\n\n".join(REAL * 12)


def mixed_load(pool, one, slots):
    """Reserve a slot for the long prompt. Record actual overlap even if a reply finishes early."""
    width = min(4, slots - 1)
    if width < 1:
        return "mixed_active=0/0"
    ready = [threading.Event() for _ in range(width)]
    jobs = []
    for text, event in zip(REAL, ready):
        job = pool.submit(one, text, 2 * TOKENS, True, event)
        # Also unblock on failure or a stream with no visible output.
        job.add_done_callback(lambda _, signal=event: signal.set())
        jobs.append(job)
    for event in ready:
        event.wait()
    long_reply = one(long_prompt(), 16)
    replies = [job.result() for job in jobs]
    start = long_reply["begin"]
    first = start + long_reply["first"]
    active = sum(bool(r["events"]) and r["events"][0] <= start < r["events"][-1] for r in replies)
    gaps = sorted(1000 * (b - a) for r in replies for a, b in zip(r["events"], r["events"][1:])
                  if first > start and a < first and b > start)
    p95 = f"{gaps[math.ceil(.95 * len(gaps)) - 1]:.2f}" if gaps else "na"
    worst = f"{gaps[-1]:.2f}" if gaps else "na"
    done = statistics.mean(r["elapsed"] for r in replies)
    pause = max(r["pause"] for r in replies)
    return (f"mixed_first_s={long_reply['first']:.2f} mixed_pause_s={pause:.2f} mixed_active={active}/{width} "
            f"mixed_p95_ms={p95} mixed_worst_ms={worst} mixed_done_s={done:.2f}")


def main(port, repeat_only=False):
    base = f"http://127.0.0.1:{port}"

    def get(path):
        with urllib.request.urlopen(base + path, timeout=60) as reply:
            return reply.read().decode()

    model = json.loads(get("/v1/models"))["data"][0]["id"]
    failed = []

    def steps():
        seconds = count = 0.0
        for line in get("/metrics").splitlines():
            if line.startswith("radiance:engine_step_seconds_decode_total"):
                seconds += float(line.split()[-1])
            elif line.startswith("radiance:engine_steps_decode_total"):
                count += float(line.split()[-1])
        return seconds, count

    def one(text, tokens=TOKENS, chat=True, started=None):
        body = {"model": model, "max_tokens": tokens, "temperature": 0, "ignore_eos": True, "stream": True,
                "stream_options": {"include_usage": True}}
        if chat:
            body["messages"] = [{"role": "user", "content": text}]
        else:
            body["prompt"] = text
        request = urllib.request.Request(base + ("/v1/chat/completions" if chat else "/v1/completions"),
                                         json.dumps(body).encode(), {"content-type": "application/json"})
        begin = time.monotonic()
        first = last = None
        events = []
        pause, answer, count = 0.0, [], 0
        try:
            with urllib.request.urlopen(request, timeout=600) as reply:
                for line in reply:
                    if not line.startswith(b"data: ") or b"[DONE]" in line:
                        continue
                    event = json.loads(line[6:])
                    now = time.monotonic()
                    for choice in event.get("choices") or ():
                        delta = choice.get("delta") or {}
                        piece = (choice.get("text") or delta.get("content") or delta.get("reasoning_content")
                                 or delta.get("reasoning"))
                        if piece:
                            first = first or now
                            if started is not None:
                                events.append(now)
                                if len(events) == 1:
                                    started.set()
                            if last:
                                pause = max(pause, now - last)
                            last = now
                            answer.append(piece)
                    if event.get("usage"):
                        count = event["usage"]["completion_tokens"]
        except (OSError, ValueError) as error:
            failed.append(str(error))
        if count < tokens:
            failed.append(f"{count} of {tokens} tokens")
        return {"begin": begin, "elapsed": time.monotonic() - begin, "events": events,
                "tokens": count, "first": (first or begin) - begin, "pause": pause, "text": "".join(answer)}

    def timed(run):
        seconds, count = steps()
        begin = time.monotonic()
        replies = run()
        wall = time.monotonic() - begin
        after_seconds, after_count = steps()
        total = sum(reply["tokens"] for reply in replies)
        stepped = after_count - count
        return (replies, total / wall, 1000 * (after_seconds - seconds) / stepped if stepped else 0.0,
                total / stepped if stepped else 0.0, wall - (after_seconds - seconds))

    one(REAL[7], 32)  # warm: the first request after a start pays one-off setup
    if repeat_only:
        first = [one(text) for text in REAL[:4]]
        again = [one(text) for text in REAL[:4]]
        same = sum(a["text"] == b["text"] for a, b in zip(first, again))
        print(f"repeat={same}/4 window=fixed failed={len(failed)}")
        for reason in failed[:5]:
            print(reason, file=sys.stderr)
        return 1 if failed else 0

    out = []
    with ThreadPoolExecutor(8) as pool:
        for name, prompts, chat in (("easy", EASY, False), ("real", REAL, True)):
            replies, rate, ms, per_step, other = timed(lambda: [one(text, chat=chat) for text in prompts[:4]])
            if name == "real":
                again = [one(text) for text in prompts[:4]]
                same = sum(a["text"] == b["text"] for a, b in zip(replies, again))
            _, rate8, ms8, per_step8, _ = timed(lambda: list(pool.map(lambda text: one(text, chat=chat), prompts)))
            out.append(f"{name}1_tps={rate:.1f} {name}8_tps={rate8:.1f} {name}1_ms_step={ms:.2f} "
                       f"{name}1_tok_step={per_step:.2f} "
                       f"{name}1_first_s={max(r['first'] for r in replies):.2f} "
                       f"{name}1_pause_s={max(r['pause'] for r in replies):.2f} {name}1_other_s={other:.2f} "
                       f"{name}8_ms_step={ms8:.2f} {name}8_tok_step={per_step8:.2f}")

        mixed = mixed_load(pool, one, int(json.loads(get("/props"))["total_slots"]))

    print(" ".join(out), mixed, f"repeat={same}/4 failed={len(failed)}")
    for reason in failed[:5]:
        print(reason, file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), repeat_only=sys.argv[2:] == ["--repeat-only"]))
