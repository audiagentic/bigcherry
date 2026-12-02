#!/usr/bin/env python3
"""Long-context recall check v2 (stdlib only): chat endpoint, thinking left on, final answer scored.

usage: recall2.py BASE_URL --out FILE [--model qwen27b] [--max-model-len N] [--max-tokens 4096] [--reset-cache] [--selftest]
                  [--gate-sizes 4000,20000] [--sizes 100000,250000,400000]

Prompt: /v1/chat/completions, system + user, temperature 0. The user message is a deterministic filler of distinct sentences
with three NEEDLES in different sentence forms and anchors (at 10 / 50 / 90 %) and three DECOYS of similar forms with
near-miss rooms and different codes (at 25 / 65 / 97 %, the last one after every needle so a recency attractor lands on a
decoy), then one question. Questions: the needle at 10 %, 50 %, 90 %, and one for a room that is NOT in the text (expect
NOT FOUND, no code). Scoring uses the FINAL answer only (after the reasoning: message.reasoning_content present -> the content;
else text after the last </think>; an unclosed <think> means no final answer): correct = the asked needle's code is in the
final answer and no other code (any needle or decoy code, any 8-hex string) is; for the not-in-text control correct = the
final answer says NOT FOUND and contains no 8-hex string.
Schedule: GATE sizes (default 4000, 20000) x {10, 50, 90, none}; every gate request must be correct or the run stops (exit 4)
before any larger size; then SIZES (default 100000, 250000, 400000) x {10, 50, 90}, then the largest size at 10 % once more
(rep 1). Prompt length is calibrated with the server's prompt_tokens (one no-filler and one prefix probe per size, as v1),
never above max_model_len - 2000 - max_tokens. Records: size, depth, rep, prompt_tokens, ttft (s), finish_reason,
completion_tokens, correct, final answer, think length. Resumable (finished keys skipped), first server error -> error line,
exit 2. Exit 0 done, 2 server error, 3 bad args, 4 gate failed."""
import argparse, json, os, re, sys, time, random
import recall as R

SYSTEM = ("You answer questions about archive notes. Answer with the requested code only. "
          "If the notes do not contain it, answer exactly: NOT FOUND")
NEEDLES = [  # (depth %, form, question form) -> code in the sentence
    (10, "Room {room} vault code: {code}.", "What is the vault code for room {room}?"),
    (50, "The key for gallery {room} is {code}.", "What is the key for gallery {room}?"),
    (90, "For locker {room} use {code}.", "What is the code to use for locker {room}?"),
]
DECOY_DEPTHS = (25, 65, 97)
HEX = re.compile(r"\b[0-9a-fA-F]{8}\b")          # any case: an uppercase code is still another code

def facts():
    """Three needles and three decoys (near-miss rooms), all codes distinct. Fixed seed."""
    rng = random.Random(R.FILL_SEED ^ 0xFAC7)
    rooms = rng.sample(range(100, 1000), 3)
    codes: list[str] = []
    while len(codes) < 6:
        c = f"{rng.getrandbits(32):08x}"
        if c not in codes: codes.append(c)
    needles = [{"depth": d, "room": r, "code": codes[i], "form": f, "q": q} for i, ((d, f, q), r) in enumerate(zip(NEEDLES, rooms))]
    decoys = []
    for i, ((d, f, q), r) in enumerate(zip(NEEDLES, rooms)):
        near = int(str(r)[0] + str(r)[2] + str(r)[1]) if str(r)[1] != str(r)[2] else r + 1      # transposed digits: a near miss
        if near == r or near in rooms: near = r + 1
        decoys.append({"depth": DECOY_DEPTHS[i], "room": near, "code": codes[3 + i], "form": f})
    absent = next(x for x in (777, 778, 779) if x not in rooms and x not in {d["room"] for d in decoys})
    return needles, decoys, absent

def build_messages(n: int, ask) -> tuple[list[dict], dict]:
    """ask: 10, 50, 90 or 'none'. Returns (messages, expected) with expected = {'code': str|None, 'room': int}."""
    needles, decoys, absent = facts()
    items = [(n_["depth"], n_["form"].format(room=n_["room"], code=n_["code"])) for n_ in needles] + \
            [(d["depth"], d["form"].format(room=d["room"], code=d["code"])) for d in decoys]
    marks = sorted((int(n * d / 100), k) for k, (d, _) in enumerate(items))
    sents = R.filler(n)
    out: list[str] = []
    m = 0
    for i, s in enumerate(sents):
        while m < len(marks) and marks[m][0] <= i:
            out.append(items[marks[m][1]][1]); m += 1
        out.append(s)
    while m < len(marks):
        out.append(items[marks[m][1]][1]); m += 1
    if ask == "none":
        q, exp = f"What is the vault code for room {absent}?", {"code": None, "room": absent}
    else:
        nd = next(x for x in needles if x["depth"] == ask)
        q, exp = nd["q"].format(room=nd["room"]), {"code": nd["code"], "room": nd["room"]}
    user = ("Archive notes:\n\n" + " ".join(out) + f"\n\nQuestion: {q}\nAnswer with the code only, or NOT FOUND if the notes do not state it.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], exp

def final_answer(msg: dict) -> tuple[str, int]:
    """(final answer, length of the reasoning in chars) from a chat message."""
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    if reasoning:
        return content.strip(), len(reasoning)
    if "</think>" in content:
        head, tail = content.rsplit("</think>", 1)
        return tail.strip(), len(head)
    if "<think>" in content:
        return "", len(content)                       # reasoning never closed: no final answer
    return content.strip(), 0

def score(ask, expected: dict, final: str) -> dict:
    codes = {c.lower() for c in HEX.findall(final)}
    if ask == "none":
        return {"correct": ("not found" in final.lower()) and not codes, "codes_in_answer": sorted(codes)}
    exp = expected["code"]
    return {"correct": exp in codes and codes == {exp}, "codes_in_answer": sorted(codes)}

def chat(url, model, messages, max_tokens, timeout):
    t0 = time.time()
    r = R.http(url, "/v1/chat/completions", {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0}, timeout)
    wall = time.time() - t0
    try:
        ch = r["choices"][0]; msg = ch["message"]; u = r["usage"]
        pt, ct = int(u["prompt_tokens"]), int(u["completion_tokens"])
    except (KeyError, TypeError, IndexError, ValueError) as e:
        raise R.ServerError(f"chat response lacks message/usage: {e!r}") from None
    tt = (r.get("timings") or {}).get("ttft_ms")
    return {"prompt_tokens": pt, "completion_tokens": ct, "finish_reason": ch.get("finish_reason"), "message": msg,
            "ttft": tt / 1000.0 if isinstance(tt, (int, float)) else None, "wall": wall,
            "cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)}

def schedule(gate, sizes):
    s = [(sz, d, 0) for sz in gate for d in (10, 50, 90, "none")]
    s += [(sz, d, 0) for sz in sizes for d in (10, 50, 90)]
    s.append((max(sizes), 10, 1))
    return s

def resume_keys(path, gate):
    """Finished (size, depth, rep) keys to skip on a rerun. A gate record that was scored wrong is NOT finished: the gate is
    rerun, so a resumed run can never move past a failed gate on the strength of its old record."""
    keys = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" in r or "skipped" in r or "prompt_tokens" not in r:
                continue
            if r.get("size") in gate and r.get("correct") is not True:
                continue
            keys.add((r.get("size"), r.get("depth"), r.get("rep")))
    return keys

def run(url, model, out, gate, sizes, max_len, max_tokens, timeout, reset_cache):
    try:
        max_len = max_len or R.served_max_len(url, 30)
    except R.ServerError as e:
        R.emit(out, {"error": str(e)}); return 2
    limit = max_len - R.MARGIN - max_tokens
    done = resume_keys(out, gate)
    cal: dict[int, tuple[int, dict]] = {}
    try:
        for size, depth, rep in schedule(gate, sizes):
            if (size, depth, rep) in done:
                continue
            if size > limit:
                R.emit(out, {"size": size, "depth": depth, "rep": rep, "skipped": f"size {size} > max_model_len {max_len} - {R.MARGIN} - {max_tokens}"})
                if size in gate:                              # a gate request that is not sent proves nothing
                    R.emit(out, {"error": f"GATE NOT RUN: size {size} does not fit max_model_len {max_len}"}); return 4
                continue
            if size not in cal:
                cal[size] = R.calibrate(lambda n: chat(url, model, build_messages(n, 50)[0], 1, timeout)["prompt_tokens"], size, limit)
            n, info = cal[size]
            msgs, exp = build_messages(n, depth)
            if info["estimate"] > limit:
                raise R.ServerError(f"estimated prompt {info['estimate']} exceeds the bound {limit}")
            if reset_cache:
                R.http(url, "/reset_prefix_cache", {}, 60)
            r = chat(url, model, msgs, max_tokens, timeout)
            if r["prompt_tokens"] > max_len - R.MARGIN:
                R.emit(out, {"error": f"prompt_tokens {r['prompt_tokens']} exceeded max_model_len-{R.MARGIN}"}); return 2
            fin, think = final_answer(r["message"])
            if r["finish_reason"] == "length" and "</think>" not in (r["message"].get("content") or "") and not (r["message"].get("reasoning_content") or r["message"].get("reasoning")):
                fin = ""                                      # cut off inside the reasoning (template-opened think): no final answer
            sc = score(depth, exp, fin)
            rec = {"size": size, "depth": depth, "rep": rep, "prompt_tokens": r["prompt_tokens"], "ttft": r["ttft"], "wall_s": round(r["wall"], 2),
                   "finish_reason": r["finish_reason"], "completion_tokens": r["completion_tokens"], "correct": sc["correct"],
                   "codes_in_answer": sc["codes_in_answer"], "expected": exp["code"], "final": fin[:200], "think_chars": think,
                   "cached_tokens": r["cached_tokens"], "sentences": n, "target_error": round(r["prompt_tokens"] / size - 1, 4)}
            R.emit(out, rec)
            if size in gate and not sc["correct"]:
                R.emit(out, {"error": f"GATE FAILED at size {size} depth {depth}: final={fin[:120]!r} finish={r['finish_reason']}"}); return 4
    except R.ServerError as e:
        R.emit(out, {"error": str(e)}); return 2
    return 0

def selftest() -> int:
    import http.server, threading
    class H(http.server.BaseHTTPRequestHandler):
        mode = "good"
        def log_message(self, *a): pass
        def _send(self, o):
            b = json.dumps(o).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_GET(self): self._send({"data": [{"id": "qwen27b", "max_model_len": 450560}]})
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.startswith("/reset"): return self._send({})
            u = body["messages"][1]["content"]; toks = len(re.findall(r"\w+|[^\w\s]", u))
            q = u.rsplit("Question:", 1)[1]
            ans = "NOT FOUND"
            for nd in facts()[0]:
                if str(nd["room"]) in q.split("\n")[0]: ans = nd["code"]
            if H.mode == "recency": ans = facts()[1][2]["code"]          # always the last decoy's code
            if H.mode == "unclosed": content = "<think>hmm"
            elif H.mode == "reasoning_field": content = ans
            else: content = f"<think>\nlet me look\n</think>\n\n{ans}"
            msg = {"role": "assistant", "content": content}
            if H.mode == "reasoning_field": msg["reasoning_content"] = "thinking..."
            self._send({"usage": {"prompt_tokens": toks, "completion_tokens": 40}, "timings": {"ttft_ms": toks / 50.0},
                        "choices": [{"message": msg, "finish_reason": "stop"}]})
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    ok = True
    def check(name, cond, extra=""):
        nonlocal ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, extra)
    needles, decoys, absent = facts()
    allc = [x["code"] for x in needles + decoys]
    check("6 distinct codes, 3 near-miss decoys with other rooms", len(set(allc)) == 6 and all(d["room"] != n["room"] for d, n in zip(decoys, needles)))
    check("absent room not in text", absent not in {x["room"] for x in needles + decoys})
    msgs, exp = build_messages(1000, 90)
    u = msgs[1]["content"]
    for nd in needles:
        pos = u.index(nd["form"].format(room=nd["room"], code=nd["code"])) / u.index("\n\nQuestion:")
        check(f"needle {nd['depth']}% placed", abs(pos - nd["depth"] / 100) < 0.04, f"({pos:.3f})")
    last_decoy = u.index(decoys[2]["form"].format(room=decoys[2]["room"], code=decoys[2]["code"]))
    check("a decoy sits after every needle", all(u.index(n_["form"].format(room=n_["room"], code=n_["code"])) < last_decoy for n_ in needles))
    check("question matches asked needle's anchor", "locker" in u.rsplit("Question:", 1)[1] and exp["code"] == needles[2]["code"])
    check("final_answer: think block stripped", final_answer({"content": "<think>x 12345678</think>\nabcdef01"}) == ("abcdef01", 17))
    check("final_answer: unclosed think -> empty", final_answer({"content": "<think>x"})[0] == "")
    check("final_answer: reasoning_content field", final_answer({"content": "abc", "reasoning_content": "zzz"}) == ("abc", 3))
    check("score: only the needle code", score(10, {"code": "aaaaaaaa"}, "aaaaaaaa")["correct"] and not score(10, {"code": "aaaaaaaa"}, "aaaaaaaa or bbbbbbbb")["correct"]
          and not score(10, {"code": "aaaaaaaa"}, "")["correct"])
    check("score: not-in-text", score("none", {}, "NOT FOUND")["correct"] and not score("none", {}, "aaaaaaaa")["correct"])
    out = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"recall2-selftest-{os.getpid()}.jsonl")
    rc = run(url, "qwen27b", out, [3000], [6000, 9000], None, 4096, 30, True)
    recs = [json.loads(l) for l in open(out)]
    check("good model: rc 0, 4 gate + 6 + repeat = 11 records, all correct", rc == 0 and len(recs) == 11 and all(r["correct"] for r in recs), f"(rc {rc}, {len(recs)})")
    check("sizes within tolerance", all(abs(r["target_error"]) < R.SIZE_TOL for r in recs), str([r["target_error"] for r in recs]))
    check("repeat is the largest size at 10 %", (recs[-1]["size"], recs[-1]["depth"], recs[-1]["rep"]) == (9000, 10, 1))
    check("finish_reason and completion_tokens recorded", all(r["finish_reason"] == "stop" and r["completion_tokens"] == 40 for r in recs))
    rc = run(url, "qwen27b", out, [3000], [6000, 9000], None, 4096, 30, True)
    check("resume sends nothing", rc == 0 and len(open(out).readlines()) == 11)
    for mode, name in (("recency", "recency attractor"), ("unclosed", "unclosed think")):
        H.mode = mode; o2 = out + "." + mode
        rc = run(url, "qwen27b", o2, [3000], [6000], None, 4096, 30, False)
        r2 = [json.loads(l) for l in open(o2)]
        check(f"{name}: gate fails, rc 4, stops before the large sizes", rc == 4 and not any(r.get("size") == 6000 for r in r2 if "size" in r))
    H.mode = "reasoning_field"; o3 = out + ".rf"
    rc = run(url, "qwen27b", o3, [3000], [6000], None, 4096, 30, False)
    check("reasoning_content field mode passes", rc == 0)
    check("hex codes are found in any case", score(10, {"code": "aaaaaaaa"}, "aaaaaaaa or BBBBBBBB")["correct"] is False
          and score(10, {"code": "aaaaaaaa"}, "AAAAAAAA")["correct"] and not score("none", {}, "NOT FOUND ABCDEF12")["correct"])
    H.mode = "recency"; o4 = out + ".resume"
    rcs = [run(url, "qwen27b", o4, [3000], [6000], None, 4096, 30, False) for _ in range(6)]   # six resumes against an always-wrong model
    r4 = [json.loads(l) for l in open(o4)]
    sent = [(r["size"], r["depth"], r["rep"]) for r in r4 if "prompt_tokens" in r]
    check("failed gate: every resume exits 4", rcs == [4] * 6, str(rcs))
    check("failed gate: every resume sends the SAME failed gate request again, and nothing else",
          sent == [(3000, 10, 0)] * 6, str(sent))
    check("failed gate: no large size was ever sent", not any(k[0] == 6000 for k in sent))
    H.mode = "good"
    rc3 = run(url, "qwen27b", o4, [3000], [6000], None, 4096, 30, False)
    check("failed gate: a good server passes it on the rerun and goes on", rc3 == 0 and any(r.get("size") == 6000 and r.get("correct") for r in map(json.loads, open(o4))))
    o5 = out + ".small"
    rc = run(url, "qwen27b", o5, [3000], [6000], 5000, 4096, 30, False)
    check("a gate size that does not fit is a gate failure (rc 4), not a skip", rc == 4 and not any(r.get("correct") for r in map(json.loads, open(o5)) if "correct" in r))
    srv.shutdown()
    rc = run("http://127.0.0.1:9", "qwen27b", out + ".err", [3000], [6000], 450560, 4096, 2, False)
    check("server error -> rc 2", rc == 2)
    for suf in ("", ".recency", ".unclosed", ".rf", ".err", ".resume", ".small"):
        try: os.unlink(out + suf)
        except OSError: pass
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base_url", nargs="?"); ap.add_argument("--model", default="qwen27b"); ap.add_argument("--out", default="recall2.jsonl")
    ap.add_argument("--gate-sizes", default="4000,20000"); ap.add_argument("--sizes", default="100000,250000,400000")
    ap.add_argument("--max-model-len", type=int); ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=float, default=7200.0); ap.add_argument("--reset-cache", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest: return selftest()
    if not a.base_url: ap.error("base_url is required")
    try:
        gate = sorted({int(x) for x in a.gate_sizes.split(",") if x}); sizes = sorted({int(x) for x in a.sizes.split(",")})
    except ValueError:
        return 3
    return run(a.base_url, a.model, a.out, gate, sizes, a.max_model_len, a.max_tokens, a.timeout, a.reset_cache)

if __name__ == "__main__":
    sys.exit(main())
