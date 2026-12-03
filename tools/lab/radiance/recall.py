#!/usr/bin/env python3
"""Long-context recall check (stdlib only).

usage: recall.py BASE_URL [--model qwen27b] [--out recall.jsonl] [--sizes 100000,250000,400000]
                 [--max-model-len N] [--timeout S] [--selftest]

For each target size and each depth (10%, 50%, 90%) one request: a deterministic filler of distinct varied sentences with
K=3 distinct needles ("The vault code for room <n> is <8-hex>") buried at depths 10/50/90 %; the question asks for the room
of the needle at the depth under test; exact match of the 8-hex code in the reply scores it. The largest size is repeated
once at depth 90 % (run stability). Prompt length is calibrated with the server's own prompt_tokens: one small request per
size on a prefix of the same filler (plus one overhead request with no filler), then the linear fit sizes the real prompt.

Prompt = completion-style text, temperature 0, ends with the answer prefix so no chat template or thinking is involved.
Every request is bounded: prompt estimate + reply <= max_model_len - 2000 (max_model_len read from GET /v1/models unless
given); a size that cannot fit is recorded as skipped, never sent. Output JSON lines (appended, flushed): size, depth, rep,
prompt_tokens, ttft (seconds), correct, plus detail fields. Resumable: finished (size, depth, rep) keys in --out are skipped.
Stops at the first server error (non-200, timeout, bad JSON, missing usage), writes an error line and exits 2.
Note: for one size the three depth prompts differ only in the final question, so the prefix cache serves the 2nd and 3rd;
cached_tokens is recorded, and --reset-cache makes every request cold.
Exit 0 all done, 2 server error, 3 bad arguments / cannot size."""
import argparse, json, os, random, sys, time, urllib.request, urllib.error

DEPTHS = (10, 50, 90)           # percent, the needles' positions (K = 3)
MARGIN = 2000                   # never send more than max_model_len - MARGIN tokens (prompt + reply)
REPLY_TOKENS = 32
FILL_SEED = 0x5EED              # fixed: the filler is identical in every run and on every server
SIZE_TOL = 0.03                 # calibrated prompt must land within this fraction of the target (reported, not enforced)

# ---- deterministic filler: distinct, varied sentences ---------------------------------------------------------------
_SUBJ = ["The harbour master", "A travelling surveyor", "The old lighthouse keeper", "Our regional archivist",
         "A junior cartographer", "The village baker", "An itinerant clockmaker", "The night-shift engineer",
         "A retired schoolteacher", "The orchard foreman", "A visiting botanist", "The ferry pilot"]
_VERB = ["recorded", "measured", "repaired", "described", "catalogued", "remembered", "inspected", "borrowed",
         "sketched", "weighed", "translated", "rearranged"]
_OBJ = ["the northern bridge", "a crate of copper bolts", "the eastern orchard wall", "seventeen brass lanterns",
        "the winter timetable", "a stack of salt-stained maps", "the reservoir gauge", "an unmarked wooden chest",
        "the lower mill wheel", "a ledger of tide tables", "the signal tower stairs", "a bundle of dried herbs"]
_WHEN = ["before the first frost", "during the long spring rains", "at the end of the harvest", "after the market closed",
         "in the quiet week before the festival", "when the river ran low", "under a pale morning sky", "late on a windy evening"]
_TAIL = ["and noted nothing unusual", "and filed a short report", "and asked for a second opinion",
         "and left a note for the next shift", "and drew a small diagram in the margin", "and then went home for supper",
         "and was thanked by the committee", "and kept the receipt"]

def sentence(i: int, rng: random.Random) -> str:
    """Sentence number i (the running number and a pseudo-random block make every sentence distinct)."""
    return (f"{rng.choice(_SUBJ)} {rng.choice(_VERB)} {rng.choice(_OBJ)} {rng.choice(_WHEN)}, {rng.choice(_TAIL)}; "
            f"entry {i} block {rng.randrange(10**6):06d}.")

def filler(n: int) -> list[str]:
    rng = random.Random(FILL_SEED)
    return [sentence(i, rng) for i in range(n)]

def needles() -> list[tuple[int, str]]:
    """K=3 distinct (room, code): a different random 8-hex code and room number each, fixed seed."""
    rng = random.Random(FILL_SEED ^ 0xC0DE)
    rooms = rng.sample(range(100, 1000), len(DEPTHS))
    codes: list[str] = []
    while len(codes) < len(DEPTHS):
        c = f"{rng.getrandbits(32):08x}"
        if c not in codes:
            codes.append(c)
    return list(zip(rooms, codes))

def needle_text(room: int, code: str) -> str:
    return f"The vault code for room {room} is {code}."

def build_prompt(n_sentences: int, ask_depth: int) -> tuple[str, str, int]:
    """Filler of n_sentences with the three needles at DEPTHS percent of it; the question asks for the needle at ask_depth.
    Returns (prompt, expected_code, room). The question and answer prefix come last."""
    nd = needles()
    sents = filler(n_sentences)
    marks = sorted((int(n_sentences * d / 100), k) for k, d in enumerate(DEPTHS))   # (sentence index, needle), depth order
    out: list[str] = []
    m = 0
    for i, s in enumerate(sents):
        while m < len(marks) and marks[m][0] <= i:
            out.append(needle_text(*nd[marks[m][1]])); m += 1
        out.append(s)
    while m < len(marks):                            # positions at/after the end (tiny n): the rest, in depth order
        out.append(needle_text(*nd[marks[m][1]])); m += 1
    room, code = nd[DEPTHS.index(ask_depth)]
    prompt = ("Read the following archive notes carefully; one of them states a vault code.\n\n" + " ".join(out) +
              f"\n\nQuestion: What is the vault code for room {room}? Answer with the code only.\n"
              f"Answer: The vault code for room {room} is ")
    return prompt, code, room

# ---- HTTP -----------------------------------------------------------------------------------------------------------
class ServerError(Exception):
    pass

def http(url: str, path: str, body: dict | None, timeout: float) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url.rstrip("/") + path, data, {"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise ServerError(f"HTTP {e.code} on {path}: {e.read()[:300]!r}") from None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
        raise ServerError(f"{path}: {e!r}") from None

def complete(url: str, model: str, prompt: str, max_tokens: int, timeout: float) -> dict:
    t0 = time.time()
    r = http(url, "/v1/completions", {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}, timeout)
    wall = time.time() - t0
    try:
        usage = r["usage"]
        text = r["choices"][0]["text"]
        pt = int(usage["prompt_tokens"])
    except (KeyError, TypeError, IndexError, ValueError) as e:
        raise ServerError(f"response lacks usage.prompt_tokens/text: {e!r}") from None
    ttft = (r.get("timings") or {}).get("ttft_ms")
    return {"prompt_tokens": pt, "text": text, "ttft": (ttft / 1000.0 if isinstance(ttft, (int, float)) else None), "wall": wall,
            "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)}

# ---- calibration ----------------------------------------------------------------------------------------------------
def fit(p0: int, n1: int, p1: int) -> tuple[float, float]:
    """prompt_tokens(n) = a + b*n from the no-filler request (p0) and one with n1 sentences (p1)."""
    if n1 <= 0 or p1 <= p0:
        raise ServerError(f"calibration is degenerate: {p0} tokens with no filler, {p1} with {n1} sentences")
    return float(p0), (p1 - p0) / n1

def sentences_for(target: int, a: float, b: float) -> int:
    return max(0, int(round((target - a) / b)))

def calibrate(call, target: int, limit: int) -> tuple[int, dict]:
    """call(n_sentences) -> reported prompt_tokens for the filler prefix (needles and question included). One no-filler
    request and one on a prefix of target/20 sentences-worth (cheap), then size the real prompt: returns (n, info)."""
    p0 = call(0)
    probe_n = max(200, target // 500)        # a prefix of the same filler, about target/20 tokens at the ~25 tokens a sentence the text has
    p1 = call(probe_n)
    a, b = fit(p0, probe_n, p1)
    n = sentences_for(min(target, int(limit / (1 + SIZE_TOL))), a, b)   # the calibration is good to SIZE_TOL: keep the bound with room
    return n, {"a": a, "b": b, "probe_sentences": probe_n, "p0": p0, "p1": p1, "estimate": int(a + b * n)}

# ---- driver ---------------------------------------------------------------------------------------------------------
def done_keys(path: str) -> set[tuple]:
    keys: set[tuple] = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "error" not in r and "skipped" not in r:
                keys.add((r.get("size"), r.get("depth"), r.get("rep")))
    return keys

def emit(path: str, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
    print(json.dumps({k: rec.get(k) for k in ("size", "depth", "rep", "prompt_tokens", "ttft", "correct", "skipped", "error")}), flush=True)

def schedule(sizes: list[int]) -> list[tuple[int, int, int]]:
    s = [(size, d, 0) for size in sizes for d in DEPTHS]
    s.append((max(sizes), 90, 1))                       # stability repeat of the largest size at depth 90
    return s

def served_max_len(url: str, timeout: float) -> int:
    d = http(url, "/v1/models", None, timeout).get("data") or []
    v = d[0].get("max_model_len") if d else None
    if not isinstance(v, int) or v <= 0:
        raise ServerError("the server states no max_model_len (pass --max-model-len)")
    return v

def run(url: str, model: str, out: str, sizes: list[int], max_len: int | None, timeout: float, reset_cache: bool = False) -> int:
    try:
        max_len = max_len or served_max_len(url, 30)
    except ServerError as e:
        emit(out, {"error": str(e)}); return 2
    limit = max_len - MARGIN - REPLY_TOKENS
    todo = [k for k in schedule(sizes) if k not in done_keys(out)]
    cal_cache: dict[int, tuple[int, dict]] = {}
    try:
        for size, depth, rep in todo:
            if size > limit:
                emit(out, {"size": size, "depth": depth, "rep": rep, "skipped": f"size {size} > max_model_len {max_len} - {MARGIN} - {REPLY_TOKENS}", "correct": None})
                continue
            if size not in cal_cache:
                cal_cache[size] = calibrate(lambda n: complete(url, model, build_prompt(n, 50)[0], 1, timeout)["prompt_tokens"], size, limit)
            n, info = cal_cache[size]
            prompt, code, room = build_prompt(n, depth)
            if info["estimate"] > limit:
                raise ServerError(f"estimated prompt {info['estimate']} exceeds the bound {limit}")
            if reset_cache:                                   # the three depths share every token but the question: cold TTFT needs this
                http(url, "/reset_prefix_cache", {}, 60)
            r = complete(url, model, prompt, REPLY_TOKENS, timeout)
            if r["prompt_tokens"] > max_len - MARGIN:                  # reported, after the fact (should not happen: sized under the bound)
                emit(out, {"size": size, "depth": depth, "rep": rep, "error": f"prompt_tokens {r['prompt_tokens']} exceeded max_model_len-{MARGIN}"}); return 2
            emit(out, {"size": size, "depth": depth, "rep": rep, "prompt_tokens": r["prompt_tokens"], "ttft": r["ttft"],
                       "wall_s": round(r["wall"], 2), "correct": code in r["text"], "room": room, "expected": code,
                       "reply": r["text"][:120], "sentences": n, "target_error": round(r["prompt_tokens"] / size - 1, 4),
                       "cached_tokens": r["cached_tokens"], "calibration": info})
    except ServerError as e:
        emit(out, {"error": str(e)}); return 2
    return 0

# ---- offline self test: prompt building and calibration against an in-process fake server ------------------------------
def selftest() -> int:
    import http.server, threading, re
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            b = json.dumps({"data": [{"id": "qwen27b", "max_model_len": 450560}]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            p = body["prompt"]
            toks = len(re.findall(r"\w+|[^\w\s]", p))                   # a fake tokenizer: words and punctuation
            m = re.search(r"Answer: The vault code for room (\d+) is $", p)
            c = re.search(rf"The vault code for room {m.group(1)} is ([0-9a-f]{{8}})\.", p) if m else None
            code = c.group(1) if c else ""
            b = json.dumps({"usage": {"prompt_tokens": toks, "completion_tokens": 8}, "timings": {"ttft_ms": toks / 50.0},
                            "choices": [{"text": code}]}).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    ok = True
    def check(name, cond, extra=""):
        nonlocal ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, extra)
    # filler determinism, distinctness and needle placement
    a, b = filler(500), filler(500)
    check("filler deterministic", a == b)
    check("sentences distinct", len(set(a)) == 500)
    nd = needles()
    check("needles distinct (rooms and codes)", len({r for r, _ in nd}) == 3 and len({c for _, c in nd}) == 3)
    pr, code, room = build_prompt(1000, 50)
    for k, d in enumerate(DEPTHS):
        pos = pr.index(needle_text(*nd[k])); frac = pos / pr.index("\n\nQuestion:")
        check(f"needle {d}% at ~{d}% of the text", abs(frac - d / 100) < 0.03, f"(at {frac:.3f})")
    check("question names the asked room and code matches", f"room {room}?" in pr and code == nd[1][1])
    # calibration lands near the target (fake tokenizer) and respects the bound
    for target in (20000, 50000):
        n, info = calibrate(lambda n: complete(url, "qwen27b", build_prompt(n, 50)[0], 1, 30)["prompt_tokens"], target, 10**9)
        got = complete(url, "qwen27b", build_prompt(n, 50)[0], 1, 30)["prompt_tokens"]
        check(f"calibrated {target}", abs(got / target - 1) < SIZE_TOL, f"(got {got}, {got / target - 1:+.3%})")
    n, info = calibrate(lambda n: complete(url, "qwen27b", build_prompt(n, 50)[0], 1, 30)["prompt_tokens"], 50000, 30000)
    got = complete(url, "qwen27b", build_prompt(n, 50)[0], 1, 30)["prompt_tokens"]
    check("target above the bound is cut under the bound", got <= 30000, f"(got {got})")
    # full run against the fake server at small sizes, resume, bound and error handling
    out = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"recall-selftest-{os.getpid()}.jsonl")
    if os.path.exists(out): os.unlink(out)
    rc = run(url, "qwen27b", out, [3000, 6000], None, 30)
    recs = [json.loads(l) for l in open(out)]
    check("run rc 0, 7 records (2 sizes x 3 depths + repeat)", rc == 0 and len(recs) == 7, f"(rc {rc}, {len(recs)})")
    check("all correct on the fake", all(r["correct"] for r in recs))
    check("repeat is largest size at depth 90 rep 1", (recs[-1]["size"], recs[-1]["depth"], recs[-1]["rep"]) == (6000, 90, 1))
    check("sizes within tolerance", all(abs(r["target_error"]) < SIZE_TOL for r in recs), str([r["target_error"] for r in recs]))
    rc2 = run(url, "qwen27b", out, [3000, 6000], None, 30)
    check("resume sends nothing new", rc2 == 0 and len([1 for _ in open(out)]) == 7)
    out2 = out + ".b"
    rc3 = run(url, "qwen27b", out2, [3000, 449000], 450560, 30)
    r3 = [json.loads(l) for l in open(out2)]
    check("oversize size is skipped, not sent", any(r.get("skipped") for r in r3) and rc3 == 0)
    srv.shutdown()
    rc4 = run("http://127.0.0.1:9", "qwen27b", out + ".c", [3000], 450560, 2)
    r4 = [json.loads(l) for l in open(out + ".c")]
    check("server error stops with rc 2 and an error line", rc4 == 2 and "error" in r4[-1])
    for suffix in ("", ".b", ".c"):
        try: os.unlink(out + suffix)
        except OSError: pass
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("base_url", nargs="?")
    ap.add_argument("--model", default="qwen27b")
    ap.add_argument("--out", default="recall.jsonl")
    ap.add_argument("--sizes", default="100000,250000,400000")
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=7200.0)
    ap.add_argument("--reset-cache", action="store_true", help="POST /reset_prefix_cache before each measured request (the depths share all tokens but the question, so without it only the first request of a size is cold)")
    ap.add_argument("--selftest", action="store_true", help="offline: build prompts and calibrate against an in-process fake server")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.base_url:
        ap.error("base_url is required")
    try:
        sizes = sorted({int(x) for x in a.sizes.split(",")})
    except ValueError:
        print("bad --sizes", file=sys.stderr); return 3
    return run(a.base_url, a.model, a.out, sizes, a.max_model_len, a.timeout, a.reset_cache)

if __name__ == "__main__":
    sys.exit(main())
