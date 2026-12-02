"""Repeat + planted-fact recall. recall.py BUILD CONFIGS NATIVE_CONFIG OUT MODES [REF_OUT] [CONVS]
MODES: comma list of raw, chat, measure. Two passes (A, B) per mode, each after /reset_prefix_cache, strictly one
request at a time, turn by turn across conversations. Every request logged with finish_reason, cached tokens and the
prompt's sha256. Replies compared A vs B and against REF_OUT's pass A; facts scored (facts.score). Any wrong or near
answer prints ALERT and is written to ALERTS. raw: completions, fixed text prompts, 128 tokens (ignore_eos), the
answer is the text after the model's </think> (384 tokens). chat: chat completions, reasoning_effort max, max_tokens 32768, the full
history (the model's own earlier answers) each turn; content scored, reasoning compared separately."""
import os
import hashlib, json, sys, time, urllib.request
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import facts as F
from bigcherry.bench import reuse, served_run
from bigcherry.bench.served_model import served_model

build, configs, native, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
modes = sys.argv[5].split(",")
ref = Path(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] != "-" else None
CONVS = int(sys.argv[7]) if len(sys.argv) > 7 else 6
out.mkdir(parents=True, exist_ok=True)
DOC_CHARS, EXT_CHARS = 156_000, 2_000
corpus = Path(os.environ["CORPUS"]).read_text()
FACTS = F.facts(CONVS)
PLANTED = [f for rows in FACTS for f in rows]

def log(name, row):
    with open(out / name, "a") as fh:
        fh.write(json.dumps(row) + "\n")

def alert(msg):
    print("ALERT", msg, flush=True)
    with open(out / "ALERTS", "a") as fh:
        fh.write(msg + "\n")

def post(url, path, body, timeout=7200):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def doc(c):
    base = c * 3_000_000
    text = corpus[base:base + DOC_CHARS]
    for f in sorted(FACTS[c], key=lambda f: -f["at"]):      # from the end, so earlier offsets stay valid
        at = text.find("\n", int(f["at"] * len(text)))
        at = at if at >= 0 else int(f["at"] * len(text))
        text = text[:at] + "\n" + f["plant"] + "\n" + text[at:]
    ext = [corpus[base + DOC_CHARS + k * EXT_CHARS: base + DOC_CHARS + (k + 1) * EXT_CHARS] for k in range(4)]
    return text, ext

def q(c, where):
    return next(f for f in FACTS[c] if f["where"] == where)

def raw_turns(c):
    d, e = doc(c)
    t3 = d + e[0] + e[1]
    ask = lambda f: "\n\nQuestion: " + f["question"] + "\nAnswer:"
    return [(d, None), (d + e[0], None), (t3, None), (t3 + ask(q(c, "early")), q(c, "early")),
            (t3 + e[2] + ask(q(c, "middle")), q(c, "middle")), (t3 + e[2] + e[3] + ask(q(c, "late")), q(c, "late"))]

import re
ROLE = re.compile(r"(Human:|human|user\n|assistant\n|Question:|<think>)")

def raw_answer(text):
    """(answer, truncated). The model may think first: the answer is what follows the first </think>, up to the
    first blank line or the next turn marker it invents. No </think> after a <think>, or an answer that runs to the
    end of the 384 tokens, is truncated (invalid, not wrong)."""
    body = text.lstrip()
    if body.startswith("<think>"):
        if "</think>" not in body:
            return "", True
        body = body.split("</think>", 1)[1]
    elif body.startswith("</think>"):
        body = body[len("</think>"):]
    body = body.lstrip()
    m = ROLE.search(body)
    cut = body[:m.start()] if m else body
    line = cut.split("\n\n", 1)[0].strip()
    return line, (m is None and "\n\n" not in cut and len(cut) == len(body))

def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()

def score(phase, mode, c, t, answer, fact, truncated):
    s = F.score(answer, fact, PLANTED, truncated)
    log("recall.jsonl", {"phase": phase, "mode": mode, "convo": c, "turn": t, "kind": fact["kind"], "where": fact["where"],
                          "value": fact["value"], "answer": answer[:400], **s})
    if s["verdict"] in ("wrong", "near"):
        alert(f"{mode} {phase} c{c} t{t} {fact['where']} {fact['kind']}: expected {fact['value']!r}, got {answer[:200]!r} -> {s}")
    return s["verdict"]

def run_raw(url, model, phase):
    rows = {}
    turns = [raw_turns(c) for c in range(CONVS)]
    for t in range(6):
        for c in range(CONVS):
            prompt, fact = turns[c][t]
            t0 = time.time()
            r = post(url, "/v1/completions", {"model": model, "prompt": prompt, "max_tokens": 384, "temperature": 0,
                                              "ignore_eos": True, "return_token_ids": True})
            ch, u = r["choices"][0], r["usage"]
            row = {"phase": phase, "mode": "raw", "convo": c, "turn": t + 1, "prompt_sha256": sha(prompt),
                   "prompt": u["prompt_tokens"], "cached": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                   "finish_reason": ch.get("finish_reason"), "wall_s": round(time.time() - t0, 3),
                   "ttft_ms": (r.get("timings") or {}).get("ttft_ms"), "reply": ch["token_ids"], "text": ch["text"]}
            ans, trunc = raw_answer(ch["text"])
            v = score(phase, "raw", c, t + 1, ans, fact, trunc) if fact else ""
            log("replies.jsonl", row)
            rows[(c, t + 1)] = row
            print(phase, "raw convo", c, "turn", t + 1, "prompt", row["prompt"], "cached", row["cached"], "wall_s", row["wall_s"], v, flush=True)
    return rows

CHAT_Q = ["early", "middle", "late"]

def run_chat(url, model, phase, convs, turns):
    rows, hist = {}, {}
    for t in range(turns):
        for c in range(convs):
            if t == 0:
                d, _ = doc(c)
                hist[c] = [{"role": "user", "content": "Read this document. Reply with OK only.\n\n" + d}]
                fact = None
            else:
                fact = q(c, CHAT_Q[t - 1])
                hist[c].append({"role": "user", "content": fact["question"]})
            t0 = time.time()
            r = post(url, "/v1/chat/completions", {"model": model, "messages": hist[c], "max_tokens": 32768,
                                                   "temperature": 0, "reasoning_effort": "max"})
            ch, u = r["choices"][0], r["usage"]
            msg = ch["message"]
            content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or ""
            row = {"phase": phase, "mode": "chat", "convo": c, "turn": t + 1, "prompt_sha256": sha(json.dumps(hist[c])),
                   "prompt": u["prompt_tokens"], "completion": u.get("completion_tokens"),
                   "cached": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                   "finish_reason": ch.get("finish_reason"), "wall_s": round(time.time() - t0, 3),
                   "ttft_ms": (r.get("timings") or {}).get("ttft_ms"), "content": content,
                   "reasoning_sha256": sha(reasoning), "reasoning_chars": len(reasoning), "reasoning": reasoning}
            truncated = ch.get("finish_reason") == "length"
            v = score(phase, "chat", c, t + 1, content, fact, truncated) if fact else ("TRUNCATED" if truncated else "")
            log("replies.jsonl", row)
            rows[(c, t + 1)] = row
            hist[c].append({"role": "assistant", "content": content})
            print(phase, "chat convo", c, "turn", t + 1, "prompt", row["prompt"], "cached", row["cached"], "completion",
                  row["completion"], "finish", row["finish_reason"], "wall_s", row["wall_s"], v, flush=True)
    return rows

def key_of(row):
    return (row["text"], tuple(row["reply"])) if row["mode"] == "raw" else (row["content"], row["reasoning_sha256"])

def compare(mode, a, b, label):
    n = same = 0
    for k, x in a.items():
        if k not in b:
            continue
        y = b[k]
        n += 1
        if x["prompt_sha256"] != y["prompt_sha256"]:
            print("compare", mode, label, "c%d t%d" % k, "prompt differs (history diverged)", flush=True)
            continue
        if key_of(x) == key_of(y):
            same += 1
            continue
        if mode == "raw":
            d = next((i for i, (p, q_) in enumerate(zip(x["reply"], y["reply"])) if p != q_), None)
            what = f"differs at token {d}"
        else:
            what = ("content differs" if x["content"] != y["content"] else "content same") + \
                   ("" if x["reasoning_sha256"] == y["reasoning_sha256"] else ", reasoning differs")
        print("compare", mode, label, "c%d t%d" % k, "cached", x["cached"], y["cached"], what, flush=True)
    print("SUMMARY", mode, label, "compared", n, "identical", same, flush=True)
    log("summary.jsonl", {"mode": mode, "label": label, "compared": n, "identical": same})

arm = served_run.Arm(build=build, config="qwen27b-tp3-long-q8", native_config=native, configs=configs,
                     model_root=Path(os.environ["MODEL_ROOT"]), work_root=Path(os.environ["BC_WORK_ROOT"]), allow_power_apply=False)
with served_run.served(arm, out, start_timeout_s=1500) as (url, manifest):
    print("serving", url, manifest, flush=True)
    model = served_model(url)
    res = {}
    for mode in modes:
        if mode == "measure":
            reuse.post(url, "/reset_prefix_cache", {}, 600)
            run_chat(url, model, "M", 1, 2)
            continue
        for phase in ("A", "B"):
            reuse.post(url, "/reset_prefix_cache", {}, 600)
            res[(mode, phase)] = run_raw(url, model, phase) if mode == "raw" else run_chat(url, model, phase, CONVS, 4)
            for v in ("right", "near", "wrong", "invalid"):
                pass
        compare(mode, res[(mode, "A")], res[(mode, "B")], "A vs B")
        if ref and (ref / "replies.jsonl").exists():
            other = {(x["convo"], x["turn"]): x for x in map(json.loads, open(ref / "replies.jsonl"))
                     if x["phase"] == "A" and x.get("mode") == mode}
            for phase in ("A", "B"):
                compare(mode, res[(mode, phase)], other, f"{phase} vs {ref.name}")
    rec = [json.loads(l) for l in open(out / "recall.jsonl")] if (out / "recall.jsonl").exists() else []
    for mode in {r["mode"] for r in rec}:
        for phase in sorted({r["phase"] for r in rec if r["mode"] == mode}):
            vs = [r["verdict"] for r in rec if r["mode"] == mode and r["phase"] == phase]
            print("RECALL", mode, phase, {v: vs.count(v) for v in ("right", "near", "wrong", "invalid")}, flush=True)
    print("DONE", flush=True)
