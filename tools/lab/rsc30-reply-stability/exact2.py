"""Restore correctness at stock power. exact2.py BUILD NATIVE_CONFIG OUT MODE  (MODE: notier | tier)
Six conversations (one ~230K, five ~40K) of fixed token prompts, 6 turns, strictly one request at a time.
notier: passes base1 and base2 (nothing pushed out), the reference. tier: base1, then moved: turns 1-3, then
COMPETITORS prompts of COMP tokens to push every conversation off the card, then a PRECONDITION before the returns
(every conversation's latest session has on_device 0 and resume_tokens > 0; else INVALID SETUP and stop), then
turns 4-6. Every reply logged with prompt sha256; tier failures or verify failures stop at once; comparisons are
logged, not asserted (the verdict is drawn across runs)."""
import hashlib, json, os, sys, time
from pathlib import Path
from bigcherry.bench import reuse, served_run, workloads
from bigcherry.bench.served_model import served_model

REPLY, TURNS, BEFORE = 128, 6, 3
COMP, COMPETITORS = 240_000, int(os.environ.get("COMPETITORS", "4"))
BASES = [230_000, 40_000, 40_000, 40_000, 40_000, 40_000]
build, config, out, mode = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
here = Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)

def log(name, row):
    with open(out / name, "a") as f:
        f.write(json.dumps(row) + "\n")

arm = served_run.Arm(build=build, config="qwen27b-tp3-long-q8", native_config=config, configs=Path(os.environ["CONFIGS"]),
                     model_root=Path(os.environ["MODEL_ROOT"]), work_root=Path(os.environ["BC_WORK_ROOT"]), allow_power_apply=True)
with served_run.served(arm, out, start_timeout_s=1500) as (url, manifest):
    print("serving", url, manifest, flush=True)
    model = served_model(url)
    start = reuse.snapshot(url)
    pool = reuse.pool_tokens(start)
    print("pool", pool, "competitors", COMPETITORS, "x", COMP, flush=True)
    log("snapshots.jsonl", {"label": "start", **start})
    need = sum(BASES) + len(BASES) * TURNS * 700 + COMPETITORS * COMP + 1000
    ids = reuse.corpus_ids(url, model, workloads.doc_blob(Path.cwd())[0], need, timeout=300)
    at = 0
    def take(n):
        global at
        at += n
        return ids[at - n:at]
    convos = []
    for base in BASES:
        p, prompts = take(base), []
        for t in range(TURNS):
            p = p + take(500 + 37 * t)
            prompts.append(p)
        convos.append(prompts)
    others = [take(COMP) for _ in range(COMPETITORS)]

    def sessions(label):
        s = reuse.snapshot(url)
        log("snapshots.jsonl", {"label": label, **s})
        m = s["sessions"]["moved"]
        print(label, "moved", {k: m.get(k) for k in ("to_host", "promoted", "restored_tokens", "failures", "host_drops", "held_back", "rebind_lost", "verify_checked", "verify_failed")},
              "stall", s["sessions"]["stall"], "linear evictions", s["sessions"]["linear"]["evictions"],
              "host_bytes", s["sessions"]["occupancy"]["host_bytes"], flush=True)
        if m["failures"] or m["verify_failed"]:
            print("STOP: tier failure", m, flush=True)
            (out / "FAILED").write_text(json.dumps(m))
            sys.exit(3)
        return s["sessions"]

    def ask(phase, c, t):
        t0 = time.time()
        got = reuse.completion(url, model, convos[c][t], REPLY, 1800)
        row = {"phase": phase, "convo": c, "turn": t + 1, "wall_s": round(time.time() - t0, 3), "prompt": got["prompt_tokens"],
               "prompt_sha256": hashlib.sha256(json.dumps(convos[c][t]).encode()).hexdigest(),
               "cached": got["cached_tokens"], "ttft_ms": got["ttft_ms"], "reply": got["reply"]}
        log("replies.jsonl", row)
        print(phase, "convo", c, "turn", t + 1, "prompt", row["prompt"], "cached", row["cached"], "wall_s", row["wall_s"], flush=True)
        assert len(row["reply"]) == REPLY and row["prompt"] == len(convos[c][t])
        return row

    def precondition():
        s = sessions("moved before return")
        rows = s["sessions"]
        ok = True
        for c in range(len(BASES)):
            want = len(convos[c][BEFORE - 1]) + REPLY
            hit = [r for r in rows if abs(r["tokens"] - want) <= 2]
            r = max(hit, key=lambda r: r["id"]) if hit else None
            good = bool(r) and r["on_device"] == 0 and r["resume_tokens"] > 0
            ok &= good
            print("precondition convo", c, "tokens~", want, "row", {k: r[k] for k in ("id", "tokens", "on_device", "on_host", "resume_tokens")} if r else None,
                  "OK" if good else "NOT MET", flush=True)
            log("precondition.jsonl", {"convo": c, "want_tokens": want, "row": r, "ok": good})
        return ok

    def run(phase, push):
        reuse.post(url, "/reset_prefix_cache", {}, 600)
        for t in range(BEFORE):
            for c in range(len(BASES)):
                ask(phase, c, t)
        if push:
            sessions(phase + " before push-out")
            for k, prompt in enumerate(others):
                t0 = time.time()
                got = reuse.completion(url, model, prompt, 1, 1800)
                print(phase, "competitor", k + 1, "prompt", got["prompt_tokens"], "cached", got["cached_tokens"], "wall_s", round(time.time() - t0, 1), flush=True)
                sessions("%s competitor %d" % (phase, k + 1))
            if not precondition():
                print("INVALID SETUP: a conversation is still on the card or has no resumable snapshot", flush=True)
                (out / "INVALID").write_text("precondition not met\n")
                return
        a = sessions(phase + " before return")
        for t in range(BEFORE, TURNS):
            for c in range(len(BASES)):
                m0 = reuse.snapshot(url)["sessions"] if push else None
                row = ask(phase, c, t)
                if push:
                    m1 = reuse.snapshot(url)["sessions"]
                    d = {k: m1["moved"][k] - m0["moved"][k] for k in ("promoted", "restored_tokens", "verify_checked", "verify_failed", "failures")}
                    d["restores"] = m1["stall"]["restores"] - m0["stall"]["restores"]
                    log("per_request.jsonl", {"phase": phase, "convo": c, "turn": t + 1, "cached": row["cached"], **d})
                    print("  per-request", d, flush=True)
                    if d["verify_failed"] or d["failures"]:
                        print("STOP: tier failure on this request", d, flush=True)
                        (out / "FAILED").write_text(json.dumps(d))
                        sys.exit(3)
        b = sessions(phase + " after return")
        if push:
            d = {k: b["moved"][k] - a["moved"][k] for k in ("promoted", "restored_tokens", "verify_checked")}
            d["restores"] = b["stall"]["restores"] - a["stall"]["restores"]
            print("RETURN DELTA", d, flush=True)
            log("return.jsonl", d)

    if mode == "notier":
        run("base1", False)
        run("base2", False)
    else:
        run("base1", False)
        run("moved", True)
    print("DONE", flush=True)
