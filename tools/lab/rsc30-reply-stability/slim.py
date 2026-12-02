"""slim.py BUILD NATIVE_CONFIG OUT REF_OUT ORDER [--stop-on-deviation] [--base TOKENS]
Pass A of repeat.py's 40K shape for a subset of requests, compared with the reference run's pass A as each reply arrives.
ORDER: "t1:0,1,2,3,4,5;t2:0,2,5" = turn 1 of those convos in that order, then turn 2 of those, ... (turn-major groups in the order given).
REF_OUT "none" records replies only (a stock reference for a new shape; two such starts must agree before use).
In ORDER, convos joined with + in a group are sent at once (one thread each); the base prompt length defaults to 40000.
A request whose cached count differs from the reference is reported 'not comparable', never as a deviation."""
import os
import hashlib, json, sys, time
from pathlib import Path
from bigcherry.bench import reuse, served_run, workloads
from bigcherry.bench.served_model import served_model

REPLY, TURNS = 128, 6
BASE = int(sys.argv[sys.argv.index("--base") + 1]) if "--base" in sys.argv else 40_000
BASES = [BASE] * 6
build, config, out, refdir, order = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
refdir = None if refdir == "none" else Path(refdir)
stop = "--stop-on-deviation" in sys.argv[6:]
reqs = []
for part in order.split(";"):
    t, cs = part.split(":")
    for grp in cs.split(","):
        reqs.append([(int(c), int(t[1:])) for c in grp.split("+")])   # a group is sent at once
here = Path(__file__).resolve().parent
out.mkdir(parents=True, exist_ok=True)
ref = {(r["convo"], r["turn"]): r for r in map(json.loads, open(refdir / "replies.jsonl")) if r["phase"] == "A"} if refdir else {}
def log(name, row):
    with open(out / name, "a") as f: f.write(json.dumps(row) + "\n")
arm = served_run.Arm(build=build, config="qwen27b-tp3-long-q8", native_config=config, configs=Path(os.environ["CONFIGS"]),
                     model_root=Path(os.environ["MODEL_ROOT"]), work_root=Path(os.environ["BC_WORK_ROOT"]), allow_power_apply=True)
with served_run.served(arm, out, start_timeout_s=1500) as (url, manifest):
    print("serving", url, flush=True)
    model = served_model(url)
    ids = reuse.corpus_ids(url, model, workloads.doc_blob(Path.cwd())[0], sum(BASES) + len(BASES) * TURNS * 700 + 1000, timeout=300)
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
    reuse.post(url, "/reset_prefix_cache", {}, 600)
    import concurrent.futures as cf
    t_first, n_dev, n_not, k, stopped = None, 0, 0, 0, False
    for grp in reqs:
        t0 = time.time(); t_first = t_first or t0
        with cf.ThreadPoolExecutor(len(grp)) as ex:
            futs = [(c, t, ex.submit(reuse.completion, url, model, convos[c][t - 1], REPLY, 1800)) for c, t in grp]
            results = [(c, t, f.result()) for c, t, f in futs]
        for c, t, got in results:
            k += 1
            sha = hashlib.sha256(json.dumps(convos[c][t - 1]).encode()).hexdigest()
            r = ref.get((c, t))
            if refdir:
                assert r["prompt_sha256"] == sha, ("not the reference prompt", c, t)
                first = next((i for i, (x, y) in enumerate(zip(got["reply"], r["reply"])) if x != y), None)
                comparable = got["cached_tokens"] == r["cached"]
            else:
                first, comparable = None, True
            deviates = comparable and first is not None
            n_dev += deviates; n_not += not comparable
            row = {"req": k, "convo": c, "turn": t, "group": len(grp), "prompt_sha256": sha, "prompt": got["prompt_tokens"],
                   "t_since_first_s": round(time.time() - t_first, 2), "wall_s": round(time.time() - t0, 2),
                   "cached": got["cached_tokens"], "ref_cached": r["cached"] if r else None, "comparable": comparable,
                   "deviates": deviates, "first_diff": first, "reply": got["reply"]}
            log("slim.jsonl", row)
            log("replies.jsonl", {"phase": "A", "convo": c, "turn": t, "prompt_sha256": sha, "prompt": got["prompt_tokens"],
                                  "cached": got["cached_tokens"], "ttft_ms": got["ttft_ms"], "reply": got["reply"]})
            print(f"req {k} convo {c} turn {t} grp {len(grp)} t+{row['t_since_first_s']}s cached {row['cached']}/{row['ref_cached']} " +
                  ("NOT-COMPARABLE" if not comparable else ("DEVIATES at token %d" % first if deviates else "identical" if refdir else "recorded")), flush=True)
            stopped = stopped or (deviates and stop)
        if stopped:
            print("STOP-ON-DEVIATION", flush=True); break
    print(f"SLIM requests {k} deviating {n_dev} not-comparable {n_not}", flush=True)
    if n_dev: (out / "DEVIATES").write_text(str(n_dev))
