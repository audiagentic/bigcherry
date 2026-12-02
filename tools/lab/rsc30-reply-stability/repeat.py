"""Under the gpu lease: do identical requests give identical replies with the host tier OFF?
repeat.py BUILD NATIVE_CONFIG OUT [SHAPE: 40 | long] [REF_OUT: an earlier run of the same shape to compare with]
Stops at once on a tier or verify failure. Records the tier's copy and restore counters after each pass.
Six ~40K conversations of fixed token prompts, 6 turns each, strictly one request at a time, turn by turn across the
conversations. Two identical passes (A, B), each after /reset_prefix_cache. Every turn is compared; no early stop."""
import hashlib, json, os, sys, time
from pathlib import Path
from bigcherry.bench import reuse, served_run, workloads
from bigcherry.bench.served_model import served_model

REPLY, TURNS = 128, 6
PASSES = os.environ.get("REPEAT_PASSES", "AB")   # "A": pass A only (the series screen); default both
SHAPE = sys.argv[4] if len(sys.argv) > 4 else "40"
BASES = {"40": [40_000] * 6, "long": [230_000] + [40_000] * 5}[SHAPE]
REF = Path(sys.argv[5]) if len(sys.argv) > 5 else None
tier_on = "host-kv-mib: 0}" not in Path(sys.argv[2]).read_text()
build, config, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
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
    rows = {}
    for phase in PASSES:
        reuse.post(url, "/reset_prefix_cache", {}, 600)
        log("snapshots.jsonl", {"label": phase + " start", **reuse.snapshot(url)})
        for t in range(TURNS):
            for c in range(len(BASES)):
                t0 = time.time()
                got = reuse.completion(url, model, convos[c][t], REPLY, 1800)
                assert len(got["reply"]) == REPLY and got["prompt_tokens"] == len(convos[c][t])
                row = {"phase": phase, "convo": c, "turn": t + 1, "wall_s": round(time.time() - t0, 3),
                       "prompt_sha256": hashlib.sha256(json.dumps(convos[c][t]).encode()).hexdigest(),
                       "prompt": got["prompt_tokens"], "cached": got["cached_tokens"], "ttft_ms": got["ttft_ms"], "reply": got["reply"]}
                log("replies.jsonl", row)
                if tier_on:
                    m = reuse.snapshot(url)["sessions"]["moved"]
                    assert not m["failures"] and not m["verify_failed"], ("tier failure", phase, c, t + 1, m)
                rows[(phase, c, t)] = row
                print(phase, "convo", c, "turn", t + 1, "prompt", row["prompt"], "cached", row["cached"], "wall_s", row["wall_s"], flush=True)
        s = reuse.snapshot(url)
        log("snapshots.jsonl", {"label": phase + " end", **s})
        m = s["sessions"]["moved"]
        print(phase, "end moved", json.dumps(m), "stall", s["sessions"]["stall"], "occupancy", s["sessions"]["occupancy"], flush=True)
        assert not m["failures"] and not m["verify_failed"], ("tier failure", m)
        assert tier_on or (not m["to_host"] and not m["promoted"]), ("host tier is not off", m)
        assert not tier_on or m["to_host"] > 0, ("the tier is on and copied nothing", m)
        print(phase, "end store_full", s["sessions"]["linear"]["evictions"], flush=True)
    differ = cached_differ = 0
    for c in range(len(BASES)):
        for t in range(TURNS):
            if len(PASSES) < 2: break
            a, b = rows[("A", c, t)], rows[("B", c, t)]
            first = next((i for i, (x, y) in enumerate(zip(a["reply"], b["reply"])) if x != y), None)
            equal = a["cached"] == b["cached"]
            cached_differ += not equal
            differ += equal and first is not None
            log("compare.jsonl", {"convo": c, "turn": t + 1, "cached_a": a["cached"], "cached_b": b["cached"], "first_diff": first})
            print("compare convo", c, "turn", t + 1, "cached", a["cached"], b["cached"], "identical" if first is None else "differs at token %d" % first, flush=True)
    print("SUMMARY turns", len(BASES) * TURNS, "unequal cached", cached_differ, "differing at equal cached", differ, flush=True)
    ref_differ = 0
    if REF:
        ref = {(r["phase"], r["convo"], r["turn"] - 1): r for r in map(json.loads, open(REF / "replies.jsonl"))}
        for phase in PASSES:
            n = same = unequal = 0
            for key, r in rows.items():
                if key[0] != phase:
                    continue
                other = ref[("A", key[1], key[2])]
                assert other["prompt"] == r["prompt"], ("not the same prompt as the reference", key)
                first = next((i for i, (x, y) in enumerate(zip(r["reply"], other["reply"])) if x != y), None)
                log("compare-ref.jsonl", {"phase": phase, "convo": key[1], "turn": key[2] + 1, "cached": r["cached"], "ref_cached": other["cached"], "first_diff": first})
                if r["cached"] != other["cached"]:
                    unequal += 1
                    print(phase, "vs ref convo", key[1], "turn", key[2] + 1, "unequal cached", r["cached"], other["cached"], flush=True)
                else:
                    n += 1
                    same += first is None
                    if first is not None:
                        print(phase, "vs ref convo", key[1], "turn", key[2] + 1, "differs at token", first, flush=True)
            print("SUMMARY", phase, "vs", REF.name, "equal cached", n, "identical", same, "unequal cached", unequal, flush=True)
            ref_differ += (n - same) + unequal
    if differ or cached_differ or ref_differ:
        (out / "DIFFER").write_text(f"{differ} {cached_differ} {ref_differ}\n")
    (out / "diagnostics.json").write_text(reuse.get_text(url, "/diagnostics"))
    print("DONE", flush=True)
