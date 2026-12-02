"""analyze_repeat.py RUN...: every turn of every pass against repeat-1 (tier off) pass A, from replies.jsonl alone."""
import json, sys
def load(r): return {(x["phase"], x["convo"], x["turn"]): x for x in map(json.loads, open(r + "/replies.jsonl"))}
ref = load("repeat-1")
for r in sys.argv[1:]:
    R = load(r); print("==", r, "rows", len(R))
    for p in "AB":
        bad = []
        for (ph, c, t), x in sorted(R.items(), key=lambda kv: (kv[0][2], kv[0][1])):
            if ph != p: continue
            o = ref[("A", c, t)]; assert o["prompt"] == x["prompt"]
            d = next((i for i, (a, b) in enumerate(zip(x["reply"], o["reply"])) if a != b), None)
            if d is not None or x["cached"] != o["cached"]:
                bad.append(f"c{c} t{t} cached {x['cached']}/{o['cached']} first_diff {d} ({x['reply'][d] if d is not None else '-'} vs {o['reply'][d] if d is not None else '-'}) ttft_ms {x['ttft_ms']:.0f}/{o['ttft_ms']:.0f}")
        print(" pass", p, "differs from repeat-1 A:", len(bad)); [print("   ", b) for b in bad]
