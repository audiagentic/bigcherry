"""variants.py RUN...: per (convo, turn), the distinct replies across all passes of the runs, and who gave each."""
import json, sys, collections, hashlib
G = collections.defaultdict(lambda: collections.defaultdict(list)); prompts = {}; total = 0
for r in sys.argv[1:]:
    for x in map(json.loads, open(r + "/replies.jsonl")):
        k = (x["convo"], x["turn"]); total += 1
        assert prompts.setdefault(k, x["prompt"]) == x["prompt"]
        G[k][tuple(x["reply"])].append((r, x["phase"], x["cached"]))
many = {k: v for k, v in G.items() if len(v) > 1}
print("rows", total, "| (convo,turn) cells", len(G), "| cells with more than one reply", len(many))
for k, v in sorted(many.items()):
    ranked = sorted(v.items(), key=lambda kv: -len(kv[1]))
    common = ranked[0][0]
    print(f"c{k[0]} t{k[1]}: {len(ranked)} distinct; common x{len(ranked[0][1])}; cached {sorted({w[2] for kv in ranked for w in kv[1]})}")
    for reply, who in ranked[1:]:
        d = next(i for i, (a, b) in enumerate(zip(reply, common)) if a != b)
        print(f"    alt {hashlib.sha1(str(reply).encode()).hexdigest()[:8]} first_diff {d}: " + ", ".join(f"{r} {p}" for r, p, _ in who))
