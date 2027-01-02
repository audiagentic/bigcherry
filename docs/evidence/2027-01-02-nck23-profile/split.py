"""Steady per-step split from a --profile-ops log: last cumulative table minus the first, per rank.
Steps = trunk logits_gemm calls in the difference (one a step)."""
import re, sys
from collections import defaultdict
HEAD = re.compile(r"per-op timing, rank (\d+)")
tables = defaultdict(list)
rank = None
for line in open(sys.argv[1], errors="replace"):
    if m := HEAD.match(line):
        rank = int(m[1]); tables[rank].append(defaultdict(lambda: [0, 0.0, 0.0])); continue
    f = line.split()
    if rank is None or len(f) < 8 or f[3] != "dev" or not f[0].isdigit() or " #" not in line:
        continue
    op = f[6]; tail = line.split(op, 1)[1].strip()
    t = tables[rank][-1][(op, tail)]
    t[0] += int(f[0]); t[1] += float(f[1]); t[2] += float(f[5]) * int(f[0])
delta = {}
for r, ts in tables.items():
    d = {}
    for k, v in ts[-1].items():
        a = ts[0].get(k, [0, 0.0, 0.0])
        if v[0] - a[0] > 0:
            d[k] = [v[i] - a[i] for i in range(3)]
    delta[r] = d
steps = sum(v[0] for (op, tail), v in delta[0].items() if op == "logits_gemm" and "mtp." not in tail)

def kind(op, tail):
    if op.startswith(("all_reduce", "all_gather", "ar_")): return "exchange+wait"
    if "mtp." in tail: return "drafter (named weights)"
    if op.startswith("moe_gemm"): return "expert GEMMs"
    if op.startswith(("router", "moe_")) or "ffn_latent" in tail: return "router, latent, scatter, gather"
    if "gdp" in op or "gdp_" in tail or op.startswith(("attn", "kv_", "rope")): return "mixers (GDP, attention)"
    if "shexp" in tail: return "shared expert"
    if op.startswith(("wres", "rmsnorm")) or "norm" in op: return "residual reads/writes, norms"
    return "other"

print(f"steps in window: {steps}; table dumps per rank: {[len(t) for t in tables.values()]}")
res = {r: defaultdict(float) for r in delta}
calls = {r: [0, 0, 0.0] for r in delta}
for r, d in delta.items():
    for (op, tail), (n, ms, gap) in d.items():
        k = kind(op, tail); res[r][k] += ms / steps
        calls[r][1 if k == "exchange+wait" else 0] += n
        calls[r][2] += gap / 1000 / steps
names = sorted({k for r in res for k in res[r]}, key=lambda k: -res[0][k])
print("ms a step".ljust(36) + "".join(f"rank{r}".rjust(9) for r in sorted(res)))
for k in names:
    print(k.ljust(36) + "".join(f"{res[r][k]:9.2f}" for r in sorted(res)))
print("sum of op time".ljust(36) + "".join(f"{sum(res[r].values()):9.2f}" for r in sorted(res)))
print("idle before launches".ljust(36) + "".join(f"{calls[r][2]:9.2f}" for r in sorted(res)))
print("launches a step (no exchange)".ljust(36) + "".join(f"{calls[r][0]/steps:9.0f}" for r in sorted(res)))
print("exchanges a step".ljust(36) + "".join(f"{calls[r][1]/steps:9.1f}" for r in sorted(res)))
# per exchange shape: the rank that waits least is the nearest thing to the transfer itself
floor = defaultdict(float); per = defaultdict(dict); ncalls = {}
for r, d in delta.items():
    for (op, tail), (n, ms, _) in d.items():
        if kind(op, tail) == "exchange+wait":
            per[(op, tail)][r] = ms / n; ncalls[(op, tail)] = n / steps
print(f"transfer floor, ms a step: {sum(min(v.values()) * ncalls[k] for k, v in per.items()):.2f} over {len(per)} shapes")
for k, v in sorted(per.items(), key=lambda kv: -max(kv[1].values()) * ncalls[kv[0]])[:6]:
    print("  ", k[0], k[1][:60], f"{ncalls[k]:.1f}/step", " ".join(f"r{r}={1000*v[r]:.1f}us" for r in sorted(v)))
print("\n'other' on rank0, ms a step:")
o = defaultdict(float)
for (op, tail), (n, ms, _) in delta[0].items():
    if kind(op, tail) == "other": o[op + " " + (tail.split()[-1] if " #" in tail else "")] += ms / steps
for k, v in sorted(o.items(), key=lambda s: -s[1])[:14]: print(f"  {v:.2f} {k[:90]}")
ids = lambda tail: int(re.findall(r"#(\d+)", tail)[-1])
ex = {r: [v[1] / v[0] for (op, tail), v in sorted(((k, v) for k, v in d.items() if kind(*k) == "exchange+wait"), key=lambda kv: ids(kv[0][1]))] for r, d in delta.items()}
cn = {r: [v[0] for (op, tail), v in sorted(((k, v) for k, v in d.items() if kind(*k) == "exchange+wait"), key=lambda kv: ids(kv[0][1]))] for r, d in delta.items()}
print("exchange rows per rank", [len(ex[r]) for r in sorted(ex)], "same call counts in order:", cn[0] == cn[1] == cn[2])
if cn[0] == cn[1] == cn[2]:
    n = [c / steps for c in cn[0]]
    print(f"transfer floor (least-waiting rank at each exchange): {sum(min(ex[r][i] for r in ex) * n[i] for i in range(len(n))):.2f} ms a step")
    for r in sorted(ex): print(f"  rank{r} waits beyond it: {sum((ex[r][i] - min(ex[x][i] for x in ex)) * n[i] for i in range(len(n))):.2f} ms a step")
