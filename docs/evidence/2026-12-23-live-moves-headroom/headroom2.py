"""Adds: learned placement as the start, eight streams (32 rows), and a 2048-row prompt chunk with the published fits."""
import sys, io, contextlib
src = open("headroom.py").read().split("W = float(sys.argv[1])")[0]
with contextlib.redirect_stdout(io.StringIO()): exec(src)
for h in range(3):
    b = [(int(k["routes"]), float(k["helper_gpu_us"])) for k in (dict(zip(p[::2], p[1::2])) for p in (l.strip().split(",")[1:] for l in open(glob.glob(f"helper{h}-2026*.log")[0]) if l.startswith("TRACE,"))) if k["rows"] == "64"]
    a = np.array(b); print("helper", h, "64-row requests:", len(a), "routes median %d, time median %.0f us" % tuple(np.median(a, 0)))
    x, y = np.median(a, 0); c = np.arange(2049.0); lo = cost[h][40]
    curve = np.where(c <= 40, np.interp(c, np.arange(41), cost[h]), lo + (c - 40) * max(0, (y - lo) / max(x - 40, 1)))
    globals().setdefault("wide", []).append(curve)
def dr(p, rows, n):
    q = np.log(np.maximum(p, 1e-12)); g = q + rng.gumbel(size=(n * rows, 512)); return np.argpartition(-g, 10, 1)[:, :10].reshape(n, rows * 10)
def ms(m, D, curves):
    return sum(np.max([curves[h][(m[l][D[i]] == h).sum(1)] for h in range(3)], 0).mean() for i, l in enumerate(REM)) / 1000
fit = [(560, .24), (560, .24), (1700, 1.91)]            # us, us a route: 2026-12-16 tail-share evidence, older kernels
def chunk(m, p):
    r = np.stack([(p * (m == h)).sum(1) for h in range(3)], 1)[REM] / p.sum(1)[REM, None] * 20480
    t = np.stack([np.where(r[:, h] > 0.5, a + b * r[:, h], 0) for h, (a, b) in enumerate(fit)], 1); return t.max(1).sum() / 1000
full = load("learned/mix.hot-first"); learned = helpers_only(full.max() - full)
print("learned map differs from today's owner for", int(((learned != own) & helper).sum()), "helper experts")
print(f"\n{'phase':9s} | 4 rows: today learned best | 32 rows: today learned best | 2048-row chunk: today learned best  (ms the slowest helper computes; best = helper moves, 10 s window known in advance)")
W = 10
for name, v in ph.items():
    if not name.endswith("_B"): continue
    out = []; a = v["phase"]
    while a + W <= v["end"] + 1:
        j, k = (min(np.searchsorted(ts, x), len(ts) - 1) for x in (a, a + W)); now = C[k] - C[j]; a += W
        if now.sum() < 1e5: continue
        P = [now[l] / now[l].sum() for l in REM]; D4 = [dr(p, 4, 300) for p in P]; D32 = [dr(p, 32, 60) for p in P]; best = helpers_only(now)
        out.append([f(m) for f in (lambda m: ms(m, D4, cost), lambda m: ms(m, D32, wide), lambda m: chunk(m, now)) for m in (own, learned, best)])
    m = np.mean(out, 0); print(f"{name:9s} | " + " | ".join(" ".join(f"{x:8.2f}" for x in m[i:i+3]) for i in (0, 3, 6)))
