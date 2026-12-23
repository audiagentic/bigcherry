"""RUM57 step 0: how much could a perfect expert placement shorten a Flash-Next decode step? No cards.
Costs: median helper GPU time by routes, from a raw lane trace. Routes: cumulative counts of one recorded run."""
import numpy as np, glob, os, collections, sys
rng = np.random.default_rng(1)
R = "recording/R"; LOCAL = [34, 44, 46, 47]; REM = [l for l in range(49) if l not in LOCAL]
load = lambda p: np.fromfile(p, np.uint32).reshape(128, 512).astype(float)[:49]
S = sorted((float(os.path.basename(p)), p) for p in glob.glob(R + "/heat/*"))
ts = np.array([t for t, _ in S]); C = np.stack([load(p) for _, p in S])
own = np.load("recording/own.npy")
ph = collections.OrderedDict()
for l in open(R + "/phases.log"):
    w = l.split()
    if w[0] in ("phase", "end"): ph.setdefault(w[1], {})[w[0]] = float(w[2])
# ---- cost curves, 4-row requests
cost = []; steps = collections.defaultdict(dict)
for h in range(3):
    by = collections.defaultdict(list)
    for l in open(glob.glob(f"helper{h}-2026*.log")[0]):
        if l.startswith("TRACE,"):
            p = l.strip().split(",")[1:]; k = dict(zip(p[::2], p[1::2]))
            if k["rows"] == "4": by[int(k["routes"])].append(float(k["helper_gpu_us"])); steps[k["enter"]][h] = (int(k["routes"]), float(k["helper_gpu_us"]), float(k["wait_us"]), float(k["local_us"]))
    x = sorted(r for r in by if len(by[r]) >= 20); y = np.maximum.accumulate([np.mean(by[r]) for r in x])
    c = np.interp(np.arange(41), x, y); s = (y[-1] - y[0]) / (x[-1] - x[0])
    for r in range(41):
        if r > x[-1]: c[r] = y[-1] + s * (r - x[-1])
        if r < x[0]: c[r] = max(40, y[0] - s * (x[0] - r)) if h < 2 else y[0]
    c[0] = 0; cost.append(c)
full = [v for v in steps.values() if len(v) >= 2]
act = np.array([max(q[1] for q in v.values()) for v in full]); mod = np.array([max(cost[h][min(q[0], 40)] for h, q in v.items()) for v in full])
wait = np.array([max(q[2] for q in v.values()) for v in full])
print(f"trace check, {len(full)} layer steps: slowest helper measured {act.mean():.1f} us, by the curves {mod.mean():.1f}; engine wait {wait.mean():.1f}")
print("local work before the wait, median us", np.median([q[3] for v in full for q in v.values()]))
# ---- draws: 4 rows of 10 distinct experts
def draws(p, n=300):
    q = np.log(np.maximum(p, 1e-12)); g = q + rng.gumbel(size=(n * 4, 512))
    return np.argpartition(-g, 10, 1)[:, :10].reshape(n, 40)
def step_ms(m, D):
    tot = 0; tail = 0; host = 0
    for i, l in enumerate(REM):
        o = m[l][D[i]]
        t = np.max([cost[h][(o == h).sum(1)] for h in range(3)], 0)
        tot += t.mean(); tail += (o == 2).any(1).mean(); host += (o == -1).mean()
    return tot / 1000, 100 * tail / len(REM), 100 * host / len(REM)
def assign(score, cand, keep_sizes):
    """coldest candidates to the tail, the rest alternately to the XTX pair within each layer, heaviest first to the lighter card"""
    m = np.where(cand, 0, -1).astype(np.int8); idx = np.flatnonzero(cand.ravel()); order = idx[np.argsort(-score.ravel()[idx], kind="stable")]
    nx = keep_sizes[0] + keep_sizes[1]; f = m.ravel(); f[order[nx:]] = 2
    L = np.zeros((49, 2))
    for e in order[:nx]:
        l = e // 512; h = int(L[l, 1] < L[l, 0]); f[e] = h; L[l, h] += score.ravel()[e] + 1e-9
    return f.reshape(49, 512)
sizes = [int((own == h).sum()) for h in range(3)]; helper = own >= 0
canmove = np.ones((49, 512), bool); canmove[LOCAL] = False
def helpers_only(score): return assign(score, helper, sizes)
def anywhere(score):
    s = np.where(canmove, score, -1).ravel(); o = np.argsort(-s, kind="stable")[:737 + sum(sizes)]
    c = np.zeros(49 * 512, bool); c[o[737:]] = True      # the 737 hottest stay on the engine card, as many as the plan reserves
    return assign(score, c.reshape(49, 512), sizes)
W = float(sys.argv[1]) if len(sys.argv) > 1 else 10
print(f"\nwindow {W:.0f} s; expected ms a decode step in which the slowest helper is computing (45 helper layers, 4 rows)")
print(f"{'phase':9s}{'today':>8s}{'best map, helper moves':>24s}{'best map, any card':>20s}{'policy, last window':>21s}{'even split floor':>18s}   tail% today/best  outside% today/any")
allr = []
for name, v in ph.items():
    out = []; a = v["phase"]
    while a + W <= v["end"] + 1:
        i, j, k = (np.searchsorted(ts, x) for x in (a - W, a, a + W)); i, j, k = (min(max(x, 0), len(ts) - 1) for x in (i, j, k))
        now, prev = C[k] - C[j], C[j] - C[i]; a += W
        if now.sum() < 1e5: continue
        D = [draws(now[l] / now[l].sum()) for l in REM]
        base = step_ms(own, D); hm = step_ms(helpers_only(now), D); an = step_ms(anywhere(now), D); pol = step_ms(helpers_only(prev), D)
        out.append([base[0], hm[0], an[0], pol[0], 45 * cost[1][20] / 1000, base[1], hm[1], base[2], an[2]])
    m = np.mean(out, 0); allr += out
    print(f"{name:9s}{m[0]:8.2f}{m[1]:14.2f} ({m[1]-m[0]:+.2f}){m[2]:11.2f} ({m[2]-m[0]:+.2f}){m[3]:12.2f} ({m[3]-m[0]:+.2f}){m[4]:14.2f}     {m[5]:5.0f}/{m[6]:<5.0f}     {m[7]:5.1f}/{m[8]:.1f}")
A = np.array(allr); print("windows", len(A), " helper moves gain, ms: mean %.2f min %.2f max %.2f" % ((A[:,0]-A[:,1]).mean(), (A[:,0]-A[:,1]).min(), (A[:,0]-A[:,1]).max()), "| any card: mean %.2f max %.2f" % ((A[:,0]-A[:,2]).mean(), (A[:,0]-A[:,2]).max()), "| policy: mean %.2f min %.2f max %.2f" % ((A[:,0]-A[:,3]).mean(), (A[:,0]-A[:,3]).min(), (A[:,0]-A[:,3]).max()))
