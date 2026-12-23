"""The case live moves are for: the start placement was learned on one kind of traffic and another kind arrives."""
exec(open("headroom2.py").read().split('print("learned map differs')[0])
maps = {"today's list": own}
for k in ("code", "agent", "prose", "mix"):
    f = load(f"learned/{k}.hot-first"); maps["learned " + k] = helpers_only(f.max() - f)
print(f"\n{'start':15s}" + "".join(f"{n:>26s}" for n in ("code_B", "agent_B", "prose_B", "other_B")) + "\n   ms: 4-row decode step / 2048-row chunk; last line: map from the previous 10 s of the same phase")
res = collections.defaultdict(list)
for name in ("code_B", "agent_B", "prose_B", "other_B"):
    v = ph[name]; acc = collections.defaultdict(list); a = v["phase"] + 10
    while a + 10 <= v["end"] + 1:
        i, j, k = (min(np.searchsorted(ts, x), len(ts) - 1) for x in (a - 10, a, a + 10)); now = C[k] - C[j]; prev = C[j] - C[i]; a += 10
        D4 = [dr(now[l] / now[l].sum(), 4, 300) for l in REM]
        for n, m in {**maps, "live, 10 s late": helpers_only(prev)}.items(): acc[n].append((ms(m, D4, cost), chunk(m, now)))
    for n, x in acc.items(): res[n].append(np.mean(x, 0))
for n, x in res.items(): print(f"{n:15s}" + "".join(f"{a:16.2f} /{b:7.1f}" for a, b in x))
