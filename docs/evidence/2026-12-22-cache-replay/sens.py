import csv, sys
sys.path.insert(0, ".")
import sim
real = list(csv.DictReader(open("table.csv")))
def best(sh, x):
    return min(float(r["reprefill_pct"]) for r in real if r["shape"] == sh and float(r["host_x"]) == x and r["refused_pass"] == "1")
print("newest-k sensitivity: worst last-3 broken % over all cells, and cells whose re-prefill is worse than the better real method")
for k in (0, 1, 2, 3, 4, 6, 10):
    worst, worse = {}, []
    for sh, (shared, steps) in sim.shapes().items():
        for x in (0.25, 0.5, 1.0, 2.0):
            r, b, s, t = sim.run(shared, steps, sim.combined(k=k), int(sim.V * (0.75 + x)), 1, 0.0)
            worst[sh] = max(worst.get(sh, 0), b)
            if r > best(sh, x) + 0.05:
                worse.append("%s %.2f %.1f>%.1f" % (sh, x, r, best(sh, x)))
    print(k, " ".join("%s=%.0f" % kv for kv in worst.items()), "| worse:", "; ".join(worse) or "none")
