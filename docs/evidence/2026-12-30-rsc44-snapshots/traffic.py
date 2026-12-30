"""Made-up KV traffic in the RSC67 trace format. Lengths follow known sessions (65K to 400K); no real text.
usage: gen.py agents|mixed|crowd OUT [seed]. Cache sizes are the 27B production layout's."""
import heapq, math, random, sys
kind, out, seed = sys.argv[1], sys.argv[2], int((sys.argv[3:] or [1])[0])
R = random.Random(seed)
B, V, HMIB, EB, SLOTS = 16, 931504, 0, 802816, 72
HMIB = math.ceil(1.5 * (V // B) * EB / 2**20)
CAP = V + 1.5 * V
class Tree:                      # block numbering as the recorder's
    n = 0
def ln(med, sig, lo, hi): return int(min(hi, max(lo, R.lognormvariate(math.log(med), sig))))
class Conv:
    """keep: tool loops keep the whole reply in the next prompt; chats drop the reasoning, so they branch at the old prompt."""
    def __init__(s, typ, system):
        s.typ, s.turn, s.len, s.tail, s.last = typ, 0, system[1] * B, system[0], -1
        s.limit = {"agent": ln(190e3, .5, 6e4, 4e5), "chat": ln(18e3, 1, 2e3, 1e5), "single": 0, "long": ln(190e3, .35, 1e5, 4e5)}[typ]
        s.first = {"agent": ln(6e3, .8, 500, 4e4), "chat": ln(1500, 1, 50, 2e4), "single": ln(2500, 1, 50, 2e4), "long": ln(60e3, .6, 2e4, 15e4)}[typ]
    def next(s):
        t = s.typ
        add = s.first if not s.turn else {"agent": ln(1500, 1.1, 60, 25e3), "chat": ln(300, 1.1, 20, 8e3), "long": ln(3e3, 1.1, 100, 3e4)}.get(t, 0)
        rep = {"agent": ln(220, .9, 30, 4e3), "chat": ln(900, .7, 60, 6e3), "single": ln(700, .8, 30, 5e3), "long": ln(500, .8, 50, 5e3)}[t]
        return add, rep
    def gap(s): return {"agent": ln(6, 1.2, .5, 600), "chat": ln(150, 1.6, 10, 2e4), "single": 0, "long": ln(240, 1.2, 10, 7200)}[s.typ]
lines, blocks, req = [], 0, 0
def chain(parent, k):
    global blocks
    if k <= 0: return parent
    first = blocks + 1; blocks += k
    return blocks
sysA, sysC = [0, 1500], [0, 120]     # shared beginnings: 24,000 and 1,920 tokens; built by their first user
q, tie = [], 0
def push(t, c):
    global tie
    tie += 1; heapq.heappush(q, (t, tie, c))
setup = {"agents": dict(agent=5), "mixed": dict(agent=2, chat=40), "crowd": dict(long=16, agent=1)}[kind]
hours = {"agents": 6, "mixed": 14, "crowd": 14}[kind]
for typ, n in setup.items():
    for _ in range(n): push(R.uniform(0, 600 if typ != "chat" else 12000), (typ, None))
singles = {"agents": 0, "mixed": 260, "crowd": 60}[kind]
for _ in range(singles): push(R.uniform(0, hours * 3600), ("single", None))
now, step, run, wait, since, lru = 0.0, 0, [], [], 9, []
us = lambda: int(now * 1e6)
def assumed(c):                      # rough guess of what comes back, only to space the steps
    if not c.turn: return 0
    used, seen = 0, set()
    for x, l in reversed(lru):
        if x is c: return c.back if used + l <= CAP * .9 else 0
        if id(x) in seen: continue
        seen.add(id(x)); used += l
    return 0
def arrive(item):
    global req, wait
    typ, c = item
    if c is None:
        base = sysA if typ in ("agent", "long") else sysC
        c = Conv(typ, base); c.sys = base
        if base[0] == 0: c.tail, c.len, c.builds = 0, 0, base
        else: c.builds = None
    add, rep = c.next()
    if c.builds is not None and c.turn == 0:   # the first user writes the shared part
        t = chain(0, c.builds[1]); prompt_blocks_new = c.builds[1]; parent = 0
        c.builds[0] = t; c.tail, c.len = t, c.builds[1] * B
        plen = c.len + add; k = plen // B - c.builds[1]; tail = chain(t, k); wire = (0, c.builds[1] + k)
    else:
        plen = c.len + add; parent = c.tail; depth = c.len // B
        k = plen // B - depth; tail = chain(parent, k); wire = (parent, k)
    if not (wire[1] or wire[0]): wire = (0, 0)
    req += 1
    lines.append(f"A {us()} {step} {req} {plen} {wire[0]} {wire[1]}")
    wait.append(dict(c=c, id=req, p=plen, tail=tail if wire[1] else wire[0], rep=rep))
DEC = 3.6
while (q and q[0][0] < hours * 3600) or run or wait:
    if not run and not wait:
        if not q or q[0][0] >= hours * 3600: break
        now = max(now, q[0][0])
    while q and q[0][0] <= now and q[0][0] < hours * 3600: arrive(heapq.heappop(q)[2])
    while wait and len(run) < 8 and sum(r["p"] + r["rep"] for r in run) + wait[0]["p"] + wait[0]["rep"] < V * .95:
        r = wait.pop(0); r["done"] = min(assumed(r["c"]), (r["p"] - 1) // 64 * 64); r["hit"] = r["done"]; r["out"] = 0.0
        lines.append(f"L {us()} {step} {r['id']} {r['done']} {r['done']}"); run.append(r)
    pre = sorted((r for r in run if r["done"] < r["p"]), key=lambda r: r["p"] - r["done"]); dec = [r for r in run if r["done"] >= r["p"]]
    step += 1
    if pre and (since >= 2 or not dec):
        since, left = 0, 2048
        for r in pre:
            a = min(left, r["p"] - r["done"]); b = r["done"] + a; left -= a
            for pos in list(range((r["done"] // 4096 + 1) * 4096, b + 1, 4096)) + ([(r["p"] - 1) // 64 * 64] if b == r["p"] else []):
                if r["done"] < pos <= b and pos != r.get("s"): lines.append(f"S {us()} {step} {r['id']} {pos}"); r["s"] = pos
            r["done"] = b
            if b == r["p"]: lines.append(f"T {us()} {step} {r['id']}")
            if not left: break
        now += .1 + .72 * (2048 - left) / 2048
    else:
        since += 1; now += .021 + .0013 * len(dec)
        for r in dec:
            r["out"] += DEC
            if r["out"] < r["rep"]: continue
            c, total = r["c"], r["p"] + r["rep"]; k = total // B - r["p"] // B
            end = total // 64 * 64
            if end > r["p"]: lines.append(f"S {us()} {step} {r['id']} {end}")
            t2 = chain(r["tail"], k)
            lines.append(f"F {us()} {step} {r['id']} {total} 3 {r['tail']} {k}")
            keep = c.typ in ("agent",) or R.random() < .3
            c.tail, c.len = (t2, total // B * B) if keep else (r["tail"], r["p"] // B * B)
            c.back = (total if keep else r["p"] - 1) // 64 * 64
            c.turn += 1; lru.append((c, c.len)); run.remove(r)
            if len(lru) > 4000: lru = lru[-2000:]
            if c.typ == "single": continue
            if c.len > c.limit: push(now + ln(60, 1, 5, 1800), (c.typ, None))
            else: push(now + c.gap(), (c.typ, c))
with open(out, "w") as f:
    f.write(f"H 1 block_tokens={B} entry_bytes={EB} vram_entries={V//B} host_mib={HMIB}\nH 1 max_seqs=8 step_tokens=2048 early_publish=1\n"
            f"H 1 method=overlap window=auto\nH 1 state=linear interval=4096 quantum=64 resume=nearest snapshot_slots={SLOTS}\n"
            "H 1 checkpoint_policy=geometric-backoff copy_limit=256 copy_beside=256\n")
    f.write("\n".join(lines) + "\n")
print(kind, "requests", req, "steps", step, "hours", round(now / 3600, 1), "new tokens", blocks * B)
