"""Set model of the replay's traffic: which blocks a policy would keep, with no engine in the way.

Entries are kept once; capacity C = 0.75 * V + H blocks (the scheduler keeps a quarter of VRAM free). Same schedules as
replay.cpp. usable = longest held prefix of a chain, cut back to its last snapshot (--snap blocks)."""
import sys

V = 1024
M = (1 << 64) - 1


class Random:
    def __init__(self, x):
        self.x = x

    def between(self, lo, hi):
        x = self.x
        x ^= (x << 13) & M
        x ^= x >> 7
        x ^= (x << 17) & M
        self.x = x
        return lo + x % (hi - lo + 1)


def shapes():
    out = {}
    shots = [0]

    def shot(steps, n):
        steps.append((False, shots[0], n))
        shots[0] += 1

    steps, length = [], [120] * 5
    for r in range(12):
        for c in range(5):
            if r:
                length[c] += 16
            steps.append((True, c, length[c]))
    out["rotate"] = (0, steps)
    for name, warm in (("long+shorts", 1), ("reused+shorts", 3)):
        steps, n = [], 400
        if warm == 1:
            for r in range(20):
                if r:
                    n += 16
                steps.append((True, 0, n))
                for _ in range(40):
                    shot(steps, 40)
        else:
            for k in range(3):
                if k:
                    n += 16
                steps.append((True, 0, n))
            for _ in range(17):
                for _ in range(40):
                    shot(steps, 40)
                n += 16
                steps.append((True, 0, n))
        out[name] = (0, steps)
    r, length, seen, steps = Random(0x9E3779B97F4A7C15), [240] * 10, [0] * 10, []
    for _ in range(160):
        c = r.between(0, 3) if r.between(0, 9) < 7 else r.between(4, 9)
        if seen[c]:
            length[c] = min(length[c] + 16, 600)
        seen[c] = 1
        steps.append((True, c, length[c]))
    out["agents"] = (200, steps)
    r, length, seen, steps, cur = Random(0x2545F4914F6CDD1D), [150] * 30, [0] * 30, [], 0
    for turn in range(240):
        c = (cur + r.between(0, 3)) % 30 if r.between(0, 9) < 6 else r.between(0, 29)
        if turn % 10 == 9:
            cur += 1
        if seen[c]:
            length[c] = min(length[c] + 10, 400)
        seen[c] = 1
        steps.append((True, c, length[c]))
    out["overflow"] = (0, steps)
    return out


def keys(shared, step):
    visit, c, n = step
    who = ("v", c) if visit else ("o", c)
    return [("s", b) if b < shared else (who, b) for b in range(n)]


def usable(chain, held, snap):
    n = 0
    while n < len(chain) and chain[n] in held:
        n += 1
    return n if n == len(chain) or snap <= 1 else n // snap * snap


def fill(order, cap):
    """Keep chains in the given order, each from its start as far as room lasts; shared blocks count once."""
    held = set()
    for chain in order:
        for k in chain:
            if k not in held:
                if len(held) >= cap:
                    break
                held.add(k)
    return held


class Chains:
    """What a policy knows: every chain seen, when last used, how often it came back."""

    def __init__(self):
        self.at = {}

    def use(self, step, chain, t):
        who = (step[0], step[1])
        back = self.at[who][2] + 1 if who in self.at else 0
        self.at[who] = (t, chain, back)

    def newest(self):
        return sorted(self.at.values(), key=lambda e: -e[0])


def newest_first(st, cap, cur):
    return [e[1] for e in st.newest()]


def returned_first(st, cap, cur):
    a = st.newest()
    return [e[1] for e in a if e[2]] + [e[1] for e in a if not e[2]]


def probation(share):
    """The newest chains up to `share` of the room come first whatever they are; then returned chains; then the rest."""
    def order(st, cap, cur):
        a = st.newest()
        head, used = [], 0
        for e in a:
            if head and used + len(e[1]) > share * cap:
                break
            head.append(e)
            used += len(e[1])
        taken = {id(e) for e in head}
        rest = [e for e in a if id(e) not in taken]
        return [e[1] for e in head] + [e[1] for e in rest if e[2]] + [e[1] for e in rest if not e[2]]
    return order


def long_returned_first(st, cap, cur):
    """Returned chains, then never-returned ones longest first: a long first turn outlives short one-offs."""
    a = st.newest()
    head, rest = a[:1], a[1:]
    return ([e[1] for e in head] + [e[1] for e in rest if e[2]]
            + [e[1] for e in sorted((e for e in rest if not e[2]), key=lambda e: (-len(e[1]), -e[0]))])


def combined(k=None, share=None):
    """The newest chains first (k of them, or as many as fit in `share` of the room), then returned chains by recency,
    then never-returned ones longest first."""
    def order(st, cap, cur):
        a = st.newest()
        head, used = [], 0
        for e in a:
            if k is not None and len(head) >= k:
                break
            if share is not None and head and used + len(e[1]) > share * cap:
                break
            head.append(e)
            used += len(e[1])
        rest = a[len(head):]
        return ([e[1] for e in head] + [e[1] for e in rest if e[2]]
                + [e[1] for e in sorted((e for e in rest if not e[2]), key=lambda e: (-len(e[1]), -e[0]))])
    return order


def run(shared, steps, policy, cap, snap, loan):
    held, st = set(), Chains()
    recent, lost, history, f3, b3, start, tail = [], 0, 0, 0, 0, 0, 0
    nexts = {}
    if policy == "belady":
        for i in range(len(steps) - 1, -1, -1):
            for k in keys(shared, steps[i]):
                nexts.setdefault(k, []).append(i)
    for t, step in enumerate(steps):
        chain = keys(shared, step)
        # expert loans: every third stretch of 20 requests VRAM gives `loan` of itself to the slab
        room = cap - (int(V * loan) if loan and (t // 20) % 3 == 2 else 0)
        last = recent[:3]
        union = {k for c in last for k in c[1]}
        if last and len(union) <= room:
            f3 += 1
            got = [usable(c[1], held, snap) for c in last]
            b3 += any(g < len(c[1]) for g, c in zip(got, last))
            start += any(g <= shared and g < len(c[1]) for g, c in zip(got, last))
        visit, c, n = step
        if visit:
            old = next((x for x in recent if x[0] == c), None)
            if old:
                history += len(old[1])
                lost += len(old[1]) - min(usable(chain, held, snap), len(old[1]))
            recent = [(c, chain)] + [x for x in recent if x[0] != c]
        st.use(step, chain, t)
        if policy == "belady":
            for k in chain:
                nexts[k].pop()
            cand = held | set(chain)
            if len(cand) > room:
                rank = sorted(cand, key=lambda k: (nexts[k][-1] if nexts[k] else 10 ** 9, k[1]))
                cand = set(rank[:room])
            held = cand
        else:
            # nothing comes back that was not held: the new order chooses among held blocks and this request's
            have = held | set(chain)
            order = [c_[:usable(c_, have, 1)] for c_ in policy(st, room, chain)]
            held = fill(order, room)
    pct = lambda a, b: 100.0 * a / b if b else -1.0
    return pct(lost, history), pct(b3, f3), pct(start, f3), pct(b3 - start, f3)


POLICIES = {
    "bound": "belady",
    "newest-whole": newest_first,
    "new3+ret+long": combined(k=3),
    "new4+ret+long": combined(k=4),
    "half+ret+long": combined(share=0.5),
    "quarter+ret+long": combined(share=0.25),
}

if __name__ == "__main__":
    snap = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    loan = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    print("cells: re-prefilled %% / last-3 broken %% (start lost + tail lost) when they fit;  snap=%d loan=%.2f" % (snap, loan))
    print("%-14s %-5s " % ("shape", "host") + " ".join("%-22s" % p for p in POLICIES))
    for name, (shared, steps) in shapes().items():
        for x in (0.25, 0.5, 1.0, 2.0):
            cap = int(V * 0.75 + V * x)
            cells = []
            for p in POLICIES.values():
                r, b, s, tl = run(shared, steps, p, cap, snap, loan)
                cells.append("%.1f/%.0f(%.0f+%.0f)" % (r, b, s, tl))
            print("%-14s %-5.2f " % (name, x) + " ".join("%-22s" % c for c in cells))
