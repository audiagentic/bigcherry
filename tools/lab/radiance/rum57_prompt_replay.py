"""RUM57. Replay disjoint Flash-Next phases with the historical large-lane fits, without cards."""

import argparse
from pathlib import Path

import numpy as np

LAYERS = [i for i in range(49) if i not in (34, 44, 46, 47)]
FIT = ((560, .24), (560, .24), (1700, 1.91))  # microseconds fixed and per route


def windows(root):
    phases = {}
    for line in (root / "R/phases.log").read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in ("phase", "end"):
            phases.setdefault(fields[1], {})[fields[0]] = float(fields[2])
    files = sorted((root / "R/heat").iterdir(), key=lambda f: float(f.name))
    result = {}
    for key, phase in phases.items():
        # Reject snapshots straddling a traffic change. Five intervals take about ten seconds.
        selected = [f for f in files if phase["phase"] <= float(f.name) <= phase["end"]]
        if len(selected) < 11:
            raise ValueError(f"phase too short: {key}")
        counts = np.stack([np.fromfile(f, "<u4").reshape(128, 512)[:49] for f in selected]).astype(float)
        if np.any(np.diff(counts, axis=0) < 0):
            raise ValueError(f"counter reset in {key}")
        result[key] = [counts[i] - counts[i-5] for i in range(5, len(counts), 5)]
    return result


def ranking(seed, training_counts):
    """Recreate the 128-layer hot-first file used for both card comparisons."""
    counts = np.zeros((128, 512), dtype=np.int64)
    counts[:49] = training_counts
    counts = counts.ravel()
    order = seed.reshape(counts.shape).argsort(kind="stable")
    # Seen experts sort by decreasing count. Unseen experts retain seed order.
    key = np.where(counts > 0, counts.max() - counts, counts.max() + order.argsort())
    movable = np.isin(np.arange(len(counts)) // 512, LAYERS)
    learned_order = np.argsort(key, kind="stable")
    order[movable[order]] = learned_order[movable[learned_order]]
    # Preserve protected positions even at ties by assigning strictly increasing keys.
    rank = np.empty(len(counts), dtype="<u4")
    previous = -1
    for expert, value in zip(order, np.sort(key), strict=True):
        previous = max(previous + 1, int(value))
        rank[expert] = previous
    return rank


def learned(original, counts):
    """Rank the recorded helper pool by past counts. Preserve all three capacities."""
    owners = original.copy().ravel()
    hot = counts.ravel()
    ids = np.flatnonzero(owners >= 0)
    order = ids[np.argsort(-hot[ids], kind="stable")]
    left = [int((owners == h).sum()) for h in (0, 1)]
    loads = np.zeros((49, 2))
    owners[order[sum(left):]] = 2
    for e in order[:sum(left)]:
        layer = e // 512
        h = min((i for i in (0, 1) if left[i]), key=lambda i: (loads[layer, i], -left[i]))
        owners[e] = h
        left[h] -= 1
        loads[layer, h] += hot[e]
    return owners.reshape(original.shape)


def routes(counts, layers=LAYERS):
    rows = counts[layers]
    if np.any(rows.sum(axis=1) == 0):
        raise ValueError("missing layer")
    return rows / rows.sum(axis=1, keepdims=True) * 20480


def layer_ms(owners, q):
    totals = [q[owners == h].sum() for h in range(3)]
    return max(a + b * r if r > .5 else 0 for (a, b), r in zip(FIT, totals)) / 1000


def score(owners, q, layers=LAYERS):
    return sum(layer_ms(owners[layer], row) for layer, row in zip(layers, q))


def exchanges(original, q, layer_cost=None, layers=LAYERS):
    """Order improving same-layer exchanges without looking at the evaluation windows."""
    owners = original.copy()

    def best(i):
        m, row = owners[layers[i]], q[i]
        tail = np.flatnonzero(m == 2)
        if not len(tail):
            return 0, None
        hot = tail[row[tail].argmax()]

        def latency():
            return layer_ms(m, row) if layer_cost is None else layer_cost(i, m, row)

        now = latency()
        choice = (0, None)
        for h in (0, 1):
            ids = np.flatnonzero(m == h)
            if len(ids):
                cold = ids[row[ids].argmin()]
                m[hot], m[cold] = h, 2
                gain = now - latency()
                m[hot], m[cold] = 2, h
                if gain > choice[0]:
                    choice = gain, (hot, cold)
        return choice

    choices = [best(i) for i in range(len(q))]
    while True:
        i = max(range(len(q)), key=lambda j: choices[j][0])
        gain, pair = choices[i]
        if gain <= 1e-4:  # match the review replay's numerical cutoff, not a noise test
            break
        layer = layers[i]
        a, b = pair
        owners[layer, [a, b]] = owners[layer, [b, a]]
        yield layer, a, b
        choices[i] = best(i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--rank", nargs=2, type=Path, metavar=("SEED", "OUTPUT"))
    args = parser.parse_args()
    windows_by_phase = windows(args.recording)
    own = np.load(args.recording / "own.npy").reshape(49, 512)
    training = {k: sum(v) for k, v in windows_by_phase.items() if k.endswith("_A")}
    if args.rank:
        seed, output = args.rank
        with output.open("xb") as f:
            ranking(np.fromfile(seed, "<u4"), sum(training.values())).tofile(f)
    starts = {"seed": own, "code": learned(own, training["code_A"]),
              "mixed": learned(own, sum(training.values()))}
    print("phase start windows static_ms swaps forecast_ms saved_at_4 saved_at_12 saved_at_40 saved_full min_full max_full hindsight_ms")
    for phase, chunks in windows_by_phase.items():
        if not phase.endswith("_B"):
            continue
        past, *future = map(routes, chunks)
        for name, start in starts.items():
            plan = list(exchanges(start, past))
            static = np.array([score(start, w) for w in future])
            savings = []
            for limit in (4, 12, 40, len(plan)):
                m = start.copy()
                for layer, a, b in plan[:limit]:
                    m[layer, [a, b]] = m[layer, [b, a]]
                assert np.array_equal(m < 0, own < 0)
                for h in range(3):
                    assert (m == h).sum() == (own == h).sum()
                    assert np.array_equal((m == h).sum(1), (start == h).sum(1))
                savings.append(static - [score(m, w) for w in future])
            hindsight = []
            for w in future:
                alt = start.copy()
                for layer, a, b in exchanges(start, w):
                    alt[layer, [a, b]] = alt[layer, [b, a]]
                hindsight.append(score(alt, w))
            print(phase, name, len(future), f"{static.mean():.2f}", len(plan),
                  f"{score(start, past)-score(m, past):.2f}",
                  *(f"{s.mean():.2f}" for s in savings),
                  f"{savings[-1].min():.2f}", f"{savings[-1].max():.2f}", f"{np.mean(hindsight):.2f}")


if __name__ == "__main__":
    main()
