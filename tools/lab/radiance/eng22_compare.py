"""Offline ENG22 comparisons of greedy traces and raw completions (NumPy)."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from lab.radiance.eng22_law import END, LOADS, OPENINGS, WIDTH


def first_flip(left, right):
    """Keep common-prefix changes separate from gaps between competing ids."""
    shared = []
    for pos, ((x, a), (y, b)) in enumerate(zip(left, right), 1):
        p, q = dict(a), dict(b)
        if x != y:
            gaps = [abs(scores[x] - scores[y]) if x in scores and y in scores else None
                    for scores in (p, q)]
            return shared, dict(position=pos, ids=[x, y], gaps=gaps)
        shared.append(abs(p[x] - q[x]))
    if len(left) != len(right):
        return shared, dict(position=len(shared) + 1, ids=[], gaps=[None, None])
    return shared, None


def greedy_summary(arms):
    traces = {}
    for arm, records in enumerate(arms):
        for record in records:
            for row in record["rows"]:
                # Ignore the wraparound fillers in the last full batch.
                traces.setdefault((arm, record["load"], row["prompt"]), row["trace"])
    expected = set(itertools.product(range(3), LOADS, range(WIDTH)))
    if set(traces) != expected:
        raise ValueError("missing or unexpected greedy probe")
    result = {}
    for name, pairs in (
        ("cross_load", [((a, n), (a, m)) for a in (0, 1)
                        for n, m in itertools.combinations((1, 4, 8), 2)]),
        ("repeat", [((0, n), (1, n)) for n in LOADS]),
        ("candidate", [((a, n), (2, n)) for a in (0, 1) for n in LOADS]),
    ):
        changes, flips, medians = [], [], []
        for a, b in pairs:
            for i in range(WIDTH):
                prefix, flip = first_flip(traces[*a, i], traces[*b, i])
                changes.extend(prefix)
                if prefix:
                    medians.append(float(np.median(prefix)))
                if flip:
                    flips.append(dict(left=a, right=b, prompt=i, **flip))
        gaps = [v for f in flips for v in f["gaps"] if v is not None]
        result[name] = dict(streams=len(pairs) * WIDTH, flips=flips,
                            missing=sum(None in f["gaps"] for f in flips),
                            max_gap=max(gaps, default=None), shared=len(changes),
                            prefix_quantiles=np.quantile(changes, [.5, .95, .99, 1]).tolist()
                            if changes else [], median_stream=np.median(medians).item() if medians else None)
    return result


def samples(records, arm, n):
    data = {}
    for record in records:
        for row in record["rows"]:
            key = row["seed"] - 1 - 4000 * arm
            if not 0 <= key < n * len(OPENINGS) or key % len(OPENINGS) != row["prompt"] or key in data:
                raise ValueError("unmatched prompt or duplicate seed")
            ids = row["ids"]
            if len(ids) > 24 or (len(ids) < 24 and row["finish"] != "stop"):
                raise ValueError("bad completion length")
            data[key] = (ids + [END] * 9)[:9]
    if len(data) != n * len(OPENINGS):
        raise ValueError("missing samples")
    return np.array([data[i] for i in range(len(data))]).reshape(n, len(OPENINGS), 9).transpose(1, 0, 2)


def entropy(column):
    _, counts = np.unique(column, return_counts=True)
    p = counts / counts.sum()
    return float(-p @ np.log2(p))


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def distances(pool, draws, rng):
    """TV for 8 token and 8 adjacent-pair histograms, shuffling whole replies."""
    n = len(pool) // 2
    cells = [pool[:, j:j+1] for j in range(1, 9)] + [pool[:, j-1:j+1] for j in range(1, 9)]
    result = np.empty((draws + 1, len(cells)))
    columns = []
    for cell in cells:
        _, codes, counts = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
        columns.append((codes.reshape(-1), counts))
    for start in range(0, draws + 1, 100):
        size = min(100, draws + 1 - start)
        take = rng.permuted(np.broadcast_to(np.arange(2*n), (size, 2*n)), axis=1)[:, :n]
        if start == 0:
            take[0] = np.arange(n)
        for j, (codes, counts) in enumerate(columns):
            index = codes[take] + len(counts) * np.arange(size)[:, None]
            hist = np.bincount(index.ravel(), minlength=size * len(counts)).reshape(size, -1)
            result[start:start+size, j] = np.abs(2 * hist - counts).sum(axis=1) / (2 * n)
    return result


def sample_summary(arms, n, draws=10000):
    rng = np.random.default_rng(2201)
    arrays = [samples(records, arm, n) for arm, records in enumerate(arms)]
    bits = [[[entropy(c) for c in prompt.T[1:]] for prompt in arm] for arm in arrays]
    out = dict(entropy=bits, seeds=n, draws=draws)
    for a, b in itertools.combinations(range(3), 2):
        tv = np.hstack([distances(np.vstack([x, y]), draws, rng)
                        for x, y in zip(arrays[a], arrays[b])])
        p = (1 + (tv[1:] >= tv[0]).sum(axis=0)) / (draws + 1)
        adjusted = holm(p)
        # Smallest observed TV on the 1/n grid clearing the first Holm cutoff.
        tail = int(.05 * (draws + 1) / len(p))
        cutoff = np.partition(tv[1:], -tail, axis=0)[-tail] + 1/n
        mean = tv.mean(axis=1)
        out[f"{a}-{b}"] = dict(mean=float(mean[0]), upper95=float(np.quantile(mean[1:], .95)),
                               tv=tv[0].tolist(), p=p.tolist(), holm=adjusted.tolist(),
                               critical_tv=cutoff.tolist(), rejected=np.flatnonzero(adjusted <= .05).tolist())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["greedy", "sample"])
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, choices=[200, 1000], default=200)
    args = parser.parse_args()
    arms = [[], [], []]
    models = set()
    for path in args.files:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            models.add(row["model"])
            if row["arm"] not in range(3):
                raise ValueError("bad arm")
            arms[row["arm"]].append(row)
    if len(models) != 1:
        raise ValueError("expected one model")
    out = greedy_summary(arms) if args.mode == "greedy" else sample_summary(arms, args.seeds)
    out["unspec"] = [sum(r["stats"]["rows_unspec"] for r in records) for records in arms]
    out["drafts_per_row"] = [
        sum(r["stats"]["proposed"] for r in records)
        / sum(r["stats"]["positions"][0]["reached"] for r in records) for records in arms]
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
