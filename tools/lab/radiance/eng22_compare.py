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
        ("all_loads", [((a, n), (a, m)) for a in (0, 1)
                       for n, m in itertools.combinations(LOADS, 2)]),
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
                            max_swing=max((sum(f["gaps"]) for f in flips if None not in f["gaps"]),
                                          default=None),
                            prefix_quantiles=np.quantile(changes, [.5, .95, .99, 1]).tolist()
                            if changes else [], median_stream=np.median(medians).item() if medians else None)
    return result


def margins(reference, trace):
    """Use the reference's top two IDs through the first unequal emitted token."""
    distances = {}
    missing = total = 0
    for i, ((x, a), (y, b)) in enumerate(zip(reference, trace)):
        total += 1
        p, q = dict(a), dict(b)
        u, v = sorted(p, key=p.get, reverse=True)[:2]
        if u not in q or v not in q:
            missing += 1
        else:
            first, second = p[u] - p[v], q[u] - q[v]
            if min(abs(first), abs(second)) < 1:
                distances[i] = abs(first - second)
        if x != y:
            break
    return distances, missing, total


def reference_summary(arms, references):
    if any(r["stats"]["proposed"] or r["load"] != 1 for r in references):
        raise ValueError("reference must run one client without drafting")
    baseline = {x["prompt"]: x["trace"] for r in references for x in r["rows"]}
    traces = {}
    for arm, records in enumerate(arms):
        for record in records:
            for row in record["rows"]:
                key = (arm, record["load"], row["prompt"])
                if key not in traces:
                    traces[key] = margins(baseline[row["prompt"]], row["trace"])
    loads = [load for load in LOADS if load > 1]
    dropped = [np.sum([traces[a, n, i][1:] for n in loads for i in range(WIDTH)], axis=0).tolist()
               for a in range(3)]
    out = dict(missing_and_total=dropped)
    choices = np.random.default_rng(2202).integers(WIDTH, size=(10000, WIDTH))
    for matched in (False, True):
        pairs = []
        for control in range(2):
            pair = []
            for i in range(WIDTH):
                stats = []
                for a, b in ((control, 2), (2, control)):
                    values = []
                    for n in loads:
                        x, y = traces[a, n, i][0], traces[b, n, i][0]
                        entries = [v for k, v in x.items() if not matched or k in y]
                        if not entries:
                            raise ValueError(f"no comparable near ties for prompt {i} at load {n}")
                        values.append(entries)
                    stats.append([np.mean([np.mean(v) for v in values]),
                                  np.quantile(np.concatenate(values), .95)])
                pair.append(stats)
            pairs.append(pair)
        by_prompt = np.mean(pairs, axis=0)
        stock, short = by_prompt.mean(axis=0)
        boot = by_prompt[choices].mean(axis=1)
        ci = np.quantile(boot[:, 1] / boot[:, 0], [.025, .975], axis=0)
        out["matched" if matched else "all"] = dict(
            stock=stock.tolist(), short=short.tolist(), ratio=(short/stock).tolist(),
            interval=ci.tolist(), by_prompt=by_prompt.tolist())
    return out


def samples(records, arm, n, *, offset=0):
    data = {}
    for record in records:
        for row in record["rows"]:
            key = row["seed"] - offset - 1 - 4000 * arm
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


def encode(pool, minimum):
    """One distribution-independent bin map per cell across all available arms."""
    cells = [pool[:, j:j+1] for j in range(1, 9)] + [pool[:, j-1:j+1] for j in range(1, 9)]
    columns = []
    for cell in cells:
        _, codes, counts = np.unique(cell, axis=0, return_inverse=True, return_counts=True)
        codes = codes.reshape(-1)
        columns.append(np.where(counts[codes] >= minimum, codes, -1))
    return np.stack(columns, axis=1)


def power(controls, threshold, upper, repeats=200):
    """Re-split stock replies and inject exact count shifts into their histograms."""
    rng = np.random.default_rng(2210)
    n = len(controls[0][0])
    sizes = [round(n * f) for f in (.02, .05, .10)]
    shifted = []
    targets = 0
    for a, b in zip(*controls):
        pooled = np.vstack([a, b])
        order = rng.permuted(np.broadcast_to(np.arange(2*n), (repeats, 2*n)), axis=1)
        for cell in pooled.T:
            ids, labels, counts = np.unique(cell, return_inverse=True, return_counts=True)
            common = np.flatnonzero((ids != -1) & (counts >= 20))
            common = common[np.argsort(-counts[common], kind="stable")]
            target = common[min(1, len(common)-1)] if len(common) else None
            targets += int(target is not None)
            rows = labels[order[:, :n]]
            trials = []
            for size in sizes:
                moved = rows.copy()
                if target is not None:
                    eligible = rows != target
                    moved[eligible & (eligible.cumsum(axis=1) <= size)] = target
                index = (moved + len(counts) * np.arange(repeats)[:, None]).ravel()
                hist = np.bincount(index, minlength=repeats * len(counts)).reshape(repeats, -1)
                # The other half keeps its original counts.
                original = rows + len(counts) * np.arange(repeats)[:, None]
                before = np.bincount(original.ravel(), minlength=repeats * len(counts)).reshape(repeats, -1)
                trials.append(np.abs(hist + before - counts).sum(axis=1) / (2*n))
            shifted.append(trials)
    tv = np.array(shifted)
    single = (tv >= np.asarray(threshold)[:, None, None] - 1e-12).mean(axis=2)
    return dict(targets=targets, trials=repeats, single_median=np.median(single, axis=0).tolist(),
                single=single.tolist(), widespread=(tv.mean(axis=0) > upper + 1e-12).mean(axis=1).tolist())


def distances(pool, draws, rng, *, first_size=None):
    """TV for 8 token and 8 adjacent-pair histograms, shuffling whole replies."""
    n = len(pool) // 2 if first_size is None else first_size
    m = len(pool) - n
    if min(n, m) < 1:
        raise ValueError("empty permutation group")
    result = np.empty((draws + 1, pool.shape[1]))
    columns = []
    for cell in pool.T:
        _, codes, counts = np.unique(cell, return_inverse=True, return_counts=True)
        columns.append((codes, counts))
    for start in range(0, draws + 1, 100):
        size = min(100, draws + 1 - start)
        take = rng.permuted(np.broadcast_to(np.arange(n+m), (size, n+m)), axis=1)[:, :n]
        if start == 0:
            take[0] = np.arange(n)
        for j, (codes, counts) in enumerate(columns):
            index = codes[take] + len(counts) * np.arange(size)[:, None]
            hist = np.bincount(index.ravel(), minlength=size * len(counts)).reshape(size, -1)
            result[start:start+size, j] = np.abs((n+m) * hist - n * counts).sum(axis=1) / (2*n*m)
    return result


def sample_summary(arms, n, minimum, draws=10000):
    rng = np.random.default_rng(2201)
    arrays = [samples(records, arm, n) for arm, records in enumerate(arms)]
    bits = [[[entropy(c) for c in prompt.T[1:]] for prompt in arm] for arm in arrays]
    mapped = [encode(np.vstack(group), minimum) for group in zip(*arrays)]
    arrays = [np.stack([m[a*n:(a+1)*n] for m in mapped]) for a in range(len(arms))]
    out = dict(entropy=bits, seeds=n, draws=draws, minimum=minimum)
    for a, b in itertools.combinations(range(len(arms)), 2):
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
    stock = out["0-1"]
    out["power"] = power(arrays[:2], stock["critical_tv"], stock["upper95"])
    return out


def replicate_summary(arms):
    """A separate fresh-seed test fixed after Glimmer cell 4 failed."""
    values = []
    for a in (0, 2):
        record, = arms[a]
        first = 20001 + 4000 * a
        rows = record["rows"]
        if (record["model"] != "glimmer" or len(rows) != 4000
                or any(r["prompt"] or r["seed"] != first+i for i, r in enumerate(rows))):
            raise ValueError("wrong replication seeds or prompts")
        values.extend((r["ids"] + [END] * 6)[5] for r in rows)
    tokens = np.asarray(values)
    focus = np.isin(tokens, [24, 26])
    # TV for a binary event is the absolute difference in its proportions.
    tv = distances(np.column_stack([tokens, focus]), 100000, np.random.default_rng(2206))
    p = (1 + (tv[1:] >= tv[0]).sum(axis=0)) / len(tv)
    return dict(counts=focus.reshape(2, -1).sum(axis=1).tolist(), tv=tv[0].tolist(), p=p.tolist())


def permutation_p(stat):
    """Compare to the observed row, allowing for floating-point sums of TVs."""
    return (1 + (stat[1:] >= stat[0] - 1e-12).sum(axis=0)) / len(stat)


def flash_summary(arms):
    """Independent Flash-Next sample, with the stock gate evaluated first."""
    n, draws = 1000, 10000
    if any(len(a) != 1 or a[0]["model"] != "flashnext" or a[0]["stats"]["rows_unspec"]
           for a in arms):
        raise ValueError("need one fully speculative Flash-Next start per arm")
    arrays = [samples(records, arm, n, offset=40000) for arm, records in enumerate(arms)]
    rng = np.random.default_rng(2212)
    control = np.hstack([distances(encode(np.vstack([x, y]), 20), draws, rng)
                         for x, y in zip(*arrays[:2])]).mean(axis=1)
    result = dict(stock_mean=float(control[0]), stock_p=float(permutation_p(control)))
    if result["stock_p"] < .01:
        return dict(result, decision="stock drift")
    # The first n observations are load. The other 2n are pooled stock.
    tables = []
    focus = None
    for i, (a, b, load) in enumerate(zip(*arrays)):
        pool = np.vstack([load, a, b])
        x = np.hstack([encode(pool, 1), encode(pool, 20)])
        if i == 3:
            ids = pool[:, 5]
            x = np.column_stack([x, np.where(np.isin(ids, [279, 264, 13, 11]), ids, END)])
        d = distances(x, draws, rng, first_size=n)
        tables.append(d[:, :32])
        if i == 3:
            focus = d[:, -1]
    joined = np.hstack([np.hstack([t[:, j:j+16] for t in tables]) for j in (0, 16)])
    p = permutation_p(joined)
    adjusted = holm(p)
    means = joined.reshape(draws+1, 2, 64).mean(axis=2)
    mean_p = permutation_p(means)
    focus_p = float(permutation_p(focus))
    rejected = np.flatnonzero(adjusted <= .05)
    fail = len(rejected) or min(mean_p) < .01 or focus_p < .01
    return dict(result, mean=means[0].tolist(), mean_p=mean_p.tolist(),
                focus_tv=float(focus[0]), focus_p=focus_p, tv=joined[0].tolist(),
                p=p.tolist(), holm=adjusted.tolist(), rejected=rejected.tolist(),
                decision="reject" if fail else "pass")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["greedy", "sample", "replicate", "flash"])
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, choices=[200, 1000], default=200)
    parser.add_argument("--minimum", type=int, choices=[1, 20], default=1)
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--reference", type=Path)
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
    if args.mode == "flash":
        out = flash_summary(arms)
    elif args.mode == "replicate":
        if arms[1]:
            raise ValueError("unexpected middle arm")
        out = replicate_summary(arms)
        arms = [arms[0], arms[2]]
    elif args.controls_only:
        if args.mode != "sample" or arms[2]:
            raise ValueError("expected stock samples only")
        arms = arms[:2]
    if args.mode not in ("replicate", "flash"):
        out = (greedy_summary(arms) if args.mode == "greedy"
               else sample_summary(arms, args.seeds, args.minimum))
    if args.reference:
        records = [json.loads(line) for line in args.reference.read_text().splitlines()]
        if args.mode != "greedy" or {r["model"] for r in records} != models:
            raise ValueError("wrong reference")
        out["reference"] = reference_summary(arms, records)
    out["unspec"] = [sum(r["stats"]["rows_unspec"] for r in records) for records in arms]
    out["drafts_per_row"] = [
        sum(r["stats"]["proposed"] for r in records)
        / sum(r["stats"]["positions"][0]["reached"] for r in records) for records in arms]
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
