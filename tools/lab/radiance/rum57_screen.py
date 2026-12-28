"""RUM57 prompt screen. Use PYTHONPATH=tools with RECORDING SCREEN S1 L1 L2 S3.

SCREEN contains one folder per start with own.npy (effective helper IDs or -1)
and large.json (per workload, rows of helper, layer, enter, wall_ns, rows,
routes, local_us, wait_us and helper_gpu_us). Fit on first starts only.
"""

import argparse
import collections
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from lab.radiance import rum57_prompt_replay as model

layers = [i for i in model.LAYERS if i != 48]  # no full prompt trace for 48


def load(q, k, n):
    raw = json.loads((q / k / "large.json").read_text())
    # rows = chunk, layer, helper, [routes, local, wait, gpu]
    x = np.zeros((13, len(layers), 3, 4))
    for i, layer_id in enumerate(layers):
        by = collections.defaultdict(list)
        for z in raw[n]:
            if z[4] == 2048 and z[1] == layer_id:
                by[z[2]].append(z)
        assert len(by) == 13
        for j, t in enumerate(sorted(by)):
            for h, _, _, _, _, r, a, b, c in by[t]:
                x[j, i, h] = r, a, b, c
    return x


def fit(x):
    curves = []
    for h in range(3):
        pts = x[:, :, h].reshape(-1, 4)
        pts = pts[pts[:, 0] > 0]
        r, y = pts[:, 0], pts[:, 3]
        slope, intercept = np.polyfit(r, y, 1)
        bins = np.array_split(r.argsort(kind="stable"), 16)
        bias = [np.mean(y[i] - intercept - slope * r[i]) for i in bins]
        bend = any(a * b < 0 and max(abs(a), abs(b)) > 100 for a, b in pairwise(bias))
        print(
            h,
            round(float(slope), 4),
            round(intercept),
            "piecewise" if bend else "linear",
            "residuals",
            *[round(b) for b in bias],
        )
        # Monotone fit by pooling adjacent bins that violate increasing cost.
        if bend:
            blocks = []
            for i in bins:
                blocks.append(i)
                while len(blocks) > 1 and y[blocks[-1]].mean() < y[blocks[-2]].mean():
                    blocks[-2:] = [np.concatenate(blocks[-2:])]
            xp = [r[i].mean() for i in bins]
            pred = np.zeros_like(y)
            for block in blocks:
                pred[block] = y[block].mean()
            yp = [pred[i].mean() for i in bins]
            curves.append(lambda v, xp=xp, yp=yp: np.interp(v, xp, yp))
        else:
            curves.append(lambda v, m=slope, b=intercept: b + m * v)
    return curves


def baseline(x, combined=False):
    # Freeze the local window and only the wait not explained by GPU time.
    loc = x[:, :, :, 1].max(2)
    wait = x[:, :, :, 2].max(2)
    gpu = x[:, :, :, 3].max(2)
    if combined:
        # local_us includes the combine wait. Keep only the training
        # remainder fixed when changing the slowest helper's time.
        return np.zeros(loc.shape[1]), (loc + wait - gpu).mean(0)
    residual = np.maximum(0, wait - np.maximum(0, gpu - loc))
    return loc.mean(0), residual.mean(0)


def cost(r, fit, base):
    loc, res = base
    gpu = np.stack(
        [np.where(r[..., h] > 0.5, fn(r[..., h]), 0) for h, fn in enumerate(fit)], -1
    )
    return np.maximum(loc, gpu.max(-1) + res).sum(-1) / 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--combined", action="store_true", help="include helper time inside local_us"
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("screen", type=Path)
    parser.add_argument("starts", nargs=4)
    args = parser.parse_args()
    q = args.screen
    keys = args.starts
    w = model.windows(args.recording)
    labels = ["prose", "code"]
    data = {(k, n): load(q, k, n) for k in keys for n in labels}
    static, learned, _, _ = keys
    for train in (labels, ["code"], ["prose"]):
        print("fit", train)
        f = fit(np.concatenate([data[k, n] for k in [static, learned] for n in train]))
        if len(train) == 2:
            joint = f
        for n in labels:
            if len(train) == 1 and n in train:
                continue
            base = baseline(
                data[static, n] if len(train) == 2 else data[static, train[0]],
                args.combined,
            )
            for k in keys:
                x = data[k, n]
                local = x[:, :, :, 1].max(2).sum(1) / 1000
                observed = local + x[:, :, :, 2].max(2).sum(1) / 1000
                pred = cost(x[:, :, :, 0], f, base)
                print(
                    n,
                    k,
                    "local observed pred",
                    *[round(float(v.mean()), 2) for v in [local, observed, pred]],
                )
    maps = {
        "static": np.load(q / static / "own.npy"),
        "mixed": np.load(q / learned / "own.npy"),
    }
    maps["code"] = model.learned(maps["static"], sum(w["code_A"]))
    for n in (labels + ["other"] if args.combined else labels):
        # No other-language card run. A fixed remainder cancels in
        # differences, so report GPU time alone for that workload.
        base = (
            (np.zeros(len(layers)), np.zeros(len(layers)))
            if n == "other"
            else baseline(data[static, n], args.combined)
        )

        def layer(i, m, row, base=base):
            gpu = max(
                float(fn(row[m == h].sum())) if row[m == h].sum() > 0.5 else 0
                for h, fn in enumerate(joint)
            )
            return max(base[0][i], gpu + base[1][i]) / 1000

        def value(m, v):
            return sum(layer(i, m[layer_id], v[i]) for i, layer_id in enumerate(layers))

        first, *later = [model.routes(c, layers) for c in w[n + "_B"]]
        for name, initial in maps.items():
            plan = list(model.exchanges(initial, first, layer, layers))
            before = np.array([value(initial, v) for v in later])
            print(
                n,
                name,
                "old",
                round(
                    float(np.mean([model.score(initial, v, layers) for v in later])), 2
                ),
                "new",
                round(float(before.mean()), 2),
                "plan",
                len(plan),
                end=" ",
            )
            savings = []
            for limit in [12, 40, len(plan)]:
                m = initial.copy()
                for index, a, b in plan[:limit]:
                    m[index, [a, b]] = m[index, [b, a]]
                savings.append(
                    round(float((before - [value(m, v) for v in later]).mean()), 3)
                )
            print("saved at 12, 40, full", *savings)


if __name__ == "__main__":
    main()
