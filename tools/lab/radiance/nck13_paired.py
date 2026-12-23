"""Compare recorded Nano distributions to a common anchor without rerunning the GPUs.

Both sides use FP16 tails with the exact recorded FP32 top entries restored.
The approved NCK07 comparison uses the native trunk as the common reference.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np


class Recording:
    def __init__(self, path: Path):
        self.meta = m = json.loads((path / "kld.json").read_text())
        n, v, k = m["rows"], m["n_vocab"], m["top"]
        if m["format"] != "radiance-kld-1" or not (n > 0 and 1 <= k <= v):
            raise ValueError("invalid full vocabulary dimensions")
        start = 0
        tokens = 0
        for doc in m["docs"]:
            size = doc["tokens"]
            if doc["row0"] != start or not 0 <= doc["score_from"] < size - 1:
                raise ValueError("invalid document offsets")
            start += size - 1 - doc["score_from"]
            tokens += size
        if start != n:
            raise ValueError("incorrect row count")

        def read(name, dtype, *shape):
            f = path / name
            if f.stat().st_size != np.prod(shape) * np.dtype(dtype).itemsize:
                raise ValueError(f"wrong size for {name}")
            return np.memmap(f, dtype=dtype, mode="r", shape=shape)

        self.tokens = read("tokens.i32", "<i4", tokens)
        self.tail = read("logp.f16", "<f2", n, v)
        self.nll = read("rows.f32", "<f4", n, 2)[:, 0].astype(float)
        top = read("top.bin", [("id", "<i4"), ("lp", "<f4")], n, k)
        self.ids, self.lp = top["id"], top["lp"]
        if not (
            ((self.tokens >= 0) & (self.tokens < v)).all()
            and np.isfinite(self.nll).all()
            and np.isfinite(self.lp).all()
            and (np.diff(self.lp, axis=1) <= 0).all()
            and ((self.ids >= 0) & (self.ids < v)).all()
            and (np.diff(np.sort(self.ids, axis=1), axis=1) > 0).all()
        ):
            raise ValueError("invalid token, likelihood or top entry")

    def rows(self, span):
        logp = self.tail[span].astype(float)
        np.put_along_axis(logp, self.ids[span], self.lp[span], axis=1)
        if not np.isfinite(logp).all():
            raise ValueError("nonfinite log probability")
        total = np.exp(logp).sum(axis=1, keepdims=True)
        if not np.allclose(total, 1, atol=0.005):
            raise ValueError("incorrect probability mass")
        return logp - np.log(total)


def score(p: Recording, q: Recording):
    for key in ("corpus_fnv1a64", "n_vocab", "docs", "rows", "top"):
        if p.meta[key] != q.meta[key]:
            raise ValueError(f"incompatible {key}")
    if not np.array_equal(p.tokens, q.tokens):
        raise ValueError("token mismatch")
    n = p.meta["rows"]
    kl = np.empty(n)
    for start in range(0, n, 16):
        span = slice(start, start + 16)
        lp, lq = p.rows(span), q.rows(span)
        kl[span] = (np.exp(lp) * (lp - lq)).sum(axis=1)
    return kl, p.ids[:, 0] == q.ids[:, 0]


def paired_blocks(docs, baseline, candidate):
    """Paired document bootstrap, weighting selected positions equally."""
    if not 1 <= len(docs) <= 128:
        raise ValueError("expected one to 128 documents")
    x, left = baseline
    y, right = candidate
    rows = np.column_stack((y - x, right.astype(float) - left))
    starts = [d["row0"] for d in docs]
    counts = np.diff([*starts, len(x)])
    totals = np.add.reduceat(rows, starts, axis=0)
    n = len(docs)
    if n <= 6:
        choices = np.array(list(product(range(n), repeat=n)))
    else:
        choices = np.random.default_rng(20261222).integers(n, size=(50000, n))
    samples = totals[choices].sum(axis=1) / counts[choices].sum(axis=1)[:, None]
    limits = np.quantile(samples, [0.025, 0.975], axis=0)
    return {
        "baseline_only": int((left & ~right).sum()),
        "candidate_only": int((right & ~left).sum()),
        "both": int((left & right).sum()),
        "neither": int((~left & ~right).sum()),
        "resamples": len(samples),
        "documents": (totals / counts[:, None]).tolist(),
        "mean_kl_delta": float(rows[:, 0].mean()),
        "mean_kl_ci95": limits[:, 0].tolist(),
        "top1_delta": float(rows[:, 1].mean()),
        "top1_ci95": limits[:, 1].tolist(),
    }


def disagreements(reference, candidate):
    """Separate teacher agreement from predicting the token in the document."""
    # tokens.i32 concatenates complete documents, including their unscored prefixes.
    offset = 0
    targets = []
    for doc in reference.meta["docs"]:
        end = offset + doc["tokens"]
        targets.append(reference.tokens[offset + doc["score_from"] + 1 : end])
        offset = end
    actual = np.concatenate(targets)
    first = reference.ids[:, 0]
    chosen = candidate.ids[:, 0]
    different = first != chosen
    p = np.exp(reference.lp[:, 0].astype(float))
    i = np.flatnonzero(different)
    result = {
        "changed": len(i),
        "reference_hits": int((first == actual).sum()),
        "candidate_hits": int((chosen == actual).sum()),
        "reference_only_hits": int(((first == actual) & different).sum()),
        "candidate_only_hits": int(((chosen == actual) & different).sum()),
        "confidence": [
            {
                "at_least": threshold,
                "positions": int((p >= threshold).sum()),
                "changed": int(((p >= threshold) & different).sum()),
            }
            for threshold in (0.5, 0.75, 0.9)
        ],
    }
    if len(i):
        ranks = reference.ids[i] == chosen[i, None]
        # Fall back to the recorded tail when the chosen token is outside the top k.
        lp = np.where(
            ranks.any(axis=1),
            reference.lp[i, ranks.argmax(axis=1)],
            reference.tail[i, chosen[i]],
        )
        gap = p[i] - np.exp(lp.astype(float))
        worst = int(i[gap.argmax()])
        result.update(
            second_choice=int(ranks[:, 1].sum()) if ranks.shape[1] > 1 else None,
            median_probability_gap=float(np.median(gap)),
            max_probability_gap=float(gap.max()),
            largest_gap_row=worst,
            largest_gap_candidate_hit=bool(chosen[worst] == actual[worst]),
        )
    return result


def passes(paired):
    """A positive KL delta or a negative agreement delta signifies loss."""
    return paired["mean_kl_ci95"][0] <= 0 and paired["top1_ci95"][1] >= 0


def same_model(left, right, root):
    if left == right:
        return True
    if root is None:
        return False
    return (root / left).samefile(root / right)


def compare(
    reference: Path,
    candidate: Path,
    baseline: Path | None = None,
    *,
    gate=False,
    model_root: Path | None = None,
):
    p, q = Recording(reference), Recording(candidate)
    if gate:
        if baseline is None or len(p.meta["docs"]) < 12:
            raise ValueError("gate needs a TP1 control and at least 12 documents")
        if (
            Path(p.meta["model"]).name != "nemochonk-nano-native.rad"
            or Path(q.meta["model"]).name != "nemochonk-nano-iq8r-head.rad"
        ):
            raise ValueError("expected BF16 reference and IQ8R candidate")
    kl, matches = score(p, q)
    result = {
        "reference": p.meta["model"],
        "candidate": q.meta["model"],
        "positions": len(kl),
        "disagreements": disagreements(p, q),
        "mean": float(kl.mean()),
        "p99_9": float(np.quantile(kl, 0.999)),
        "top1": float(matches.mean()),
        "ppl_ratio": float(np.exp((q.nll - p.nll).mean())),
    }

    if baseline is not None:
        b = Recording(baseline)
        if gate and (
            not same_model(b.meta["model"], q.meta["model"], model_root)
            or baseline.samefile(candidate)
        ):
            raise ValueError("expected a separate TP1 recording on the candidate model")
        result["baseline"] = b.meta["model"]
        result["paired"] = paired_blocks(p.meta["docs"], score(p, b), (kl, matches))
        result["within_intervals"] = passes(result["paired"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument(
        "--gate",
        action="store_true",
        help="enforce the approved NCK07 paired intervals",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        help="resolve a relative serving model path against the TP1 recording by file identity",
    )
    args = parser.parse_args()
    report = compare(
        args.reference,
        args.candidate,
        args.baseline,
        gate=args.gate,
        model_root=args.model_root,
    )
    print(json.dumps(report, allow_nan=False))
    if args.gate and not report["within_intervals"]:
        raise SystemExit(1)
