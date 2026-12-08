"""ENG14: convert DFlash2 query dumps + matched target draws, then bound tree recall.

Capture is one active sequence, linear DFlash2, greedy target, and unshortened
block. No prompts or prompt identifiers are written by this tool. The selector
uses unary logits AND a context-dependent pairwise correction: unary-only
rankings are a proxy, never an exact DFlash2 tree-policy simulation.
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path

STEP_RE = re.compile(
    r"candidate-recall step=(\d+) seq=(\d+) depth=(\d+) accepted=(\d+) draft=([\d,-]+)"
)
POS_RE = re.compile(
    r"candidate-recall-pos step=(\d+) seq=(\d+) pos=(\d+) draft=(-?\d+) target=(-?\d+)"
)
FILE_RE = re.compile(r"^(\d+)-query-(.*)df_cand\.bin$")
TREE_BUDGETS = (3, 7, 15, 31)


def read_ints(path: Path) -> tuple[int, ...]:
    raw = path.read_bytes()
    if not raw or len(raw) % 4:
        raise ValueError(f"invalid i32 bytes: {path.name}")
    return struct.unpack(f"<{len(raw) // 4}i", raw)


def read_floats(path: Path) -> tuple[float, ...]:
    raw = path.read_bytes()
    if not raw or len(raw) % 4:
        raise ValueError(f"invalid f32 bytes: {path.name}")
    values = struct.unpack(f"<{len(raw) // 4}f", raw)
    if not all(math.isfinite(x) for x in values):
        raise ValueError(f"nonfinite score in {path.name}")
    return values


def read_target_log(path: Path) -> list[dict]:
    events: dict[tuple[int, int], dict] = {}
    positions: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        m = STEP_RE.search(line)
        if m:
            step, seq, depth, acc = map(int, m.group(1, 2, 3, 4))
            draft = [int(x) for x in m[5].split(",")]
            key = (step, seq)
            if key in events or depth < 1 or len(draft) != depth or not 0 <= acc <= depth:
                raise ValueError(f"invalid or duplicate target event: {key}")
            events[key] = {"step": step, "seq": seq, "depth": depth, "accepted": acc, "draft": draft}
        m = POS_RE.search(line)
        if m:
            step, seq, pos, draft, target = map(int, m.groups())
            positions[(step, seq)].append({"position": pos, "draft": draft, "target": target})
    if not events or positions.keys() - events.keys():
        raise ValueError("missing header or unexpected target position records")
    for key, event in events.items():
        rows = sorted(positions[key], key=lambda v: v["position"])
        needed = min(event["depth"], event["accepted"] + 1)
        if [r["position"] for r in rows] != list(range(1, needed + 1)):
            raise ValueError(f"noncontiguous reached positions at {key}")
        for j, row in enumerate(rows):
            if row["draft"] != event["draft"][j]:
                raise ValueError(f"proposal mismatch at {key}:{j}")
            if j < event["accepted"] and row["target"] != row["draft"]:
                raise ValueError(f"incorrect accepted prefix at {key}:{j}")
        event["observed"] = rows
    return sorted(events.values(), key=lambda e: (e["step"], e["seq"]))


def query_dumps(directory: Path, depth: int, topk: int) -> list[dict]:
    out = []
    for path in directory.glob("*-query-*df_cand.bin"):
        m = FILE_RE.fullmatch(path.name)
        if not m:
            continue
        step, scope = int(m[1]), m[2]
        other = path.parent / f"{step}-query-{scope}df_unary.bin"
        tokens = path.parent / f"{step}-query-{scope}dflash_tokens.bin"
        if not other.exists() or not tokens.exists():
            raise ValueError(f"incomplete query triplet for step {step}")
        ids, scores, proposal = read_ints(path), read_floats(other), read_ints(tokens)
        if len(ids) != len(scores) or len(ids) % depth:
            raise ValueError(f"invalid query geometry at step {step}")
        stride = len(ids) // depth
        if not 0 < topk <= stride or len(proposal) < depth:
            raise ValueError(f"invalid query width at step {step}")
        rows = []
        for j in range(depth):
            pairs = [{"token": ids[j * stride + k], "score": scores[j * stride + k]}
                     for k in range(topk)]
            if len({p["token"] for p in pairs}) != len(pairs):
                raise ValueError(f"duplicate candidate at step {step}, position {j}")
            rows.append(pairs)
        out.append({"step": step, "draft": list(proposal[:depth]), "candidates": rows})
    if not out or len({q["step"] for q in out}) != len(out):
        raise ValueError("no query dumps, or multiple scopes/streams for one step")
    return sorted(out, key=lambda q: q["step"])


def assemble(log: Path, directory: Path, depth: int, topk: int) -> list[dict]:
    events = read_target_log(log)
    if any(e["depth"] != depth for e in events):
        raise ValueError("mixed depths in target log")
    queries = query_dumps(directory, depth, topk)
    last_query: dict[int, int] = {}
    result = []
    for event in events:
        matches = [q for q in queries
                   if last_query.get(event["seq"], -1) < q["step"] < event["step"]
                   and q["draft"] == event["draft"]]
        if not matches:
            raise ValueError(f"no earlier matching DFlash2 query for verify step {event['step']}")
        q = matches[-1]
        last_query[event["seq"]] = q["step"]
        rows = []
        for item in event["observed"]:
            j = item["position"] - 1
            rows.append({**item, "candidates": q["candidates"][j]})
        result.append({"step": event["step"], "query_step": q["step"],
                           "seq": event["seq"], "depth": depth, "accepted": event["accepted"],
                           "draft": event["draft"], "positions": rows})
    return result


def validate_step(e: dict) -> None:
    d, a = e["depth"], e["accepted"]
    if not isinstance(d, int) or not isinstance(a, int) or d <= 0 or not 0 <= a <= d:
        raise ValueError("invalid depth or accepted count")
    if len(e["draft"]) != d:
        raise ValueError("draft has wrong width")
    rows = e["positions"]
    if len(rows) != min(d, a + 1):
        raise ValueError("unobserved/off-path position included or reached position missing")
    for j, row in enumerate(rows):
        if row["position"] != j + 1 or row["draft"] != e["draft"][j]:
            raise ValueError("unmatched position or draft")
        if j < a and row["target"] != row["draft"]:
            raise ValueError("accepted position was not target chosen")
        candidates = row["candidates"]
        if not candidates or len({p["token"] for p in candidates}) != len(candidates):
            raise ValueError("candidate list empty or duplicate ids")
        if any(not math.isfinite(p["score"]) for p in candidates):
            raise ValueError("nonfinite candidate scores")


def estimate_tree(e: dict, nodes: int) -> tuple[int, bool]:
    """Greedy chain retained; remaining nodes are on-path alternative leaves.

    This is an observable-prefix proxy. It cannot follow a rescued mismatch
    into another position, since that drafter state was never measured.
    """
    d, a = e["depth"], e["accepted"]
    if nodes < d:
        return min(a, nodes), False
    if a >= d:
        return a, False
    # Rank every alternative leaf from an accepted prefix using unary-only
    # softmax scores. Preserve the original full linear chain.
    heap: list[tuple[float, int, int]] = []
    prefix_p = 1.0
    for j, row in enumerate(e["positions"]):
        scores = [p["score"] for p in row["candidates"]]
        mx = max(scores)
        probs = [math.exp(x - mx) for x in scores]
        z = sum(probs)
        for cand, prob in zip(row["candidates"], probs):
            if cand["token"] != row["draft"]:
                heapq.heappush(heap, (-prefix_p * prob / z, j, cand["token"]))
        for cand, prob in zip(row["candidates"], probs):
            if cand["token"] == row["draft"]:
                prefix_p *= prob / z
                break
        else:
            prefix_p = 0.0
    picked = set()
    for _ in range(min(nodes - d, len(heap))):
        _, pos, token = heapq.heappop(heap)
        picked.add((pos, token))
    row = e["positions"][a]
    rescued = row["target"] != row["draft"] and (a, row["target"]) in picked
    return a + int(rescued), rescued


def analyse(captures: list[Path], step_times: dict[int, float], reference_ms: float) -> dict:
    by_depth: dict[int, list[dict]] = defaultdict(list)
    for source in captures:
        for line in source.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            validate_step(e)
            by_depth[e["depth"]].append(e)
    if 3 not in by_depth or reference_ms <= 0 or step_times.get(3) != reference_ms:
        raise ValueError("a d3 capture and measured d3 reference step time are required")
    reference = sum(e["accepted"] for e in by_depth[3]) / len(by_depth[3])

    def row(name: str, depth: int, accepted: float, steps: int, rescued: int = 0) -> dict:
        arm_ms = step_times.get(depth)
        budget = (reference_ms * ((1.0 + accepted) / (1.0 + reference)) - arm_ms
                  if arm_ms is not None else None)
        return {"name": name, "source_depth": depth, "steps": steps,
                    "expected_accepted_per_step": accepted,
                    "extra_verify_break_even_ms": budget,
                    "rescues_with_unobserved_continuation": rescued,
                    "source_step_ms": arm_ms}

    results = []
    for depth in (3, 7):
        entries = by_depth.get(depth)
        if not entries:
            results.append({"name": f"linear_d{depth}", "unavailable": "no matched d-depth capture"})
            continue
        mean = sum(e["accepted"] for e in entries) / len(entries)
        results.append(row(f"linear_d{depth}", depth, mean, len(entries)))
        for nodes in TREE_BUDGETS:
            predictions = [estimate_tree(e, nodes) for e in entries]
            a = sum(p[0] for p in predictions) / len(predictions)
            results.append(row(f"tree_{nodes}_from_d{depth}", depth, a, len(entries),
                               sum(p[1] for p in predictions)))
    return {"schema": 1, "reference_depth": 3, "reference_step_ms": reference_ms,
                "reference_accepted_per_step": reference, "results": results,
                "assumptions": [
                    "One active sequence, greedy sampling, fixed unshortened linear DFlash2 block.",
                    "Candidate IDs and unary logits come from the immediately preceding matched query; target tokens only from the reached accepted-prefix positions.",
                    "Tree calculation protects the existing linear chain and allocates remaining nodes to unary-score-ranked alternative leaves on the observed path.",
                    "Unary logits omit pairwise selector corrections and do not reproduce the real tree selection policy.",
                    "At the first mismatched token, a selected alternative may rescue one token; no later target-context drafter predictions are observed. This is a censored, conservative one-token rescue proxy, NOT measured tree acceptance or a statistical upper bound.",
                    "Additional verify time is the maximum extra wall time versus the measured source-depth step, holding all other costs fixed. Negative is a deficit; no kernel/runtime correctness or performance is established.",
                ]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    cmd = ap.add_subparsers(dest="mode", required=True)
    a = cmd.add_parser("assemble", help="combine -vv query buffer probe with opt-in target evidence")
    a.add_argument("--log", type=Path, required=True)
    a.add_argument("--dump-dir", type=Path, required=True)
    a.add_argument("--depth", type=int, required=True)
    a.add_argument("--topk", type=int, required=True)
    a.add_argument("--output", type=Path, required=True)
    b = cmd.add_parser("analyse", help="matched-path tree recall proxy and break-even")
    b.add_argument("--capture", type=Path, action="append", required=True)
    b.add_argument("--step-ms", action="append", required=True, metavar="DEPTH=MILLISECONDS")
    b.add_argument("--output", type=Path, required=True)
    opts = ap.parse_args()
    if opts.mode == "assemble":
        if opts.depth <= 0 or opts.topk <= 0:
            ap.error("--depth and --topk must be positive")
        rows = assemble(opts.log, opts.dump_dir, opts.depth, opts.topk)
        opts.output.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    else:
        times: dict[int, float] = {}
        for assignment in opts.step_ms:
            try:
                depth, value = assignment.split("=", 1)
                n, ms = int(depth), float(value)
                if n in times or n <= 0 or not math.isfinite(ms) or ms <= 0:
                    raise ValueError()
                times[n] = ms
            except ValueError:
                ap.error("--step-ms must be a unique positive DEPTH=MILLISECONDS")
        if 3 not in times:
            ap.error("--step-ms 3=MILLISECONDS required")
        report = analyse(opts.capture, times, times[3])
        opts.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
