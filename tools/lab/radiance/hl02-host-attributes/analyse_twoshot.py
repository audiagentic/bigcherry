#!/usr/bin/env python3
"""Summarise HL02 T1 sessions (twoshot_push): per size and arm, the median over sessions of each session's p50 call
time, and what the arm saves against pull at today's shares. Fails on an incomplete session or a wrong word."""
import json
import statistics as st
import sys


def load(path):
    rows, complete = [], False
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if d.get("complete"):
            complete = True
        elif "arm" in d:
            rows.append(d)
    if not complete or any(r["bad"] for r in rows):
        sys.exit(f"{path}: incomplete or wrong words")
    return rows


def check_settings(sessions):
    """One set of settings across every row, and the ready words in the slot: anything else is not a result."""
    seen = {(r["pieces"], r["blocks"], r["ready"], r["push_card"], r["cards_named"]) for rows in sessions for r in rows}
    if len(seen) != 1:
        sys.exit(f"mixed settings: {sorted(seen)}")
    pieces, blocks, ready, push_card, names = seen.pop()
    if ready != "slot":
        sys.exit("--ready host is a diagnostic, not a result")
    shares = {}
    for rows in sessions:
        for r in rows:
            if shares.setdefault(r["arm"], r["shares"]) != r["shares"]:
                sys.exit(f"arm {r['arm']}: mixed shares")
    return f"pieces {pieces}, blocks {blocks}, ready in the slot, push card {push_card}; cards: {names}"


def summarise(sessions):
    """{(bytes, arm): (p50 call us, [p50 us of each card])}: median over sessions of the session p50; iteration 0 is
    warm-up."""
    keys = sorted({(r["bytes"], r["arm"]) for r in sessions[0]})
    out = {}
    for key in keys:
        calls, cards = [], []
        for rows in sessions:
            mine = [r for r in rows if (r["bytes"], r["arm"]) == key and r["iter"] > 0]
            calls.append(st.median(r["makespan_us"] for r in mine))
            cards.append([st.median(r["cards"][c]["us"] for r in mine) for c in range(len(mine[0]["cards"]))])
        out[key] = (st.median(calls), [st.median(v) for v in zip(*cards)])
    return out


def main(paths):
    sessions = [load(p) for p in paths]
    print(check_settings(sessions))
    med = summarise(sessions)
    print(f"sessions {len(paths)}, all words verified on the card")
    print("| bytes | arm | p50 us | saved against pull us | % | each card p50 us |\n|---|---|---:|---:|---:|---|")
    for (size, arm), (us, cards) in med.items():
        base = med[(size, "pull")][0]
        each = " / ".join(f"{c:.0f}" for c in cards)
        print(f"| {size} | {arm} | {us:.0f} | {base - us:.0f} | {100 * (base - us) / base:.1f} | {each} |")


if __name__ == "__main__":
    main(sys.argv[1:])
