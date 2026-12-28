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


def summarise(sessions):
    """{(bytes, arm): median over sessions of the session p50 makespan in us}; iteration 0 is warm-up."""
    keys = sorted({(r["bytes"], r["arm"]) for r in sessions[0]})
    return {k: st.median(st.median(r["makespan_us"] for r in rows if (r["bytes"], r["arm"]) == k and r["iter"] > 0)
                         for rows in sessions) for k in keys}


def main(paths):
    med = summarise([load(p) for p in paths])
    print(f"sessions {len(paths)}, all words verified on the card")
    print("| bytes | arm | p50 us | saved against pull us | % |\n|---|---|---:|---:|---:|")
    for (size, arm), us in med.items():
        base = med[(size, "pull")]
        print(f"| {size} | {arm} | {us:.0f} | {base - us:.0f} | {100 * (base - us) / base:.1f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
