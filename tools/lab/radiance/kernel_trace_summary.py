"""Per-kernel summary of a rocprofv3 kernel trace: count, median device time, median idle gap before it on its queue, launch geometry.

    kernel_trace_summary.py TRACE_kernel_trace.csv [--top 25] [--match SUBSTRING]

For the helper's private lane under rocprofv3 (tools/lab/radiance/fn-profile.sh --max-tokens 300, one trace per helper): the lane's GEMV, quant and
reduce kernels with grid, workgroup, LDS, scratch and registers, to set against the native pass's dispatch stamps (aql_stamp_summary.py).
"""
import argparse
import csv
import heapq
import re
import statistics as st
import sys
from collections import defaultdict


def exclusive_costs(rows):
    """Assign each busy nanosecond to the earliest completing active dispatch."""
    costs = [0] * len(rows)
    active = []
    last = 0
    for lo, hi, i in sorted((lo, hi, i) for i, (hi, lo, _) in enumerate(rows)):
        while active and active[0][0] <= lo:
            stop, owner = heapq.heappop(active)
            costs[owner] += stop - last
            last = stop
        if active:
            costs[active[0][1]] += lo - last
        last = lo
        heapq.heappush(active, (hi, i))
    while active:
        stop, owner = heapq.heappop(active)
        costs[owner] += stop - last
        last = stop
    return costs


def replay(queues, exchange, match, ranks, start=0, end=None):
    """Attribute overlapping intervals in completion order, then replay complete stretches.

    The first rank defines the time window. Pair exchanges across the entire trace before
    filtering so a late arrival on another rank cannot shift the pairing by one.
    """
    events = defaultdict(list)
    for (agent, _), rows in queues.items():
        for row in rows:
            lo, hi = int(row["Start_Timestamp"]), int(row["End_Timestamp"])
            if hi < lo:
                raise ValueError("negative dispatch duration")
            events[agent].append((hi, lo, row["Kernel_Name"]))
    if len(events) < 2 or not ranks or not set(ranks) <= events.keys():
        raise ValueError("select at least one recorded rank from a multi-rank trace")
    agents = sorted(events)
    cuts = {}
    for agent, rows in events.items():
        cuts[agent] = []
        pending = []
        rows.sort()
        for (hi, lo, name), cost in zip(rows, exclusive_costs(rows), strict=True):
            if exchange.search(name):
                cuts[agent].append((name, lo, hi, cost, pending))
                pending = []
            else:
                pending.append((name, cost))
    reference = cuts[agents[0]]
    for agent in agents[1:]:
        if [r[0] for r in cuts[agent]] != [r[0] for r in reference]:
            raise ValueError(f"exchange sequence differs on {agent}")
    times = {agent: defaultdict(list) for agent in agents}
    base = trial = stretches = 0
    for i in range(1, len(reference)):
        if reference[i - 1][2] < start or (end is not None and reference[i][2] > end):
            continue
        stretches += 1
        before, after = [], []
        for agent in agents:
            name, _, _, cost, rows = cuts[agent][i]
            times[agent][name].append(cost)
            total = saving = 0
            for symbol, ns in rows:
                times[agent][symbol].append(ns)
                total += ns
                if agent in ranks and match in symbol:
                    saving += ns / 2
            before.append(total)
            after.append(total - saving)
        base += max(before)
        trial += max(after)
    if not stretches:
        raise ValueError("need at least two matching exchange boundaries in the window")
    return stretches, base, trial, times


def show_replay(result):
    stretches, base, trial, times = result
    print(f"{stretches} stretches, compute {base / 1e6:.3f} ms, "
          f"halving selected kernels saves {(base - trial) / 1e6:.3f} ms", file=sys.stderr)
    out = csv.writer(sys.stdout)
    out.writerow(["agent", "calls", "median_us", "total_ms", "busy_pct", "kernel"])
    for agent, rows in times.items():
        total = sum(map(sum, rows.values()))
        for name, costs in sorted(rows.items(), key=lambda item: -sum(item[1])):
            out.writerow([agent, len(costs), st.median(costs) / 1000, sum(costs) / 1e6,
                          round(100 * sum(costs) / total, 5) if total else 0, name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--match", default="")
    ap.add_argument("--exchange", type=re.compile, help="Replay between matching collective symbols (regex)")
    ap.add_argument("--rank", action="append", help="Agent_Id to accelerate in replay, repeat for several")
    ap.add_argument("--start-ns", type=int, default=0)
    ap.add_argument("--end-ns", type=int)
    a = ap.parse_args()
    if a.exchange and (not a.match or not a.rank):
        ap.error("replay needs --match and at least one --rank")
    if not a.exchange and (a.rank or a.start_ns or a.end_ns is not None):
        ap.error("rank and window selection require --exchange")
    queues = defaultdict(list)
    with open(a.trace, newline="") as trace:
        for r in csv.DictReader(trace):
            if r.get("Kind", "KERNEL_DISPATCH") == "KERNEL_DISPATCH":
                queues[(r["Agent_Id"], r["Queue_Id"])].append(r)
    if a.exchange:
        try:
            show_replay(replay(queues, a.exchange, a.match, a.rank, a.start_ns, a.end_ns))
        except ValueError as exc:
            ap.error(str(exc))
        return
    dur, gap, geo = defaultdict(list), defaultdict(list), {}
    for rows in queues.values():
        rows.sort(key=lambda r: int(r["Start_Timestamp"]))
        prev_end = None
        for r in rows:
            name = r["Kernel_Name"]
            s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
            dur[name].append((e - s) / 1000)
            if prev_end is not None:
                gap[name].append((s - prev_end) / 1000)
            prev_end = e
            geo.setdefault(name, "grid {}x{}x{} wg {}x{}x{} lds {} scratch {} vgpr {} sgpr {}".format(
                r.get("Grid_Size_X", "?"), r.get("Grid_Size_Y", "?"), r.get("Grid_Size_Z", "?"),
                r.get("Workgroup_Size_X", "?"), r.get("Workgroup_Size_Y", "?"), r.get("Workgroup_Size_Z", "?"),
                r.get("LDS_Block_Size", "?"), r.get("Scratch_Size", "?"), r.get("VGPR_Count", "?"), r.get("SGPR_Count", "?")))
    names = [n for n in dur if a.match in n]
    for n in sorted(names, key=lambda n: -sum(dur[n]))[: a.top]:
        g = f"{st.median(gap[n]):6.1f}" if gap[n] else "     -"
        print(f"n={len(dur[n]):6d} dur p50 {st.median(dur[n]):8.1f} us  gap p50 {g} us  {geo[n]}\n     {n[:150]}")


if __name__ == "__main__":
    main()
