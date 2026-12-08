#!/usr/bin/env python3
"""RAD06/RHP/RAD10: critical-path report from the helpers' TRACE lines (R3_MOE_WORKER_TRACE=N), no profiler.

Each finished request a helper lane prints
    TRACE,lane,L,seq,S,layer,Y,rows,R,routes,K,local_us,A,wait_us,B,helper_gpu_us,C,enter,T,wall_ns,W
where, for one layer of one step,
    local_us      engine clock: publish kernel -> wait kernel entered. This is the publish-to-wait window, not isolated
                  local-expert time: it also holds the rest of the publish path and anything else queued on the engine
                  stream before the wait. The helpers are published one after the other, so their windows differ.
    wait_us       engine clock: wait kernel entered -> this helper's completion seen. The wait kernel looks at the
                  helpers in order, so the second helper's figure includes the first's.
    helper_gpu_us helper clock: its lane's first kernel -> its done word (a duration; never compared with engine ticks).
    enter         the wait kernel's entry tick; both helpers' lines of one layer-step carry the same value.
    wall_ns       the helper host's epoch clock when the line was printed; it places a line in a benchmark round.

Lines are grouped by (layer, enter) because GPU clock ticks are rank-local. Each observed group takes the maximumnwait_us across active helpers, including singleton groups. Use trace_level=1 and logs from one engine session.nNo line does not establish zero wait; the summary covers observed requests, not all layers.nRow bands are not a definitive phase label (small prefill and large decode can share a band).nn  python3 trace_report.py [--small-rows 8] helper0.log helper1.log [...]      (all the logs of one cell)
  python3 trace_report.py --windows pair-001-x/stream-bench.json helper0.log helper1.log
      the same report per stream count: each round of a bigcherry stream-bench record is a window [wall_start_ns,
      wall_end_ns + slack] and a layer-step belongs to the window holding its newest line's wall_ns
"""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from bigcherry.bench.trace_windows import read_steps, window_summary  # noqa: E402


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float('nan')


def stats(name, v):
    return '   %-18s p50 %8.1f  p95 %8.1f  mean %8.1f  sum %12.0f  n %d' % (name, pct(v, .5), pct(v, .95), sum(v) / len(v), sum(v), len(v))


def lane_report(steps, small_rows):
    n_pair = sum(1 for s in steps if s['paired'])
    print('%d layer-steps: %d paired, %d single-helper (other helpers idle or unobserved)' % (len(steps), n_pair, len(steps) - n_pair))
    for lane, sel_all in (('large lane (prefill)', [s for s in steps if s['large']]),
                          ('small lane (decode)', [s for s in steps if not s['large']])):
        if not sel_all:
            continue
        rows = [s['rows'] for s in sel_all]
        print('%s: %d steps, %d paired, %d single; rows a step p50 %d  p95 %d  max %d'
              % (lane, len(sel_all), sum(1 for s in sel_all if s['paired']), sum(1 for s in sel_all if not s['paired']),
                 pct(rows, .5), pct(rows, .95), max(rows)))
        for kind, sel in (('paired', [s for s in sel_all if s['paired']]), ('single', [s for s in sel_all if not s['paired']])):
            if not sel:
                continue
            print('  [%s]' % kind)
            print(stats('publish->wait min', [s['local_min'] for s in sel]))
            print(stats('publish->wait max', [s['local_max'] for s in sel]))
            print(stats('exposed wait_us', [s['wait'] for s in sel]))
            print(stats('helper_gpu_us', [s['helper_max'] for s in sel]))
            w = [s['wait'] for s in sel]
            print('   waits under 10 us: %.1f%%' % (100.0 * sum(1 for x in w if x < 10.0) / len(w)))
        by_layer = collections.defaultdict(list)
        for s in sel_all:
            by_layer[s['layer']].append(s['wait'])
        rank = sorted(by_layer.items(), key=lambda kv: -sum(kv[1]))[:8]
        print('  layers by TOTAL observed exposed wait: ' + '; '.join(
            'L%d sum %.0f us (n %d, p50 %.0f, p95 %.0f)' % (k, sum(v), len(v), pct(v, .5), pct(v, .95)) for k, v in rank))


def stage_report(steps):
    """RAD40: per helper lane on the large lane, where its request time goes (act_us activations and routes ready, gemm_us
    gate/up + quant + down, write_us rows written and done published; helper clock), helper 0's per-step combine wait and
    time, and which helper finished last (the longest helper_gpu_us of the step; the lanes start within microseconds)."""
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    last = collections.Counter()
    comb_wait, comb = [], []
    n = 0
    for s in steps:
        if not s['large'] or not s['paired']:
            continue
        recs = [d for d in s['records'] if 'act_us' in d]
        if not recs:
            continue
        n += 1
        for d in recs:
            for k in ('act_us', 'gemm_us', 'write_us', 'helper_gpu_us'):
                if float(d['act_us']) > 0 or k == 'helper_gpu_us':
                    per[d['lane']][k].append(float(d[k]))
            if int(d.get('combine_us', 0)):
                comb_wait.append(float(d['combine_wait_us'])); comb.append(float(d['combine_us']))
        last[max(recs, key=lambda d: float(d['helper_gpu_us']))['lane']] += 1
    if not n:
        return
    print('stage split, large lane (%d layer-steps), p50 / p95 us:' % n)
    for lane in sorted(per, key=int):
        v = per[lane]
        print('  lane %-3s act %7.1f / %7.1f  gemm %7.1f / %7.1f  write %7.1f / %7.1f  total %7.1f / %7.1f  last on %4.1f%% of steps' % (
            lane, pct(v['act_us'], 0.50), pct(v['act_us'], 0.95), pct(v['gemm_us'], 0.50), pct(v['gemm_us'], 0.95),
            pct(v['write_us'], 0.50), pct(v['write_us'], 0.95), pct(v['helper_gpu_us'], 0.50), pct(v['helper_gpu_us'], 0.95),
            100.0 * last[lane] / n))
    if comb:
        print('  combine (helper 0, %d steps): wait for the other helpers %7.1f / %7.1f, combine %7.1f / %7.1f' % (
            len(comb), pct(comb_wait, 0.50), pct(comb_wait, 0.95), pct(comb, 0.50), pct(comb, 0.95)))


def display(value):
    return float('nan') if value is None else value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--small-rows', type=int, default=8, help='rows at or below this take the small (decode) lane')
    ap.add_argument('--windows', help="a stream-bench record: report per stream count by its rounds' wall-clock windows")
    ap.add_argument('--slack-ms', type=float, default=300.0, help='trace lines are printed after the request; keep lines this long past a round')
    ap.add_argument('--json', action='store_true', help='print the --windows summary as JSON')
    ap.add_argument('logs', nargs='+')
    a = ap.parse_args()
    steps = read_steps(a.logs, a.small_rows)
    if not steps:
        sys.exit('no TRACE lines (set R3_MOE_WORKER_TRACE=N on the helpers)')
    if a.windows:
        rounds = json.load(open(a.windows))['rounds']
        if not any(s['wall_ns'] is not None for s in steps):
            sys.exit('the TRACE lines carry no wall_ns (a helper built before RAD10-02)')
        summary = window_summary(steps, rounds, int(a.slack_ms * 1e6))
        if a.json:
            json.dump(summary, sys.stdout, indent=1, sort_keys=True)
            print()
            return
        print('%-8s %6s %10s %8s %8s %8s %12s %12s %12s %10s' % (
            'streams', 'rounds', 'layersteps', 'rows p50', 'rows p95', 'small %', 'wait p50 us', 'wait p95 us', 'wait/round', 'imbal p50'))
        for n, s in summary.items():
            print('%-8d %6d %10d %8.0f %8.0f %8.1f %12.1f %12.1f %12.0f %10.2f' % (
                int(n), s['rounds'], s['layer_steps'], display(s['rows_p50']), display(s['rows_p95']), 100 * display(s['small_lane_share']),
                display(s['exposed_wait_us_p50']), display(s['exposed_wait_us_p95']), s['exposed_wait_us_sum_per_round'], display(s['helper_imbalance_p50'])))
        print("Note: wait/round sums observed layer waits, not total step time. JSON separates small and large row bands.")
        return
    lane_report(steps, a.small_rows)
    stage_report(steps)
    print("Note: sum(exposed wait) is observed per-layer wait, not total step time; absent/sampled events are not zero waits.")


if __name__ == '__main__':
    main()
