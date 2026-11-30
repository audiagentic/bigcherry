"""carousel_time.py CAROUSEL_OUTPUT -- seconds of prefill vs seconds of link for each carousel line (RSC30), from measured production-config costs.
prefill: 2,273 tok/s (27B TP3 q8 long: 60,439-token cold turn in 26.59 s, rsc30 start check).
link: one host entry is 0.7656 MiB over the three ranks (engine: 42.88 GiB / 57,344 entries); kv=1,1,2 puts half on
the R9700 (6.4 GiB/s, pinbench), the slowest rank: 0.3828 MiB / 6553.6 MiB/s = 58.4 us per entry, each way.
The gather is not measured: link x2 shows it as costing as much as the transfer."""
import re, sys
TOKS = 60439 / 26.592
ENTRY_S = 0.5 * 0.7656 / (6.4 * 1024)
rows, head = [], None
for line in open(sys.argv[1]):
    if line.startswith('gpu '):
        m = re.search(r'host (\d+), working set \d+ \((\d+) x (\d+)(, \+\d+ a visit)?\).*returns (\w+)(, seed (\d+))?', line)
        head = '%s%s host %s %sx%s%s' % (m.group(5), '+grow' if m.group(4) else '', m.group(1), m.group(2), m.group(3),
                                         ' s' + m.group(7) if m.group(7) else ''); continue
    t = line.split()
    if not t or not (t[0] in ('copy-all', 'bounded', 'oracle:lru') or t[0].startswith('b:')): continue
    # columns: name reused fresh whole failed to_host back ...
    to_host = 0 if t[5] == '-' else int(t[5]); back = 0 if t[6] == '-' else int(t[6])
    rows.append((head, t[0], int(t[1]), int(t[2]), to_host, back))
base = {(h): fr for h, n, ru, fr, th, bk in rows if n == 'copy-all'}
print('%-28s %-13s %9s %10s %10s %10s %9s %9s' % ('workload', 'method', 'reused', 'prefill s', 'saved s', 'wb link s', 'all link', 'x2 gather'))
last = None
for h, n, ru, fr, th, bk in rows:
    if h != last: print(); last = h
    pre = fr / TOKS; saved = (base[h] - fr) / TOKS
    wb = th * ENTRY_S; al = (th + bk) * ENTRY_S
    print('%-28s %-13s %9d %10.1f %+10.2f %10.3f %9.3f %9.3f' % (h, n, ru, pre, saved, wb, al, 2 * al))
