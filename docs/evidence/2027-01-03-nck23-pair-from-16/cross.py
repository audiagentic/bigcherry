import sys
from collections import defaultdict
from statistics import median
it=iter(open(sys.argv[1]).read().splitlines()); next(it)
r=defaultdict(list); warm=set()
for row in open(sys.argv[2]).read().splitlines():
    m=int(row.split()[0])
    if m not in warm: next(it); warm.add(m)
    x=[float(next(it).split()[-1]) for _ in range(32)]
    pat='ABBABAAB'
    r[m].append(median(x[j] for j in range(32) if pat[j%8]=='B')/median(x[j] for j in range(32) if pat[j%8]=='A'))
for m,v in sorted(r.items()): print(m, round(median(v),3), "min", round(min(v),3), "max", round(max(v),3))
