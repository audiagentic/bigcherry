import sys
from statistics import median
from pathlib import Path
it=iter(Path(sys.argv[1]).read_text().splitlines()); next(it)
rows=Path(sys.argv[2]).read_text().splitlines(); meta=Path(sys.argv[3]).read_text().splitlines()
warm=set(); r={}
for n,row in enumerate(rows):
    m=int(row.split()[0])
    if m not in warm: next(it); warm.add(m)
    x=[float(next(it).split()[-1]) for _ in range(32)]
    pat='ABBABAAB'
    a=median(x[j] for j in range(32) if pat[j%8]=='A'); b=median(x[j] for j in range(32) if pat[j%8]=='B')
    r.setdefault(m,[]).append((b/a,a,meta[n%len(meta)].split()))
for m,v in r.items():
    tot=sum(q*a for q,a,_ in v)/sum(a for _,a,_ in v)
    print(m,"total",round(tot,3),"median",round(median(q for q,_,_ in v),3),"slower",
          " ".join(f"r{t[0]}L{t[2]}:{q:.3f}" for q,_,t in v if q>1.005))
