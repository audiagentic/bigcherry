import re, sys, collections
rows=[]
for line in open(sys.argv[1]):
    m=re.match(r"tokens (\d+) rows (\d+) arm (\d) median_ms ([\d.]+)",line)
    if m: rows.append((int(m[1]),int(m[2]),int(m[3]),float(m[4])))
pairs=[(a[0],a[1],a[3],b[3]) for a,b in zip(rows[::2],rows[1::2]) if a[2]==0 and b[2]==1]
bins=[(0,8),(8,20),(20,40),(40,56),(56,72),(72,96),(96,128),(128,176),(176,400)]
print(len(pairs),"lists")
for lo,hi in bins:
    s=[p for p in pairs if lo<=p[1]<hi]
    if not s: continue
    a=sum(p[2] for p in s); b=sum(p[3] for p in s); d=sorted((p[3]/p[2]-1)*100 for p in s)
    print(f"rows {lo:3}-{hi:<3} n={len(s):3} old {1000*a/len(s):6.1f}us new {1000*b/len(s):6.1f}us total {100*(b/a-1):+6.1f}%  median {d[len(d)//2]:+6.1f}% worst {d[-1]:+6.1f}%")
