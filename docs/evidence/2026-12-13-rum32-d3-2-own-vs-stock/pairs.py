import re,sys,collections
def sect(path,a,b):
    t=open(path).read(); return t[t.index(a):t.index(b)].splitlines()
def cells(l): return [x.strip().strip('`') for x in l.strip().strip('|').split(' | ')]
def correct(p):
    o={}
    for l in sect(p,'\n## Correctness','\n## Speed'):
        c=cells(l)
        if len(c)>=10 and c[0]!='op':
            try: o[(c[0],c[4])]=(c[2],c[7],float(c[8]),c[1])
            except: pass
    return o
def speed(p):
    o={}
    for l in sect(p,'\n## Speed','\n## Memory safety'):
        c=cells(l)
        if len(c)>=6 and c[0]!='op':
            try: o[(c[0],c[3],c[2])]=(c[2],float(c[4]),c[1])
            except: pass
    return o
rows=collections.defaultdict(lambda:{'n':0,'unp':0,'bad':0,'oc':0,'sc':0,'ratio':[],'kern':set(),'slibs':set()})
for k in sys.argv[1:]:
    oc,sc=correct(f'b-{k}-ours.md'),correct(f'b-{k}-stock.md')
    osp,ssp=speed(f'b-{k}-ours.md'),speed(f'b-{k}-stock.md')
    for key,(lib,v,rel,kern) in oc.items():
        if lib!='libr3d-bc': continue
        r=rows[kern]; r['kern'].add(key[0]); r['n']+=1
        if key not in sc: r['unp']+=1; continue
        slib,sv,srel,_=sc[key]
        if not v.startswith('ok') or not sv.startswith('ok'): r['bad']+=1
        r['oc']=max(r['oc'],rel); r['sc']=max(r['sc'],srel)
        ok_=(key[0],key[1],'libr3d-bc'); sk_=(key[0],key[1],slib)
        if ok_ in osp and sk_ in ssp and osp[ok_][1]>0: r['ratio'].append(ssp[sk_][1]/osp[ok_][1]); r['slibs'].add(slib)
for op,r in sorted(rows.items()):
    ra=r['ratio']
    print(f"{op:36s} cases {r['n']:3d} unpaired {r['unp']:3d} bad {r['bad']} rel own {r['oc']:.1e} stock {r['sc']:.1e} stock/own time min {min(ra):.2f} med {sorted(ra)[len(ra)//2]:.2f} max {max(ra):.2f} n={len(ra)} vs {sorted(r['slibs'])}" if ra else f"{op:28s} cases {r['n']:3d} unpaired {r['unp']:3d} bad {r['bad']} rel own {r['oc']:.1e} stock {r['sc']:.1e} no timing pairs")
