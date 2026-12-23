import run; from run import *; from multiprocessing import Pool
def mix(sl,r,pg,rew,seed,med,n=300,par=4):
    R=random.Random(seed); st=S(sl,r,pg); H={}; q=[]; act=[]; nid=0; import math
    for t in range(n):
        if R.random()<.3 or not act:
            nid+=1; H[nid]=int(min(260000,max(1500,R.lognormvariate(math.log(med),1.1)))); q.append((nid,H[nid],0))
            if R.random()<.6: act.append(nid)
        else:
            c=act[-1-min(int(R.expovariate(1/12.)),len(act)-1)]; act.remove(c); act.append(c)
            o=H[c]; sh=max(0,o-(R.randint(200,3000) if R.random()<rew else 0)); H[c]=min(262000,sh+R.randint(200,6000)); q.append((c,H[c],sh))
    o=serve(st,q,par); return sum(x[1]-x[2] for x in o),sum(x[1] for x in o)
def job(a):
    x=y=0
    for sd in range(1,7):
        u,v=mix(*a[:4],sd,a[4],a[5]); x+=u;y+=v
    return 100*x/y
if __name__=='__main__':
    P=2621632; cols=[(rew,med,n) for med,n in ((4000,900),(15000,300),(40000,300)) for rew in (0,.5,1)]
    rows=[(sl,r) for sl in (48,48+107,48+215,48+431,48+862) for r in ('lru','cost','thin','thin2')]+[(10**6,'lru')]
    with Pool(8) as p: v=p.map(job,[(sl,r,P,c[0],c[1],c[2]) for sl,r in rows for c in cols],chunksize=1)
    print('% recomputed; columns: median 4K/15K/40K, each rewrite 0 .5 1. extra slots = 1/8,1/4,1/2,1 of cache bytes')
    for i,(sl,r) in enumerate(rows): print('%7d %-5s'%(sl,r),' '.join('%5.1f'%x for x in v[i*len(cols):(i+1)*len(cols)]))
    for r in ('lru','cost','thin','thin2'):
        for sl in (48,263): print(sl,r,recorded(sl,r,P))
