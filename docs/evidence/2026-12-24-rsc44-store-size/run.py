import random,sys
from served import *
RULES=('lru','cost','thin')
def recorded(slots,rule,pages):
    st=S(slots,rule,pages); L=35000
    serve(st,[(i,L,0) for i in range(12)]); serve(st,[(100+i,L,0) for i in range(30)])
    o=list(range(12)); random.Random(7).shuffle(o); a=serve(st,[(i,L+50,L) for i in o])
    serve(st,[(200+i,L,0) for i in range(30)]); serve(st,[(40+i,L,0) for i in range(8)])
    b=serve(st,[(40+i,L+50,L) for i in (5,1,7,0,3,6,2,4)])
    c=serve(st,[(i,L+50,L) for i in o])
    f=lambda r:'%2d/%2d %6d'%(sum(x[2]>x[1]//2 for x in r),len(r),sum(x[1]-x[2] for x in r))
    return ' | '.join(map(f,(a,b,c)))
def graded(slots,rule,pages,L):
    o=[]
    for d in (4,8,16,24,32,64):
        w=0
        for sd in range(3):
            st=S(slots,rule,pages); serve(st,[(1000+i,L,0) for i in range(20)]); serve(st,[(1,L,0)]); serve(st,[(100+i,L,0) for i in range(d)])
            w=serve(st,[(1,L+500,L)])[0]; 
        o.append(100*w[2]/w[1])
    return ' '.join('%4.0f'%x for x in o)
def mixed(slots,rule,pages,rew,seed,n=500):
    R=random.Random(seed); st=S(slots,rule,pages); H={}; reqs=[]; act=[]; nid=0
    for t in range(n):
        u=R.random()
        if u<.3 or not act:
            nid+=1; H[nid]=int(min(260000,max(1500,R.lognormvariate(9.6,1.1)))); reqs.append((nid,H[nid],0))
            if R.random()<.6: act.append(nid)
        else:
            k=min(int(R.expovariate(1/6.)),len(act)-1); c=act[-1-k]; act.remove(c); act.append(c)
            old=H[c]; sh=max(0,old-(R.randint(200,3000) if R.random()<rew else 0)); H[c]=min(262000,sh+R.randint(200,6000)); reqs.append((c,H[c],sh))
    r=serve(st,reqs); return sum(x[1]-x[2] for x in r),sum(x[1] for x in r)
if __name__=='__main__':
    P=2621632
    print('RECORDED TRACE  slots rule: displaced 12 | live 8 | saved 12   (warm/n, tokens recomputed)')
    for sl in (48,96,192,384,880):
        for r in RULES: print(sl,r,recorded(sl,r,P),flush=True)
    for L in (8000,35000,120000):
        print('GRADED  L=%d share cached after 4 8 16 24 32 64 others'%L)
        for sl in (48,192,880):
            for r in RULES: print('  ',sl,r,graded(sl,r,P,L),flush=True)
