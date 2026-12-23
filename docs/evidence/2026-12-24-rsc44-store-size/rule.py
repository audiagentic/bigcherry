"""Rule: store = running want + (V+T)/2 bytes; T = clamp((2R-V)/3, 0, target). R = host room for tier + idle store, in tokens of KV bytes."""
import size; from size import *
V=1048576; TT=int(1.5*V)
def rule(R): T=max(0,min(TT,(2*R-V)//3)); return T,min(R-T,(V+T)//2)
def tier_first(R): T=min(TT,R); return T,min(R-T,(V+T)//2)
def equal(R): T=min(TT,R//2); return T,min(R-T,V+T)
if __name__=='__main__':
    mixes=[(med,n,rew) for med,n in ((4000,900),(15000,300),(40000,300)) for rew in (0,.5)]
    J=[];K=[]
    for s in (1000,3043,11000):
        for R in (200000,500000,1000000,2000000,3500000):
            cand=[('rule',)+rule(R),('tier1st',)+tier_first(R),('equal',)+equal(R)]
            top=min(R,TT*2)
            cand+=[('f%.1f'%f,min(TT,int(R*(1-f))),int(R*f)) for f in (.2,.4,.6,.8,1)]
            for nm,T,st in cand:
                K.append((s,R,nm,T,st)); J+=[(48+st//s,'lru',V+T,m[2],m[0],m[1]) for m in mixes]
    with Pool(8) as p: v=p.map(job,J,chunksize=1)
    print('mean % recomputed over 6 mixes (shipped order). s = snapshot size in tokens of KV')
    last=None;row=[]
    for i,k in enumerate(K):
        m=sum(v[i*6:i*6+6])/6
        if k[:2]!=last: 
            if row: print(' '.join(row))
            last=k[:2]; row=['s %5d R %7d |'%last]
        row.append('%s %.1f%s'%(k[2],m,'(T %dk, %d slots)'%(k[3]//1000,k[4]//k[0]) if k[2]=='rule' else ''))
    print(' '.join(row))
    # today: 48 slots, full tier
    print('today, 48 slots, full tier: %.1f'%(sum(job((48,'lru',V+TT,m[2],m[0],m[1])) for m in mixes)/6))
