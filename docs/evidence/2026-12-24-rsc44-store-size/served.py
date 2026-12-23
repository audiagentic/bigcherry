"""RSC44 step 2: snapshot slots x eviction order x page capacity, at conversation level. Card-free model, no engine code runs.
A conversation resumes at its deepest live snapshot that lies on its unchanged prefix and under the pages still held."""
import random,sys,collections
I=2048
def geo(ps):
    tip=ps[-1];keep={tip};s=I
    while True:
        b=tip//s
        for j in (b-1,b):
            if j<0: continue
            k=next((p for p in ps if j*s<=p<(j+1)*s),None)
            if k is not None: keep.add(k)
        if b==0: return keep
        s*=2
def hold(n): return len(geo(list(range(I,max(n,I)+1,I))))+1
class S:
    def __init__(s,slots,rule,pages): s.n=slots;s.rule=rule;s.P=pages;s.c={};s.clk=0;s.N=0;s.pg=collections.OrderedDict();s.pt=0;s.run={};s.lock=set()
    def touch(s,c,n):
        s.pt+=n-s.pg.pop(c,0); s.pg[c]=n
        while s.pt>s.P:
            o=next((x for x in s.pg if x not in s.run),None)
            if o is None: break
            cut=min(s.pg[o],s.pt-s.P); s.pg[o]-=cut; s.pt-=cut     # end first
            if s.pg[o]<=0: del s.pg[o]
    def resume(s,c,shared):
        d=s.c.get(c,{}); lim=min(shared,s.pg.get(c,0)); ok=[p for p in d if p<=lim]
        for p in [p for p in d if p>shared]: del d[p]; s.N-=1       # rewritten away
        if not ok: return 0
        p=max(ok); s.clk+=1; d[p][0]=s.clk; d[p][1]=s.clk; s.lock.add((c,p)); return p
    def save(s,c,pos):
        d=s.c.setdefault(c,{})
        s.clk+=1
        if pos in d: d[pos][0]=s.clk; return
        if s.N>=s.n:
            for k,x in s.c.items():
                if not x: continue
                ps=sorted(x); g=geo(ps)
                for p in ps:
                    if p not in g and (k,p) not in s.lock and x[p][1]<=0: del x[p]; s.N-=1
            if s.N>=s.n and not s.evict(): return
        d[pos]=[s.clk,0]; s.N+=1
    def evict(s):
        cs=[]
        for k,x in s.c.items():
            ps=sorted(x); below=0
            for i,p in enumerate(ps):
                cs.append((k,p,x[p][0],x[p][1],p-below,i==len(ps)-1)); below=p
        free=[q for q in cs if (q[0],q[1]) not in s.lock]
        if not free: return False
        if s.rule=='lru': v=min(free,key=lambda q:q[2])
        elif s.rule=='cost':     # rad0135
            need=sum(hold(n) for n in s.run.values())
            ends=sorted([q for q in cs if q[5] and q[0] not in s.run and q[4]*2>q[1]],key=lambda q:-q[2])[:max(0,s.n-need)]
            g={(q[0],q[1]) for q in ends}; f=[q for q in free if (q[0],q[1]) not in g] or free
            v=min(f,key=lambda q:(q[4]/(s.clk-q[2]+1),q[2]))
        else:                    # thin: idle conversations, longest idle first, down to the end and the last resumed; then whole, longest idle first
            last={}; res={}
            for q in cs:
                last[q[0]]=max(last.get(q[0],0),q[2])
                if q[3] and q[3]>res.get(q[0],(0,0))[0]: res[q[0]]=(q[3],q[1])
            idle=[q for q in free if q[0] not in s.run]
            extra=[q for q in idle if not q[5] and res.get(q[0],(0,-1))[1]!=q[1]]
            if s.rule=='thin2':  # first stage also spares the one below the end, for a client that rewrites its last message
                nxt={}
                for q in cs:
                    if not q[5]: nxt[q[0]]=max(nxt.get(q[0],0),q[1])
                extra=[q for q in extra if nxt[q[0]]!=q[1]] or extra
            if extra: v=min(extra,key=lambda q:(last[q[0]],q[1]))
            elif idle: v=min(idle,key=lambda q:(last[q[0]],-q[1]) if False else (last[q[0]],q[5]))
            else: v=min(free,key=lambda q:q[2])
        del s.c[v[0]][v[1]]; s.N-=1; return True
def serve(st,reqs,par=4):
    """reqs: (conv, prompt tokens, tokens unchanged since its last turn). par at a time, one chunk each per round."""
    out=[];q=collections.deque(reqs);act=[]
    while q or act:
        while q and len(act)<par and not any(a[0]==q[0][0] for a in act):
            c,n,sh=q.popleft(); st.run[c]=n; r=st.resume(c,sh); out.append((c,n,r)); st.touch(c,n); act.append([c,n,r])
        for a in list(act):
            a[2]+=I
            if a[2]<a[1]: st.save(a[0],a[2])
            else: act.remove(a); del st.run[a[0]]
            st.lock={x for x in st.lock if x[0] in st.run}
    return out
