import sys, numpy as np
from pathlib import Path
sys.dont_write_bytecode=True
D=Path(sys.argv[1])  # folder with the NCK22 trial files joint_map.py and nck22trace2/
sys.path.insert(0,str(D))
from joint_map import read,batches,fit
cost=np.array([7.1205,6.9821,5.8354]); B=9381240
L=read(D/'nck22trace2/1798026917913222293/routes.bin')
def parts(ids,o):
    rows=len(ids); y=np.bincount(o[ids.ravel()],minlength=3)
    return rows,(y*cost).max(),y
bands=[(1,1),(2,4),(5,16),(17,32),(33,99999)]
for x in (164,180,196,210,222):
    out=[]
    for name in ('plain','fitted'):
        acc={b:[0.,0,0,np.zeros(3)] for b in bands}
        for l,rows in L.items():
            tr=[i for off,i in rows if off<=B]; he=[i for off,i in rows if off>B]
            o=np.repeat(np.arange(3),[x,x,512-2*x]) if name=='plain' else fit(tr,cost,[x,x,512-2*x],np.random.default_rng(720))
            for ids in he:
                r,m,y=parts(ids,o)
                for b in bands:
                    if b[0]<=r<=b[1]: a=acc[b]; a[0]+=m; a[1]+=1; a[2]+=r; a[3]+=y
        out.append((name,{b:(round(a[0]/max(a[1],1),1),round(a[2]/max(a[1],1),1),(a[3]/max(a[3].sum(),1)).round(3).tolist(),a[1]) for b,a in acc.items()}))
    print(x)
    for n,o in out:
        print('  ',n,{b:v for b,v in o.items()})
