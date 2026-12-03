import json,urllib.request,time,random,sys,os
target=int(sys.argv[1])           # target prompt tokens
rng=random.Random(11)
# filler: real repo text (markdown docs), ~4 chars per token
root=sys.argv[2] if len(sys.argv)>2 else 'docs'
texts=[]
for dp,_,fs in os.walk(root):
    for f in sorted(fs):
        if f.endswith('.md'):
            try: texts.append(open(os.path.join(dp,f),errors='replace').read())
            except: pass
rng.shuffle(texts)
body=''
for t in texts:
    body+=t+'\n\n'
    if len(body)>target*4: break
body=body[:target*4]
depths=[0.05,0.25,0.5,0.75,0.95]
codes={}
chunks=[]
last=0
for i,d in enumerate(depths):
    pos=int(len(body)*d)
    code=''.join(rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') for _ in range(8))
    codes[i]=code
    chunks.append(body[last:pos]); chunks.append(f'\n[RECORD {i+1}] The release key for record {i+1} is {code}.\n'); last=pos
chunks.append(body[last:])
prompt=''.join(chunks)+'\n\nFrom the text above, list the release key of each of the records 1 to 5, one per line as "N: KEY". Reply with the five lines only.'
req=urllib.request.Request('http://127.0.0.1:PORT/v1/messages',data=json.dumps({"model":"qwen27b","max_tokens":4000,"messages":[{"role":"user","content":prompt}]}).encode(),headers={'content-type':'application/json','x-api-key':'none','anthropic-version':'2023-06-01'})
t0=time.time()
r=json.load(urllib.request.urlopen(req,timeout=3000))
txt=''.join(b.get('text','') for b in r['content'] if b.get('type')=='text')
got={}
for l in txt.splitlines():
    if ':' in l:
        a,b=l.split(':',1); a=a.strip().strip('*# ')
        if a.isdigit(): got[int(a)-1]=b.strip().strip('*` ')
ok=[got.get(i)==codes[i] for i in range(5)]
print(json.dumps({"target_tokens":target,"input_tokens":r['usage'].get('input_tokens'),"seconds":round(time.time()-t0,1),"correct":sum(ok),"per_depth":dict(zip([f'{int(d*100)}%' for d in depths],ok)),"expected":codes,"answer":txt[:300]}))
