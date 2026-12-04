"""Offline TP2 Qwen4 context proposal from measured per-rank remaining room.

Does not query GPUs, choose owners, allocate memory or grant serving admission.
Room must exclude all weights (including retained experts), scratch, runtime
overheads, checkpoints and other non-live-KV/state allocations for this exact
topology, batch, speculation and concurrency. Use a separate measured input
for each concurrency if those allocations differ.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import capacity

MIB = 1 << 20

def fit(rank_room_mib, seqs, reserve_mib=512, cap=400000, alignment=4096):
    if (len(rank_room_mib)!=2 or any(type(x)!=int or not 0<=x<=24576 for x in rank_room_mib)
            or type(seqs)!=int or not 1<=seqs<=8
            or type(reserve_mib)!=int or reserve_mib<0
            or type(cap)!=int or not 4096<=cap<=1048576
            or type(alignment)!=int or alignment<4 or alignment%4):
        raise ValueError("invalid two-XTX room, reserve, concurrency or context limits")
    g=capacity.estimate(2,"i8",1,seqs,0,spec=3)
    # All model geometry in capacity.py is symmetric under TP2. The
    # result is a lower bound, not a substitute for measured admission.
    state=int(g["total_live_state_gib"]*capacity.GIB)//2
    page=g["aggregate_bytes_per_token"]*4//2
    budgets=[max(0,(x-reserve_mib)*MIB) for x in rank_room_mib]
    n_pages=[max(0,b-state)//(seqs*page) for b in budgets]
    limit=max(0,min(n_pages)*4-3)
    context=cap if limit>=cap else min(cap,limit)//alignment*alignment
    if context<4096:
        context=0
    demand=(state+seqs*((context+3+3)//4)*page) if context else None
    assert demand is None or all(demand<=b for b in budgets)
    return {"status":"candidate_only_remeasure_required" if context else "insufficient_room",
            "rank_room_mib":rank_room_mib,"reserve_mib_per_rank":reserve_mib,
            "kv_cache_dtype":"i8","speculative_tokens":3,"sequences":seqs,
            "bytes_per_page_per_rank":page,"state_bytes_per_rank":state,
            "usable_bytes_per_rank":budgets,"page_limit_per_sequence_by_rank":n_pages,
            "raw_context_limit":limit,"context":context,"cap":cap,
            "alignment":alignment,"estimated_live_bytes_per_rank":demand,
            "limiting_rank":min(range(2),key=lambda i:budgets[i]),
            "excluded":"all non-live-KV/state allocations must already be removed; remeasure exact candidate"}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rank-room-mib",type=int,nargs=2,required=True)
    p.add_argument("--sequences",type=int,required=True)
    p.add_argument("--reserve-mib",type=int,default=512)
    p.add_argument("--cap",type=int,default=400000)
    p.add_argument("--alignment",type=int,default=4096)
    p.add_argument("--measurement-receipt",type=Path,help="existing matched owner measurement, retained by digest (not parsed or authenticated here)")
    p.add_argument("--base",choices=["2xtx-mtp-i8.yaml","2xtx-mtp-r9700.blocked.yaml","2xtx-mtp-r9700-6900xt.blocked.yaml","2xtx-mtp-r9700-6900xt-roundrobin.blocked.yaml"])
    p.add_argument("--out",type=Path,help="new candidate directory; requires measurement receipt and base")
    a=p.parse_args()
    try:
        r=fit(a.rank_room_mib,a.sequences,a.reserve_mib,a.cap,a.alignment)
        if a.measurement_receipt:
            receipt=a.measurement_receipt.resolve(strict=True)
            r["measurement_receipt"]={"path":str(receipt),"sha256":hashlib.sha256(receipt.read_bytes()).hexdigest(),
                                       "status":"operator_supplied_not_validated"}
        else:
            r["status"]="hypothetical_only" if r["context"] else "insufficient_room"
        if a.out or a.base:
            if not (a.out and a.base and a.measurement_receipt and r["context"]):
                raise ValueError("candidate output needs a base, measurement receipt, new output directory and sufficient room")
            base=Path(__file__).with_name(a.base)
            arm=base.parents[3]/"tools/lab/radiance/arm_yaml.py"
            a.out.mkdir(parents=True,exist_ok=False)
            target=a.out/a.base
            subprocess.run([sys.executable,str(arm),"--base",str(base),"--out",str(target),
                "--set",f"models.qwen4.max-model-len={r['context']}",
                "--set",f"models.qwen4.max-num-seqs={a.sequences}"],check=True)
            r["candidate_yaml"]=str(target.resolve())
            r["base_sha256"]=hashlib.sha256(base.read_bytes()).hexdigest()
            r["candidate_sha256"]=hashlib.sha256(target.read_bytes()).hexdigest()
            (a.out/"context-proposal.json").write_text(json.dumps(r,indent=2)+"\n")
        print(json.dumps(r,indent=2))
        return 0 if r["context"] else 1
    except (ValueError,OSError,subprocess.CalledProcessError) as e:
        print(f"fit_context: {e}",file=sys.stderr)
        return 2

if __name__=="__main__":
    sys.exit(main())
