"""Offline TP2 Qwen4 shared-pool estimate and independent context-cap proposal.

Does not query GPUs, choose owners, allocate memory or grant serving admission.
Room must exclude all weights (including retained experts), scratch, runtime
overheads, checkpoints and other non-live-KV/state allocations for this exact
topology, batch, speculation and concurrency. Use a separate measured input
for each concurrency and authored cap if those allocations differ.
The configured per-request cap is never derived from an equal share of KV.
This does not size the native pool; only the existing serving owner can.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import capacity

MIB = 1 << 20

def fit(rank_room_mib, seqs, reserve_mib, cap, alignment):
    if (len(rank_room_mib)!=2 or any(type(x)!=int or x<0 for x in rank_room_mib)
            or type(seqs)!=int or seqs<1
            or type(reserve_mib)!=int or reserve_mib<0
            or type(alignment)!=int or alignment<4 or alignment%4
            or type(cap)!=int or not alignment<=cap<=1048576):
        raise ValueError("invalid TP2 room, reserve, concurrency or context limits")
    g=capacity.estimate(2,"i8",1,seqs,0,spec=3)
    # State is reserved for active slots. Pages are shared, not partitioned
    # per slot. Native plans may have additional fixed and paged costs.
    state=int(g["total_live_state_gib"]*capacity.GIB)//2
    page=g["aggregate_bytes_per_token"]*4//2
    budgets=[max(0,(x-reserve_mib)*MIB) for x in rank_room_mib]
    rank_pages=[max(0,b-state)//page for b in budgets]
    pool_pages=min(min(rank_pages),seqs*((cap+3+3)//4))
    # One minimum page per active slot is a diagnostic lower bound only.
    # Do not claim the native planner admits a given capacity.
    sufficient=pool_pages>=seqs and all(b>=state for b in budgets)
    equal_share=min(cap,max(0,4*(pool_pages//seqs)-3))
    single=min(cap,max(0,4*pool_pages-3))
    # Worst-case 3 draft tokens and up to 3 padding tokens per nonempty
    # sequence, so this is a conservative aggregate payload illustration.
    committed=max(0,min(seqs*cap,4*pool_pages-6*seqs))
    estimated=state+pool_pages*page if sufficient else None
    assert estimated is None or all(estimated<=b for b in budgets)
    return {"status":"candidate_only_remeasure_required" if sufficient else "insufficient_room",
            "rank_room_mib":rank_room_mib,"reserve_mib_per_rank":reserve_mib,
            "kv_cache_dtype":"i8","speculative_tokens":3,"sequences":seqs,
            "bytes_per_page_per_rank":page,"state_bytes_per_rank":state,
            "usable_bytes_per_rank":budgets,"estimated_pages_by_rank":rank_pages,
            "estimated_shared_pool_pages":pool_pages,
            "estimated_shared_pool_token_slots":pool_pages*4,
            "estimated_aggregate_committed_tokens_conservative":committed,
            "estimated_single_stream_context_bound":single,
            "estimated_equal_share_context":equal_share,
            "context":cap if sufficient else 0,"cap":cap,
            "alignment":alignment,"estimated_live_bytes_per_rank":estimated,
            "limiting_rank":min(range(2),key=lambda i:budgets[i]),
            "excluded":"all non-live-KV/state allocations must already be removed; native pool and admission must be remeasured; equal share is not a limit"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rank-room-mib",type=int,nargs=2,required=True)
    p.add_argument("--sequences",type=int,required=True)
    p.add_argument("--reserve-mib",type=int,required=True)
    p.add_argument("--cap",type=int,required=True,help="authored per-stream limit, independent of shared pool (e.g. 1000000 for 8/8 or 500000 for 16/8)")
    p.add_argument("--alignment",type=int,required=True,help="minimum acceptable authored cap, not pool partitioning")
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
