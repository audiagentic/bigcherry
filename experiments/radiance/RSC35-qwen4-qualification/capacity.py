"""Qwen4 page/state payload budget; not runtime admission."""
import argparse
import json
import math

GIB = 1 << 30
# abi/rad_builder.h::rad_kv_row_elems and RAD_KV_LAYOUTS, H=256.
ROWS = {"bf16":1024,"i8":516,"i4r":260,"i6r":388,
        "fp8":512,"k6_v4":352,"fp8_v4":400,"bf16_fp8":768,"bf16_i8":784}

def estimate(tp, kv, ctx, seqs, available_gib, offload_fraction=0, spec=3):
    if tp not in (1,2) or kv not in ROWS or not 0 <= spec <= 3:
        raise ValueError("TP1/2, supported budget formats and spec 0..3 only")
    if not 0 < ctx <= 1048576 or seqs < 1 or not 0 <= offload_fraction <= 1 or not math.isfinite(available_gib) or available_gib < 0:
        raise ValueError("invalid geometry/budget")
    # One MTP full-attention and routed layer if enabled. The same native
    # full KV and QSA block-key groups bind trunk and MTP layers.
    mtp = int(spec > 0)
    full = 10 + mtp
    expert_layer = 256*3*2048*512
    expert_layer += expert_layer//128*2
    expert = (40+mtp)*expert_layer
    main = full*2*ROWS[kv]
    # QSA: one BF16 128-value block key per 4 tokens per rank.
    index = full*128*2//4*tp
    per_token = main+index
    # Explicit planning slack for proposed tokens, not a claim that
    # scheduler admits ctx+spec above max-model-len.
    page_tokens = math.ceil((ctx+spec)/4)*4
    tokens = seqs*page_tokens
    # GDN heads split evenly TP1/2. QSA raw tail and PLE replicated per rank.
    gdn = 30*32*128*128*4*seqs
    conv = 30*(2*16+32)*128*(4-1+spec)*2*seqs
    tail = full*(4+spec)*128*2*tp*seqs
    # PLE 3-gram tokens and dilated conv (4 taps, dilation3), hc4*2048.
    ple = ((3-1+spec)*4 + ((4-1)*3+spec)*4*2048*2)*tp*seqs
    state = gdn+conv+tail+ple
    paged = tokens*per_token
    budget = int(available_gib*GIB)
    # Assumes equal usable capacity per rank; caller supplies budget AFTER
    # weights, arenas, staging, checkpoints and all other non-KV reserve.
    remaining = max(0,budget-state)
    pages_per_seq = remaining//(seqs*per_token*4)
    max_ctx = max(0,min(1048576,pages_per_seq*4-spec))
    return dict(tp=tp,kv=kv,context=ctx,sequences=seqs,spec=spec,
                kv_status="candidate" if kv in ("bf16","i8") else "hypothetical_unqualified",
                full_attention_layers=full,main_bytes_per_token=main,index_bytes_per_token=index,
                aggregate_bytes_per_token=per_token,page_tokens_per_sequence=page_tokens,
                active_paged_gib=paged/GIB,minimum_gdn_state_gib=gdn/GIB,
                gdn_conv_gib=conv/GIB,qsa_tail_gib=tail/GIB,ple_state_gib=ple/GIB,
                total_live_state_gib=state/GIB,live_kv_and_state_gib=(paged+state)/GIB,
                live_kv_and_state_per_rank_gib=(paged+state)/tp/GIB,
                trunk_expert_gib=40*expert_layer/GIB,mtp_expert_gib=mtp*expert_layer/GIB,
                total_routed_expert_gib=expert/GIB,
                trunk_expert_per_rank_gib=40*expert_layer*(1-offload_fraction)/tp/GIB,
                retained_routed_per_rank_gib=expert*(1-offload_fraction)/tp/GIB,
                aggregate_budget_tokens=remaining//per_token,
                max_committed_context_per_sequence=max_ctx,
                fits_payload_budget=(paged+state<=budget),
                excluded="trunk/shared/head/vision/MTP nonexpert weights, ngram storage, scratch, alignment, page metadata, speculative transient and checkpoint copies, helper transport, runtime overhead; measure per-rank room; no admission")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tp",type=int,choices=[1,2],default=2)
    p.add_argument("--kv",choices=ROWS,default="i8")
    p.add_argument("--context",type=int,required=True)
    p.add_argument("--sequences",type=int,required=True)
    p.add_argument("--spec",type=int,choices=range(4),default=3)
    p.add_argument("--kv-budget-gib",type=float,required=True)
    p.add_argument("--offload-fraction",type=float,default=0)
    a=p.parse_args()
    print(json.dumps(estimate(a.tp,a.kv,a.context,a.sequences,a.kv_budget_gib,a.offload_fraction,a.spec),indent=2))

if __name__=="__main__":
    main()
