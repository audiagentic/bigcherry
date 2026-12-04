"""Analytical lower bounds, not admission or measured allocations."""
import argparse
import json
import math

GIB = 1 << 30

def estimate(tp, kv, ctx, seqs, available_gib, offload_fraction=0):
    if tp not in (1, 2) or kv not in ("bf16", "i8"):
        raise ValueError("only TP1/2 and BF16/i8 candidates")
    if not 0 < ctx <= 1048576 or seqs < 1 or not 0 <= offload_fraction <= 1 or available_gib < 0:
        raise ValueError("invalid geometry/budget")
    # GU and down, one BF16 scale per 128 input columns.
    codes = 40 * 256 * 3 * 2048 * 512
    expert = codes + codes // 128 * 2
    # Main KV sharded; BF16 block-key index assumed replicated per rank.
    main = 10 * 2 * (4 * 256 if kv == "bf16" else 2 * 256 + 4)
    index = 10 * 128 * 2 // 4 * tp
    per_token = main + index
    tokens = seqs * math.ceil(ctx / 4) * 4
    state = 30 * 32 * 128 * 128 * 4 * seqs
    return dict(tp=tp, kv=kv, context=ctx, sequences=seqs,
                main_bytes_per_token=main, index_bytes_per_token=index,
                aggregate_bytes_per_token=per_token,
                active_paged_gib=tokens*per_token/GIB,
                minimum_gdn_state_gib=state/GIB,
                trunk_expert_gib=expert/GIB,
                trunk_expert_per_rank_gib=expert*(1-offload_fraction)/tp/GIB,
                aggregate_budget_tokens=int(available_gib*GIB//per_token),
                excluded="MTP, vision, trunk/shared/head, metadata, alignment, scratch, checkpoint copies, conv/PLE/tail state; admission needs per-rank measured room")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tp", type=int, choices=[1,2], default=2)
    p.add_argument("--kv", choices=["bf16","i8"], default="i8")
    p.add_argument("--context", type=int, default=400000)
    p.add_argument("--sequences", type=int, default=8)
    p.add_argument("--kv-budget-gib", type=float, default=30)
    p.add_argument("--offload-fraction", type=float, default=0)
    a=p.parse_args()
    print(json.dumps(estimate(a.tp,a.kv,a.context,a.sequences,a.kv_budget_gib,a.offload_fraction),indent=2))

if __name__=="__main__":
    main()
