"""gdn recurrent update: keep the kernel from spilling to slower memory.

Radiance 2.7.0 added an early bound on a sequence's token count and accepted count (anchor form). Compiled for gfx1100 it
keeps the accepted count live across the prologue and costs vector spills. Both values are the workgroup's, so reading them
through the scalar path keeps the same bound without the spills. Only the variants with the norm and the conv fused in spill,
so only they take the scalar copies; in the others the copies cost registers and latency and the vector bound stays.
"""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip",
        description="Check the anchor bound on wave-uniform copies in the variants that would spill.",
        edits=(
            Edit(
                id="gdn-update-anchor-bound-no-spill",
                anchor=r"^  if \(ANC && \(\(!empty && T > RU_TMAX\) \|\| nacc < 0 \|\| nacc > RU_TMAX\)\) return;$",
                mode="replace",
                text='''  /* norm or conv not fused: the variant does not spill, the vector bound is cheaper than the scalar copies */
  if (ANC && !(NORM && CV) && ((!empty && T > RU_TMAX) || nacc < 0 || nacc > RU_TMAX)) return;
  if (ANC && NORM && CV) {   /* wave-uniform (the workgroup's sequence): the scalar path, not live vector registers */
    const int nacc_u = __builtin_amdgcn_readfirstlane(nacc), T_u = __builtin_amdgcn_readfirstlane(T);
    if ((!empty && T_u > RU_TMAX) || (unsigned)nacc_u > (unsigned)RU_TMAX) return;
  }''',
                guard=r"if \(ANC && NORM && CV\) \{",
                expect_matches=1,
                rationale="Anchored on the upstream bound line itself; a drift of the line fails closed.",
            ),
        ),
    ),
)
