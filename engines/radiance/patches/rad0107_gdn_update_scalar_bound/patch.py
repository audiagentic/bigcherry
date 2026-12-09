"""gdn recurrent update: the early anchor bound as a wave-uniform scalar check.

Radiance 2.7.0 added an early bound on a sequence's token count and accepted count (anchor form) in
ru_update_body. Compiled for gfx1100 it keeps the accepted count live across the prologue and costs vector
spills (the variants with the second template flag set: 13 to 20, 16 to 28, 22 to 36). Both values come from the
sequence index, which is the workgroup's, so they are wave-uniform: reading them through the scalar path keeps the
same bound (negative or above RU_TMAX returns) and gives the 2.6.0 spill count back.
"""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip",
        description="Check the anchor bound on wave-uniform copies of the token and accepted counts.",
        edits=(
            Edit(
                id="gdn-update-scalar-anchor-bound",
                anchor=r"^  if \(ANC && \(\(!empty && T > RU_TMAX\) \|\| nacc < 0 \|\| nacc > RU_TMAX\)\) return;$",
                mode="replace",
                text='''  if (ANC) {   /* wave-uniform (the workgroup's sequence): the scalar path, not live vector registers */
    const int nacc_u = __builtin_amdgcn_readfirstlane(nacc), T_u = __builtin_amdgcn_readfirstlane(T);
    if ((!empty && T_u > RU_TMAX) || (unsigned)nacc_u > (unsigned)RU_TMAX) return;
  }''',
                guard=r"nacc_u = __builtin_amdgcn_readfirstlane\(nacc\)",
                expect_matches=1,
                rationale="Anchored on the 2.7.0 bound line itself; a drift of the line fails closed.",
            ),
        ),
    ),
)
