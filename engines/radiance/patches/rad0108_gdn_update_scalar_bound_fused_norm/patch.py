"""gdn recurrent update: keep rad0107's scalar anchor bound only where the kernel spills.

rad0107 reads the token and accepted counts through the scalar path to remove the vector spills 2.7.0 added to the anchor
variants. The per-variant resource records of the gfx1100 libr3d-bc plugin show every spilling variant has the norm fused in
(NORM != 0); the variants without it never spill, and there the scalar copies only add registers (up to +35 VGPRs on the staged
ones), which slowed the 48-head row at q_len 1 to 8 by 11 to 26 percent in the kbench replay. So the unfused variants keep the
2.7.0 vector bound and the fused ones keep rad0107's scalar one.
"""
from bigcherry.patcher import Edit, FilePatch

PATCHES = (
    FilePatch(
        path="libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip",
        description="Take the scalar anchor bound of rad0107 only in the variants with the norm fused in.",
        edits=(
            Edit(
                id="gdn-update-scalar-bound-fused-norm-only",
                anchor=r"^  if \(ANC\) \{[ \t]*\n    const int nacc_u = __builtin_amdgcn_readfirstlane\(nacc\)",
                mode="replace",
                text='''  /* no fused norm: the variant does not spill, vector registers are cheaper than the scalar copies */
  if (ANC && !NORM && ((!empty && T > RU_TMAX) || nacc < 0 || nacc > RU_TMAX)) return;
  if (ANC && NORM) {   /* wave-uniform (the workgroup's sequence): the scalar path, not live vector registers */
    const int nacc_u = __builtin_amdgcn_readfirstlane(nacc)''',
                guard=r"if \(ANC && NORM\) \{",
                expect_matches=1,
                max_span_lines=2,
                rationale="Anchored on the opening line rad0107 writes; a change to that block fails closed.",
            ),
        ),
    ),
)
