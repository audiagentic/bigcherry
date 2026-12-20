"""rad0030: the fused MLP fold takes each code pair's scales at the group the pair declares (RUM06).

The pair's scale plane is `cg()` codes per scale (ActFP8), 256 on an IQ8R trunk, not RAD_SCALE_GROUP. The patch's
former VTP37 half (the pipelined prefill on a rotated-int8 trunk) is upstream's own since radiance 2.11.0:
step_plain writes the pair step() writes, the second lane holds ActFP8::cq / cs, and such a trunk pipelines like any
other. After rad0029.
"""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, *, guard: str) -> Edit:
    return Edit(
        id=id,
        anchor=re.escape(before),
        mode="replace",
        text=after,
        guard=re.escape(guard),
        expect_matches=1,
        max_span_lines=max(2, before.count("\n") + 1),
        rationale="RUM06: code-pair scales use their declared group",
    )


MLP = FilePatch(path="arch/common/rad_block_mlp_q.h", language="none", description="RUM06 code-pair scales use their declared group", edits=(
    _edit(
        "iq8r-mlp-fold-input-scale",
        "                    brow_slice(w.h.cs(), r0, rows, g.n_embd / RAD_SCALE_GROUP), RAD_W(gate_up.w),\n",
        "                    brow_slice(w.h.cs(), r0, rows, g.n_embd / w.h.cg()), RAD_W(gate_up.w), /* BC_RUM06_MLP_H_SCALE */\n",
        guard="BC_RUM06_MLP_H_SCALE",
    ),
    _edit(
        "iq8r-mlp-fold-output-scale",
        "                    brow_slice(w.ffn.cs(), r0, rows, g.n_ff / RAD_SCALE_GROUP),\n",
        "                    brow_slice(w.ffn.cs(), r0, rows, g.n_ff / w.ffn.cg()), /* BC_RUM06_MLP_FFN_SCALE */\n",
        guard="BC_RUM06_MLP_FFN_SCALE",
    ),
))

PATCHES = (MLP,)
