"""The DFlash2 block folds the k norm, rotary and cache store at head_dim 128 only for a KV dtype that has such a fused row."""
import re
from bigcherry.patcher import Edit, FilePatch

BEFORE = ('        const bool fold_shape = (g.head_dim == 128 ||\n'
          '                                 (g.head_dim >= 256 && g.head_dim <= 512 && g.head_dim % 256 == 0)) &&\n'
          '                                !std::strcmp(g.dtype, "bf16");\n')
AFTER = ('        /* BigCherry rad0100: the fused rows at head_dim 128 serve a bf16 or int8 cache (qkv_norm_rope_kv_store_h128_bf16 and\n'
         '         * the int8 row); the E4M3 row starts at head_dim 256. Without a row the fold would be issued and refused at startup\n'
         '         * (a device band that resolved to no kernel), so the chain keeps that cache, as in Radiance 2.5.0. */\n'
         '        const bool fold_shape = ((g.head_dim == 128 && (!std::strcmp(g.kv_dtype, "bf16") || !std::strcmp(g.kv_dtype, "i8"))) ||\n'
         '                                 (g.head_dim >= 256 && g.head_dim <= 512 && g.head_dim % 256 == 0)) &&\n'
         '                                !std::strcmp(g.dtype, "bf16");\n')

PATCHES = (
    FilePatch(path='arch/common/rad_block_dflash2.h', language="none",
              description='DFlash2 fold at head_dim 128 only where a fused row serves the cache', edits=(
        Edit(id='dflash2-fold-kv-rows', anchor=re.escape(BEFORE), mode="replace", text=AFTER, guard=re.escape(AFTER),
             expect_matches=1, max_span_lines=4,
             rationale='Exact unique pinned source shape; a changed or duplicated anchor refuses. Keyed on the KV dtype the fused rows '
                       'serve, not on a model or architecture.'),
    )),
)
