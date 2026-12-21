"""rad0121 (GLM04): Muse Glimmer (museglimmer, IQ8R) takes --tp-ownership, including a copied KV head (rad0120).

Attention spans Q, gate and O by the rank's query heads and K and V by its KV heads; the feed-forward by its rows; the
token table and output head by the rank's vocabulary share. Other encodings and the non-DFlash2 drafter are refused under
a split. With a copied head the DFlash2 drafter scales its KV heads from the query split and its feed-forward rows from
the FFN split rounded to whole scale blocks. Nothing about a model is built in.
"""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str) -> Edit:
    lines = before.count("\n") + 1
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard), expect_matches=1,
                max_span_lines=max(6, lines),
                rationale=("long-anchor: GLM04 replaces the whole block, so a change to it fails closed" if lines > 6
                           else "GLM04: ownership spans for museglimmer"))


PLUGIN = FilePatch(path='arch/museglimmer/museglimmer.cpp', language="none", description='GLM04 museglimmer spans', edits=(
    _edit('glm04-optin',
          '    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));\n',
          '    m.g.tp_owned_ok = true; /* BC_GLM04_OPTIN: --tp-ownership spans below, IQ8R only */\n    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));\n',
          'BC_GLM04_OPTIN'),
    _edit('glm04-iq8r-only',
          '        if (m.rotated_i8) m.rot_group = linear_w8h_group(e0);\n    }\n',
          '        if (m.rotated_i8) m.rot_group = linear_w8h_group(e0);\n    }\n    if (g.tp_owned && !m.iq8r) { /* BC_GLM04_IQ8R */\n        fprintf(stderr, "radiance: museglimmer: --tp-ownership is supported for IQ8R containers only\\n");\n        return RAD_E_UNSUPPORTED;\n    }\n',
          'BC_GLM04_IQ8R'),
    _edit('glm04-ranges',
          '    Geom gn = g;\n    gn.wadd = 1.0f;\n',
          "    Geom gn = g;\n    gn.wadd = 1.0f;\n    /* BC_GLM04_RANGES: this rank's query, KV and feed-forward rows under --tp-ownership; an end of 0 means no span. */\n    const int64_t own_q0 = g.tp_owned ? g.own_q_lo * g.head_dim : 0, own_q1 = g.tp_owned ? own_q0 + q_dim : 0;\n    const int64_t own_k0 = g.tp_owned ? g.own_kv_lo * g.head_dim : 0, own_k1 = g.tp_owned ? own_k0 + kv_dim : 0;\n    const int64_t own_f0 = g.tp_owned ? g.own_ff_lo : 0, own_f1 = g.tp_owned ? own_f0 + g.n_ff : 0;\n",
          'BC_GLM04_RANGES'),
    _edit('glm04-rot-args',
          '                          std::initializer_list<int64_t> parts) -> int {\n',
          '                          std::initializer_list<int64_t> parts, int64_t span_lo = 0, /* BC_GLM04_ARGS */\n                          int64_t span_hi = 0) -> int {\n',
          'BC_GLM04_ARGS'),
    _edit('glm04-rot-pass',
          '        return L.declare(b, nm, g, base, n_out, n_in, shard, grp_layer((int)l), src, a, y, 0,\n                         parts);\n',
          '        return L.declare(b, nm, g, base, n_out, n_in, shard, grp_layer((int)l), src, a, y, 0,\n                         parts, span_lo, span_hi); /* BC_GLM04_PASS */\n',
          'BC_GLM04_PASS'),
    _edit('glm04-q',
          '                                    g.n_embd, RAD_SHARD_ROW, m.a_h, m.b_q, {}));\n',
          '                                    g.n_embd, RAD_SHARD_ROW, m.a_h, m.b_q, {}, own_q0, own_q1)); /* BC_GLM04_Q */\n',
          'BC_GLM04_Q'),
    _edit('glm04-gate',
          '                                    q_dim, g.n_embd, RAD_SHARD_ROW, h_shared, m.b_gate, {}));\n',
          '                                    q_dim, g.n_embd, RAD_SHARD_ROW, h_shared, m.b_gate, {}, own_q0, own_q1)); /* BC_GLM04_GATE */\n',
          'BC_GLM04_GATE'),
    _edit('glm04-k',
          '                                    g.n_embd, RAD_SHARD_ROW, h_shared, m.b_k, {}));\n',
          '                                    g.n_embd, RAD_SHARD_ROW, h_shared, m.b_k, {}, own_k0, own_k1)); /* BC_GLM04_K */\n',
          'BC_GLM04_K'),
    _edit('glm04-v',
          '                                    g.n_embd, RAD_SHARD_ROW, h_shared, m.b_v, {}));\n',
          '                                    g.n_embd, RAD_SHARD_ROW, h_shared, m.b_v, {}, own_k0, own_k1)); /* BC_GLM04_V */\n',
          'BC_GLM04_V'),
    _edit('glm04-o',
          '                                    g.n_embd, q_dim, RAD_SHARD_COL, m.a_attn, m.b_h, {}));\n',
          '                                    g.n_embd, q_dim, RAD_SHARD_COL, m.a_attn, m.b_h, {}, own_q0, own_q1)); /* BC_GLM04_OPROJ */\n',
          'BC_GLM04_OPROJ'),
    _edit('glm04-gu',
          '                                    m.a_h, m.b_gu, {g.n_ff, g.n_ff}));\n',
          '                                    m.a_h, m.b_gu, {g.n_ff, g.n_ff}, own_f0, own_f1)); /* BC_GLM04_GU */\n',
          'BC_GLM04_GU'),
    _edit('glm04-down',
          '                                    g.n_embd, g.n_ff, RAD_SHARD_COL, m.a_ffn, m.b_h, {}));\n',
          '                                    g.n_embd, g.n_ff, RAD_SHARD_COL, m.a_ffn, m.b_h, {}, own_f0, own_f1)); /* BC_GLM04_DOWN */\n',
          'BC_GLM04_DOWN'),
    _edit('glm04-vocab',
          '                          {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());\n\n    m.op_embed',
          '                          {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());\n    if (g.tp_owned) { /* BC_GLM04_VOCAB: the vocabulary keeps the even split, given as explicit spans (as rad0018) */\n        RAD_ARCH_TRY(rad_weight_shard_span(b, m.w_tok, g.vocab_off, g.vocab_off + g.n_vocab));\n        RAD_ARCH_TRY(rad_weight_shard_span(b, m.w_lm_head, g.vocab_off, g.vocab_off + g.n_vocab));\n    }\n\n    m.op_embed',
          'BC_GLM04_VOCAB'),
    _edit('glm04-dflash1',
          '            RAD_ARCH_TRY(declare_muse_dflash(',
          '            if (g.tp_owned) { /* BC_GLM04_DFLASH1 */\n                fprintf(stderr, "radiance: museglimmer: --tp-ownership supports the DFlash2 drafter only\\n");\n                return RAD_E_UNSUPPORTED;\n            }\n            RAD_ARCH_TRY(declare_muse_dflash(',
          'BC_GLM04_DFLASH1'),
))

GEOMETRY = FilePatch(path='arch/common/rad_arch.h', language="none", description='GLM04 drafter geometry', edits=(
    _edit('glm04-q-split-field',
          '    int64_t own_kv_first[MAX_RANKS] = {};\n',
          "    int64_t own_kv_first[MAX_RANKS] = {};\n    int64_t own_q_split[MAX_RANKS] = {}; /* BC_GLM04_Q_FIELD: every rank's query heads */\n",
          'BC_GLM04_Q_FIELD'),
    _edit('glm04-q-split-fill',
          '            g.own_kv_first[i] = kvf[i];\n',
          '            g.own_kv_first[i] = kvf[i];\n            g.own_q_split[i] = q[i]; /* BC_GLM04_Q_FILL */\n',
          'BC_GLM04_Q_FILL'),
    _edit('glm04-drafter-allow',
          '        if (target.kv_copied) {\n            fprintf(stderr, "radiance: --tp-ownership: the %s drafter cannot follow a target with a copied KV "\n                            "head (kvfirst) yet\\n", what);\n            return RAD_E_UNSUPPORTED;\n        }\n',
          '        /* BC_GLM04_DRAFTER_ALLOW: a copied KV head is followed by the query split, in the loop below. */\n',
          'BC_GLM04_DRAFTER_ALLOW'),
    _edit('glm04-drafter-scale',
          '        for (int i = 0; ok && i < W; ++i) {\n            const int64_t kvn = target.own_kv_split[i] * dg.n_head_kv_all;\n            const int64_t ffn = target.own_ff_split[i] * dg.n_ff_all;\n            ok = kvn % target.n_head_kv_all == 0 && ffn % target.n_ff_all == 0;\n            kv[i] = kvn / target.n_head_kv_all;\n            ff[i] = ffn / target.n_ff_all;\n            ok = ok && kv[i] > 0 && ff[i] > 0;\n        }\n',
          "        /* BC_GLM04_DRAFTER_SCALE: with a copied target head the drafter takes its KV heads from the target's QUERY split (its\n         * own query heads in the same proportions, whole groups of its KV heads, no copies), and its feed-forward rows in the\n         * target's proportions rounded to whole scale blocks, the last rank taking the rest. */\n        const int64_t dgrp  = dg.n_head_kv_all > 0 ? dg.n_head_all / dg.n_head_kv_all : 0;\n        const int64_t block = dg.n_ff_all % 256 == 0 ? 256 : 128;   /* the widest scale group a container uses */\n        int64_t tff = 0, dff = 0;\n        for (int i = 0; ok && i < W; ++i) {\n            if (target.kv_copied) {\n                const int64_t qn = target.own_q_split[i] * dg.n_head_all;\n                ok = dgrp > 0 && target.n_head_all > 0 && qn % target.n_head_all == 0 &&\n                     (qn / target.n_head_all) % dgrp == 0;\n                if (!ok) break;\n                kv[i] = qn / target.n_head_all / dgrp;\n                tff += target.own_ff_split[i];\n                const int64_t end = i == W - 1 ? dg.n_ff_all\n                    : (tff * dg.n_ff_all + target.n_ff_all * block / 2) / (target.n_ff_all * block) * block;\n                ff[i] = end - dff;\n                dff = end;\n            } else {\n                const int64_t kvn = target.own_kv_split[i] * dg.n_head_kv_all;\n                const int64_t ffn = target.own_ff_split[i] * dg.n_ff_all;\n                ok = kvn % target.n_head_kv_all == 0 && ffn % target.n_ff_all == 0;\n                kv[i] = kvn / target.n_head_kv_all;\n                ff[i] = ffn / target.n_ff_all;\n            }\n            ok = ok && kv[i] > 0 && ff[i] > 0;\n        }\n",
          'BC_GLM04_DRAFTER_SCALE'),
))

PATCHES = (PLUGIN, GEOMETRY)
