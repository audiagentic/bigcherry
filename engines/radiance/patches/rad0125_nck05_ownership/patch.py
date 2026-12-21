"""Explicit zero attention and separate shared spans for opted-in architectures."""

import re

from bigcherry.patcher import Edit, FilePatch


def edit(name, old, new, guard):
    return Edit(
        id="nck05-" + name,
        anchor=re.escape(old),
        mode="replace",
        text=new,
        guard=re.escape(guard),
        expect_matches=1,
        max_span_lines=6,
        rationale="NCK05: only an opted-in plugin can omit attention and dense branches.",
    )


PATCHES = (
    FilePatch(
        path="arch/common/rad_arch.h",
        language="none",
        description="TP ranks with distinct work",
        edits=(
            edit(
                "fields",
                "    bool    tp_owned_ok  = false;",
                """    bool    tp_owned_ok  = false;
    /* NCK05_FIELDS */
    bool nck_owned_ok = false;
    int64_t own_shared = 0, own_shared_lo = 0, own_shared_all = 0;
    /* NCK05_END */""",
                "NCK05_FIELDS",
            ),
            edit(
                "key",
                '"lv", "kvfirst" }; /* BC_GLM03_KEY */',
                '"lv", "kvfirst", "shx" }; /* BC_GLM03_KEY */',
                '"kvfirst", "shx"',
            ),
            edit(
                "shared",
                """        if (!why) {
            const int64_t grp = g.n_head_all / g.n_head_kv_all;""",
                """        int64_t shx[MAX_RANKS] = {};
        int ns = -1;
        if (!why && (!bc_own_spec_get(spec, "shx", shx, &ns) ||
                     (g.nck_owned_ok ? (ns != W || nkvf != W || nlk != W) : ns >= 0)))
            why = "shx requires explicit support, q, kvfirst and both linear head lists";
        if (!why) {
            const int64_t grp = g.n_head_all / g.n_head_kv_all;""",
                "shx requires explicit support",
            ),
            edit(
                "check",
                """                if (nq < 0) q[i] = kv[i] * grp;""",
                """                if (g.nck_owned_ok) {
                    // Bound before sums and products. This plugin quantizes in groups of 128.
                    if (kv[i] > g.n_head_kv_all || kvf[i] > g.n_head_kv_all - kv[i] ||
                        q[i] > g.n_head_all || ff[i] > g.n_ff_all || ff[i] % 128 ||
                        shx[i] > g.n_ff_all || shx[i] % 128 || lk[i] != lv[i] ||
                        lk[i] < 0 || lk[i] > g.n_ff_all || lk[i] % 2) {
                        why = "invalid or unaligned Nano share";
                        break;
                    }
                    sff += ff[i];
                    g.own_shared_all += shx[i];
                    if (!kv[i] && !q[i] && !kvf[i]) continue;
                    if (!kv[i] || !q[i]) {
                        why = "empty attention needs empty q, kv and kvfirst";
                        break;
                    }
                }
                if (nq < 0) q[i] = kv[i] * grp;""",
                "unaligned Nano share",
            ),
            edit(
                "dense",
                "q[i] <= 0 || kv[i] <= 0 || ff[i] <= 0 ||",
                "q[i] <= 0 || kv[i] <= 0 || (!g.nck_owned_ok && ff[i] <= 0) ||",
                "!g.nck_owned_ok && ff[i]",
            ),
            edit(
                "empty-gdp",
                "(nlk >= 0 && (lk[i] <= 0 || lv[i] <= 0))",
                "(!g.nck_owned_ok && nlk >= 0 && (lk[i] <= 0 || lv[i] <= 0))",
                "!g.nck_owned_ok && nlk",
            ),
            edit(
                "sum",
                "sq += q[i]; skv += kv[i]; sff += ff[i];",
                "sq += q[i]; skv += kv[i]; if (!g.nck_owned_ok) sff += ff[i];",
                "!g.nck_owned_ok) sff",
            ),
            edit(
                "zero",
                """        g.attn_zero  = false;
        g.n_head     = q[r];""",
                """        g.attn_zero  = !q[r];
        g.own_shared = shx[r];
        g.own_shared_lo = first(shx);
        g.n_head     = q[r];""",
                "g.own_shared_lo = first(shx)",
            ),
        ),
    ),
)
