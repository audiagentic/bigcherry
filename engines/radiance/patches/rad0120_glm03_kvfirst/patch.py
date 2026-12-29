"""rad0120 (GLM03): `kvfirst` in --tp-ownership, so two ranks can hold the same KV head and split its query group.

rad0018 gives every rank's KV heads as the prefix sum of the `kv` shares and refuses a rank whose query heads are not
whole groups of its own KV heads. A model with fewer KV heads than a useful split needs (two KV heads of sixteen query
heads over three cards) then has no split. `kvfirst=` names each rank's first KV head:

    kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=..      ranks 0 and 1 both hold KV head 0 and take half of its group each

With `kvfirst` the `kv` shares may sum to more than the model's KV heads (a copied head); `q` is required and sums to
the model's query heads; each rank's query range lies inside the groups of its KV heads and reads every one of them.
Query ranges are prefix sums of `q`, so they cannot overlap. A KV head held by no rank cannot pass those checks: the
query ranges cover every group and each lies inside its rank's heads. Without `kvfirst` nothing changes.

Geom gains every rank's first KV head (own_kv_first) and kv_copied. The blocks already take a rank's KV head from
own_kv_lo / kv_off, which follow `kvfirst`. A drafter under a copied head is refused: rad0019 scales it from the
target's KV shares, which no longer sum to the head count (GLM04 scales it from the query split).
"""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch

# The config_test inventory value. Test data only.
EXAMPLE = "kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120"


def _edit(id: str, before: str, after: str, *, guard: str, max_span: int | None = None, why: str = "") -> Edit:
    return Edit(
        id=id,
        anchor=re.escape(before),
        mode="replace",
        text=after,
        guard=re.escape(guard),
        expect_matches=1,
        max_span_lines=max_span or max(6, before.count("\n") + 1),
        rationale=why or "GLM03: a copied KV head under --tp-ownership",
    )


CONFIG = FilePatch(path="core/config.cpp", language="none", description="GLM03 help text", edits=(
    _edit(
        "glm03-help",
        "                \"delta-net key/value heads), checked against the model at load\",\n",
        "                \"delta-net key/value heads), checked against the model at load; BC_GLM03_HELP:\\n\"\n"
        "                \"kvfirst=.. names each rank's first KV head, so ranks can share one (q required)\",\n",
        guard="BC_GLM03_HELP",
        max_span=2,
    ),
))

CONFIG_TEST = FilePatch(path="tests/bc_rad0018_options.inc", language="none", description="GLM03 option value (in rad0018's own file)", edits=(
    _edit(
        "glm03-config-test",
        '"kv=1,1,2;ffn=5120,4864,7424;lk=4,4,8;lv=12,12,24" } }, /* BC_VTP14_N2_CONFIG_TEST */',
        f'"{EXAMPLE}" }} }}, /* BC_VTP14_N2_CONFIG_TEST BC_GLM03_CONFIG_TEST */',
        guard="BC_GLM03_CONFIG_TEST",
        max_span=2,
    ),
))

RAD_ARCH = FilePatch(path="arch/common/rad_arch.h", language="none", description="GLM03 geometry", edits=(
    _edit(
        "glm03-spec-key",
        "    static const char* const keys[] = { \"q\", \"kv\", \"ffn\", \"lk\", \"lv\" };\n",
        "    static const char* const keys[] = { \"q\", \"kv\", \"ffn\", \"lk\", \"lv\", \"kvfirst\" }; /* BC_GLM03_KEY */\n",
        guard="BC_GLM03_KEY",
        max_span=2,
    ),
    _edit(
        "glm03-geom-fields",
        "    int64_t own_kv_split[MAX_RANKS] = {}, own_ff_split[MAX_RANKS] = {};\n",
        "    int64_t own_kv_split[MAX_RANKS] = {}, own_ff_split[MAX_RANKS] = {};\n"
        "    /* BC_GLM03_GEOM: every rank's first KV head, and whether two ranks hold the same head (kvfirst). */\n"
        "    int64_t own_kv_first[MAX_RANKS] = {};\n"
        "    bool    kv_copied = false;\n",
        guard="BC_GLM03_GEOM:",
        max_span=2,
    ),
    _edit(
        "glm03-checks",
        "        if (!why) {\n"
        "            const int64_t grp = g.n_head_all / g.n_head_kv_all;\n"
        "            int64_t sq = 0, skv = 0, sff = 0;\n"
        "            for (int i = 0; i < W && !why; ++i) {\n"
        "                if (nq < 0) q[i] = kv[i] * grp;\n"
        "                if (q[i] <= 0 || kv[i] <= 0 || ff[i] <= 0 || (nlk >= 0 && (lk[i] <= 0 || lv[i] <= 0)))\n"
        "                    why = \"every share must be positive\";\n"
        "                else if (q[i] != kv[i] * grp)\n"
        "                    why = \"each rank's query heads must be whole groups of its own KV heads\";\n"
        "                sq += q[i]; skv += kv[i]; sff += ff[i];\n"
        "            }\n"
        "            if (!why && (sq != g.n_head_all || skv != g.n_head_kv_all || sff != g.n_ff_all))\n"
        "                why = \"the shares must sum to this model's query heads, KV heads and feed-forward rows\";\n"
        "        }\n",
        "        /* BC_GLM03_CHECKS: kvfirst names each rank's first KV head; absent, it is the prefix sum of kv. */\n"
        "        int64_t kvf[MAX_RANKS] = {};\n"
        "        int nkvf = -1;\n"
        "        if (!why && !bc_own_spec_get(spec, \"kvfirst\", kvf, &nkvf))\n"
        "            why = \"kvfirst is not a list of whole head numbers\";\n"
        "        else if (!why && nkvf >= 0 && (nkvf != W || nq != W))\n"
        "            why = \"kvfirst needs one first KV head a rank, and q beside it\";\n"
        "        if (!why) {\n"
        "            const int64_t grp = g.n_head_all / g.n_head_kv_all;\n"
        "            int64_t sq = 0, skv = 0, sff = 0;\n"
        "            for (int i = 0; i < W && !why; ++i) {\n"
        "                if (nq < 0) q[i] = kv[i] * grp;\n"
        "                if (nkvf < 0) kvf[i] = skv;\n"
        "                if (q[i] <= 0 || kv[i] <= 0 || ff[i] <= 0 || (nlk >= 0 && (lk[i] <= 0 || lv[i] <= 0)))\n"
        "                    why = \"every share must be positive\";\n"
        "                else if (nkvf < 0 && q[i] != kv[i] * grp)\n"
        "                    why = \"each rank's query heads must be whole groups of its own KV heads\";\n"
        "                else if (nkvf >= 0 && kvf[i] > g.n_head_kv_all - kv[i])\n"
        "                    why = \"a rank's KV heads run past the model's KV heads\";\n"
        "                else if (nkvf >= 0 && (sq < kvf[i] * grp || q[i] > (kvf[i] + kv[i]) * grp - sq))\n"
        "                    why = \"a rank's query heads lie outside the query groups of its KV heads\";\n"
        "                else if (nkvf >= 0 && (sq >= (kvf[i] + 1) * grp || sq + q[i] <= (kvf[i] + kv[i] - 1) * grp))\n"
        "                    why = \"a rank holds a KV head that none of its query heads reads\";\n"
        "                sq += q[i]; skv += kv[i]; sff += ff[i];\n"
        "            }\n"
        "            if (!why && (sq != g.n_head_all || (nkvf < 0 && skv != g.n_head_kv_all) || sff != g.n_ff_all))\n"
        "                why = \"the shares must sum to this model's query heads, KV heads and feed-forward rows\";\n"
        "        }\n",
        guard="BC_GLM03_CHECKS",
        why="long-anchor: GLM03 replaces the whole share-check block of rad0018, so a change to any of its checks fails closed",
    ),
    _edit(
        "glm03-kv-off",
        "        g.kv_off     = first(kv) * g.head_dim;\n",
        "        g.kv_off     = kvf[r] * g.head_dim; /* BC_GLM03_KV_OFF */\n",
        guard="BC_GLM03_KV_OFF",
        max_span=2,
    ),
    _edit(
        "glm03-kv-lo",
        "        g.own_kv_lo  = first(kv);\n",
        "        g.own_kv_lo  = kvf[r]; /* BC_GLM03_KV_LO */\n",
        guard="BC_GLM03_KV_LO",
        max_span=2,
    ),
    _edit(
        "glm03-splits",
        "            g.own_kv_split[i] = kv[i];\n"
        "            g.own_ff_split[i] = ff[i];\n"
        "        }\n",
        "            g.own_kv_split[i] = kv[i];\n"
        "            g.own_ff_split[i] = ff[i];\n"
        "            g.own_kv_first[i] = kvf[i];\n"
        "        }\n"
        "        { /* BC_GLM03_COPIED: every head is held, so a larger sum means a head is held twice. */\n"
        "            int64_t held = 0;\n"
        "            for (int i = 0; i < W; ++i) held += kv[i];\n"
        "            g.kv_copied = held > g.n_head_kv_all;\n"
        "        }\n",
        guard="BC_GLM03_COPIED",
    ),
    _edit(
        "glm03-drafter",
        "        const int W = dg.world, r = dg.rank;\n"
        "        int64_t kv[MAX_RANKS] = {}, ff[MAX_RANKS] = {};\n",
        "        /* BC_GLM03_DRAFTER: the KV-share scaling below assumes the shares sum to the head count. */\n"
        "        if (target.kv_copied) {\n"
        "            fprintf(stderr, \"radiance: --tp-ownership: the %s drafter cannot follow a target with a copied KV \"\n"
        "                            \"head (kvfirst) yet\\n\", what);\n"
        "            return RAD_E_UNSUPPORTED;\n"
        "        }\n"
        "        const int W = dg.world, r = dg.rank;\n"
        "        int64_t kv[MAX_RANKS] = {}, ff[MAX_RANKS] = {};\n",
        guard="BC_GLM03_DRAFTER",
    ),
))

PATCHES = (CONFIG, CONFIG_TEST, RAD_ARCH)
