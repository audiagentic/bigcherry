"""rad0033 (VTP36): the host-staged three-rank exact two-shot writes its reduced shard once.

In the two-shot's second hop a rank stores every reduced word of its shard once per peer, into its slot in that
peer's scratch (region B). Over peer access those are different cards' memories, so the copies are needed. Through
the host mailbox every rank's scratch is pinned host memory that every card maps, so the copies are the same bytes
written twice across the writer's own link: at three ranks a rank that owns 4/9 of the message sends 8/9 of it in
the second hop where 4/9 would do.

Under the new axis `ts_once` (0, 1; default 0) of the all-reduce rows, on a host-mailbox instance, a rank writes its
reduced shard once, into region B of its own slot in its own scratch (the slot of a rank's own source in its own
scratch is otherwise never used by the wide family: a rank's own contribution comes from its input), and each peer
assembles that shard from the owner's scratch instead of its own. The handshake is unchanged: the owner publishes
the step's flag after its stores have drained, and peers read only after seeing it. The slot's parity alternates per
launch as before, and a rank reaches launch k + 2 (the next writer of the same parity) only after every rank has
finished launch k, so no reader meets a later launch's bytes. The reduced words are the same, so the bits are too.

Selected per run with `--tune-pin` (rad0022), e.g. `all_reduce:nblocks=4,nthreads=256,ts_once=1`. Over peer access
the axis is ignored (reading a peer's VRAM would replace a write by a slower read).

Source-pinned to radiance v2.5.0 (e96d7d3f), after rad0032.
"""
from __future__ import annotations

import re
from pathlib import Path

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, *, guard: str, max_span: int | None = None, matches: int = 1, occurrence: int = 0) -> Edit:
    return Edit(
        id=id,
        anchor=re.escape(before),
        mode="replace",
        text=after,
        guard=re.escape(guard),
        expect_matches=matches,
        occurrence=occurrence,
        max_span_lines=max_span or max(6, before.count("\n") + 1),
        rationale=("long-anchor: the anchor is one whole construct; " if (max_span or 0) > 6 else "")
        + "VTP36: host-staged three-rank two-shot writes its reduced shard once",
    )


def _axis(tag: str) -> Edit:
    head = f"  /* BC_VTP36_TS3P_AXES_{tag.upper()} (rad0032): read by the three-rank exact two-shot only */\n"
    return _edit(
        f"ts3o-axis-{tag}",
        head,
        head +
        f'  /* BC_VTP36_TS3O_AXIS_{tag.upper()} (rad0033) */\n'
        '  { "ts_coded_min", kArTsPiecesMin, NELEM(kArTsPiecesMin), 0, "three-rank exact host BF16: minimum elements for coded duplex exchange, 0 disables" },\n'
        '  { "ts_once", kArTsDuplex, NELEM(kArTsDuplex), 0, "host-staged three-rank exact two-shot: 1 = a rank writes its reduced shard once, in its own scratch, and peers assemble from there" },\n',
        guard=f"BC_VTP36_TS3O_AXIS_{tag.upper()} ",
    )


ROWS = FilePatch(path="libr4d/r4d_rows.cpp", language="none", description="VTP36 write-once axis", edits=(
    _axis("ar"),
    _axis("ts4lane"),
    _axis("lane"),
    _edit(
        "ts3o-cfg",
        'extern "C" int r4d_cfg_ar_ts_duplex(const RadArgs* a) {\n'
        '    return TUNE(a, tAr, "ts_duplex");\n'
        "}\n",
        'extern "C" int r4d_cfg_ar_ts_duplex(const RadArgs* a) {\n'
        '    return TUNE(a, tAr, "ts_duplex");\n'
        "}\n"
        "/* BC_VTP36_TS3O_CFG (rad0033) */\n"
        'extern "C" int r4d_cfg_ar_ts_once(const RadArgs* a) {\n'
        '    return TUNE(a, tAr, "ts_once");\n'
        "}\n",
        guard="BC_VTP36_TS3O_CFG",
    ),
))

ARGS = FilePatch(path="libr4d/r4d_args.h", language="none", description="VTP36 write-once axis", edits=(
    _edit(
        "ts3o-cfg-decl",
        "int  r4d_cfg_ar_ts_duplex(const RadArgs*);\n",
        "int  r4d_cfg_ar_ts_duplex(const RadArgs*);\n"
        "int  r4d_cfg_ar_ts_once(const RadArgs*);   /* BC_VTP36_TS3O_ARGDECL (rad0033): the `ts_once` axis */\n",
        guard="BC_VTP36_TS3O_ARGDECL",
    ),
))

ENTRY = FilePatch(path="kernelcommon/rad_ar_entry.h", language="none", description="VTP36 write-once second hop", edits=(
    _edit(
        "coded3-contract", "struct Rendezvous {\n",
        Path(__file__).with_name("coded3.h").read_text(encoding="utf-8") +
        "\nstruct Rendezvous {\n"
        "    long long coded3_contract[3][9] = {};\n"
        "    bool coded3_lanes[3] = {};\n",
        guard="struct BcCoded3 {",
    ),
    _edit(
        "coded3-instance", "    long slot_bytes = 0;",
        "    BcCoded3 coded3;\n    long slot_bytes = 0;",
        guard="BcCoded3 coded3;",
    ),
    _edit(
        "coded3-cache", "    int       whole;\n    bool operator==(const CacheKey& o) const {\n",
        "    int       whole;\n    long long coded_min = 0;\n"
        "    bool operator==(const CacheKey& o) const {\n"
        "        if (coded_min != o.coded_min) return false;\n",
        guard="coded_min != o.coded_min",
    ),
    _edit(
        "coded3-larger", "                s.key.numel >= k.numel && s.in) {",
        "                s.key.coded_min == k.coded_min && s.key.numel >= k.numel && s.in) {",
        guard="s.key.coded_min == k.coded_min",
    ),
    _edit(
        "coded3-acquire", "    if (!in) return RAD_E_NOMEM;\n#if RAD_AR_EXTENDED\n    int rc = build(in, k.group,",
        "    if (!in) return RAD_E_NOMEM;\n    in->coded3.minimum = k.coded_min;\n"
        "#if RAD_AR_EXTENDED\n    int rc = build(in, k.group,",
        guard="in->coded3.minimum = k.coded_min",
    ),
    _edit(
        "coded3-setting", "    int rc = acquire(CacheKey{ group, rank, world, dt, numel, host, g.whole }, &in, g.row_window,\n"
        "                     g.model_window);",
        "    const long long coded_min = host && world == 3 && dt == 0\n"
        "        ? pgeti_hi(p, n_p, \"ts_coded_min\", 0) : 0;\n"
        "    if (coded_min < 0 || (coded_min && numel > 0x7fffffffLL)) return RAD_E_SHAPE;\n"
        "    int rc = acquire(CacheKey{ group, rank, world, dt, numel, host, g.whole, coded_min }, &in, g.row_window,\n"
        "                     g.model_window);\n"
        "    if (rc == RAD_OK && coded_min) {\n"
        "        auto& rv = rv_for(group);\n"
        '        const bool overlap = pgeti_hi(p, n_p, "overlap", 0) != 0;\n'
        "        if (!BcCoded3::agree(rv.coded3_lanes, rank, overlap, [&] {\n"
        "                return rv_barrier_impl(rv, rank, world) == RAD_OK;\n"
        "            })) { release(in); return RAD_E_STATE; }\n"
        "    }\n",
        guard="g.whole, coded_min",
    ),
    _edit(
        "coded3-room", "    int maxb = 0, nb_design = 0, max_peers = 0;\n",
        "    in->coded3.plain_bytes = in->slot_bytes;\n"
        "    const long coded_bytes = in->coded3.bytes(cap_numel);\n"
        "    if (coded_bytes < 0) return RAD_E_SHAPE;\n"
        "    if (coded_bytes > in->slot_bytes) {\n"
        "        in->slot_bytes = coded_bytes;\n        in->slot16 = coded_bytes / 16;\n    }\n"
        "    int maxb = 0, nb_design = 0, max_peers = 0;\n",
        guard="in->coded3.plain_bytes = in->slot_bytes",
    ),
    _edit(
        "coded3-publish", "        rv.scratch[rank] = sc;\n",
        "        if (world == 3) {\n"
        "            const long long descriptor[] = {in->coded3.minimum, in->slot_bytes, in->coded3.plain_bytes,\n"
        "                in->nb_cap, in->shard_wd_ok, in->shard_wd[0], in->shard_wd[1], in->shard_wd[2], in->window};\n"
        "            std::memcpy(rv.coded3_contract[rank], descriptor, sizeof descriptor);\n"
        "        }\n        rv.scratch[rank] = sc;\n",
        guard="rv.coded3_contract[rank]",
    ),
    _edit(
        "coded3-agree", "    RvFailGuard peer_guard(rv, rank, world);\n",
        "    RvFailGuard peer_guard(rv, rank, world);\n"
        "    if (world == 3) {\n"
        "        for (int peer = 1; peer < world; ++peer) {\n"
        "            const auto& base = rv.coded3_contract[0];\n"
        "            const auto& other = rv.coded3_contract[peer];\n"
        "            if ((base[0] || other[0]) && std::memcmp(base, other, sizeof base)) return RAD_E_STATE;\n"
        "        }\n    }\n"
        "    if (in->coded3.minimum) {\n"
        "        const long long pinned = (long long)nslots * in->slot_bytes + (flag_words + 2L * maxb) * 4L + kWakeBytes;\n"
        '        std::fprintf(stderr, "[" RAD_AR_TAG "] coded3 rank=%d min=%lld slot_bytes=%ld pinned_bytes=%lld\\n",\n'
        "                     rank, in->coded3.minimum, in->slot_bytes, pinned);\n"
        "    }\n",
        guard="rv.coded3_contract[peer]",
    ),
    _edit(
        "coded3-duplex", "c.in->shard_wd, off) * 16 <= c.in->slot_bytes)",
        "c.in->shard_wd, off) * 16 <= c.in->coded3.plain_bytes)",
        guard="<= c.in->coded3.plain_bytes",
    ),
    _edit(
        "coded3-launch", "    traffic_twoshot(c.in, c.numel, weights, kTrTwoShot);\n    /* BC_VTP36_TS3P_PIECES",
        "    traffic_twoshot(c.in, c.numel, weights, kTrTwoShot);\n"
        "    if (in->coded3.minimum && in->coded3.eligible(c.numel, weights, in->nb_cap,\n"
        "            RAD_AR_FN(geti_or)(a, \"overlap\", 0) != 0)) {\n"
        "        RAD_AR_TRY(\"ar_coded3\", RAD_AR_FN(ar_coded3)(in->peer_scratch, in->peer_flags,\n"
        "            in->my_scratch, in->my_flags, in->my_seq, in->slot16, c.inp, c.out, c.numel,\n"
        "            in->rank, (long)(uintptr_t)s, c.drain, c.acq, c.pub, weights));\n"
        "        return RAD_OK;\n    }\n    /* BC_VTP36_TS3P_PIECES",
        guard="in->coded3.eligible(",
    ),
    _edit(
        "ts3o-entry",
        '    RAD_AR_TRY("ar_twoshot_3rank_exact",\n'
        "        RAD_AR_FN(ar_twoshot_3rank_exact_wp)(weights, ts_pieces, ts_fuse, in->peer_scratch[0], in->peer_scratch[1],\n",
        "    /* BC_VTP36_TS3O_ENTRY (rad0033): through the host mailbox every card maps every rank's scratch, so the\n"
        "     * reduced shard is written once and read from its owner's scratch. Not over peer access. */\n"
        "    const long ts_once = (in->host && RAD_AR_FN(cfg_ar_ts_once)(a) != 0) ? 1L : 0L;\n"
        '    RAD_AR_TRY("ar_twoshot_3rank_exact",\n'
        "        RAD_AR_FN(ar_twoshot_3rank_exact_wp)(weights, ts_pieces, ts_fuse, ts_once, in->peer_scratch[0],\n"
        "                                   in->peer_scratch[1],\n",
        guard="BC_VTP36_TS3O_ENTRY",
    ),
))

KERNEL = FilePatch(path="libr4d/r4d_ar_twoshot_Nrank_exact.hip", language="none", description="VTP36 write-once second hop", edits=(
    _edit(
        "coded3-launcher",
        "void r4d_ar_twoshot_8rank_exact_coded(const long* peer_scratch, const long* peer_flags,\n",
        Path(__file__).with_name("coded3.inc").read_text(encoding="utf-8") +
        "\nvoid r4d_ar_twoshot_8rank_exact_coded(const long* peer_scratch, const long* peer_flags,\n",
        guard="void r4d_ar_coded3(const long* scratch",
    ),
    _edit(
        "ts3o-kparam",
        "    int ts_fuse /* BC_VTP36_TS3P_KPARAM (rad0032): in pieces, a step's first hop and assemble as one loop */) {\n",
        "    int ts_fuse /* BC_VTP36_TS3P_KPARAM (rad0032): in pieces, a step's first hop and assemble as one loop */,\n"
        "    int4* ts_self /* BC_VTP36_TS3O_KPARAM (rad0033): this rank's own scratch to write its reduced shard once\n"
        "                     into; null for upstream's copy per peer */) {\n",
        guard="BC_VTP36_TS3O_KPARAM",
    ),
    _edit(
        "ts3o-kmacro",
        "    unsigned int* gate_ctr, int pieces_arg, long long* tl_all, int ts_fuse\n"
        "/* BC_VTP36_TS3P_KMACRO (rad0032): the fused step follows upstream's per-launch timeline */\n"
        "#define R4D_ARTS_ARGS in4, peers, my_base, my_flags, out4, seq_ctrs, sh, slot_stride16, rank,    \\\n"
        "    drain, acq, pub, gate, gate_ctr, pieces_arg, tl_all, ts_fuse\n",
        "    unsigned int* gate_ctr, int pieces_arg, long long* tl_all, int ts_fuse,    \\\n"
        "    int4* ts_self\n"
        "/* BC_VTP36_TS3P_KMACRO (rad0032); BC_VTP36_TS3O_KMACRO (rad0033): rank's own scratch */\n"
        "#define R4D_ARTS_ARGS in4, peers, my_base, my_flags, out4, seq_ctrs, sh, slot_stride16, rank,    \\\n"
        "    drain, acq, pub, gate, gate_ctr, pieces_arg, tl_all, ts_fuse, ts_self\n",
        guard="BC_VTP36_TS3O_KMACRO",
    ),
    _edit(
        "ts3o-launch-sig",
        "                              long ts_fuse = 0 /* BC_VTP36_TS3P_LAUNCH_SIG (rad0032) */) {\n",
        "                              long ts_fuse = 0 /* BC_VTP36_TS3P_LAUNCH_SIG (rad0032) */,\n"
        "                              long ts_once = 0 /* BC_VTP36_TS3O_LAUNCH_SIG (rad0033) */) {\n",
        guard="BC_VTP36_TS3O_LAUNCH_SIG",
    ),
    _edit(
        "ts3o-launch-arg",
        "(int)ts_fuse /* BC_VTP36_TS3P_LAUNCH_ARG_GATED */",
        "(int)ts_fuse /* BC_VTP36_TS3P_LAUNCH_ARG_GATED */, ts_once ? (int4*)my_scratch : nullptr /* BC_VTP36_TS3O_LAUNCH_ARG_GATED */",
        guard="BC_VTP36_TS3O_LAUNCH_ARG_GATED",
    ),
    _edit(
        "ts3o-launch-arg-plain",
        "(int)ts_fuse /* BC_VTP36_TS3P_LAUNCH_ARG_PLAIN */",
        "(int)ts_fuse /* BC_VTP36_TS3P_LAUNCH_ARG_PLAIN */, ts_once ? (int4*)my_scratch : nullptr /* BC_VTP36_TS3O_LAUNCH_ARG_PLAIN */",
        guard="BC_VTP36_TS3O_LAUNCH_ARG_PLAIN",
    ),
    _edit(
        "ts3o-kself",
        "  int4* my_out = out4 + (size_t)R4D_TS_OFF(rank);\n",
        "  int4* my_out = out4 + (size_t)R4D_TS_OFF(rank);\n"
        "  // BC_VTP36_TS3O_KSELF (rad0033): written once, the reduced shard goes to region B of this rank's own slot\n"
        "  // in its own scratch (a slot nothing else uses: a rank's own contribution comes from its input), which a\n"
        "  // host-mailbox peer maps and assembles from. The pointer is its own kernel argument and the once form its\n"
        "  // own loop: a first form, which derived the pointer from the restrict my_base and chose the store inside\n"
        "  // the fold's loop, made the upstream fold 13x slower on gfx1100 with the option off.\n"
        "  const bool ts_once = ts_self != nullptr;\n"
        "  int4* const ts_self_b = ts_self + ((size_t)parity * WS + rank) * (size_t)slot_stride16 + sh_max;\n",
        guard="BC_VTP36_TS3O_KSELF",
    ),
    _edit(
        "ts3o-kstore",
        "      my_out[k] = o;\n"
        "#pragma unroll\n"
        "      for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;  // region B\n"
        "    }\n"
        "  };\n",
        "      my_out[k] = o;\n"
        "#pragma unroll\n"
        "      for (int p = 0; p < NPEERS; ++p) pa[p][sh_max + k] = o;  // region B\n"
        "    }\n"
        "  };\n"
        "  // BC_VTP36_TS3O_KSTORE (rad0033): the same fold with the reduced word stored once. A loop of its own, so the\n"
        "  // loop above stays the upstream one.\n"
        "  auto reduce2_once = [&](int j) {\n"
        "    const int p0 = w0 + j * pw, p1 = p0 + pw < w1 ? p0 + pw : w1;\n"
        "    const int my_lim = p1 < R4D_TS_LEN(rank) ? p1 : R4D_TS_LEN(rank);\n"
        "    for (int k = p0 + tid; k < my_lim; k += nt) {\n"
        "      float acc[LANES];\n"
        "#pragma unroll\n"
        "      for (int l = 0; l < LANES; ++l) acc[l] = 0.0f;\n"
        "#pragma unroll\n"
        "      for (int r = 0; r < WS; ++r) {\n"
        "        const int4 v = src[r][k];\n"
        "        const T* pv = reinterpret_cast<const T*>(&v);\n"
        "#pragma unroll\n"
        "        for (int l = 0; l < LANES; ++l) acc[l] += r4d_ar_to_f(pv[l]);\n"
        "      }\n"
        "      int4 o;\n"
        "      T* po = reinterpret_cast<T*>(&o);\n"
        "#pragma unroll\n"
        "      for (int l = 0; l < LANES; ++l) r4d_ar_from_f(acc[l], po[l]);\n"
        "      my_out[k] = o;\n"
        "      ts_self_b[k] = o;\n"
        "    }\n"
        "  };\n"
        "  auto ts_reduce = [&](int j) {\n"
        "    if (ts_once) reduce2_once(j);\n"
        "    else reduce2(j);\n"
        "  };\n",
        guard="BC_VTP36_TS3O_KSTORE",
    ),
    _edit(
        "ts3o-kstep",
        "        push_assemble(j + 1, j - 1);\n"
        "        reduce2(j);\n"
        "      } else {\n"
        "        if (j + 1 < pieces) push1(j + 1);\n"
        "        reduce2(j);\n"
        "        if (j > 0) assemble(j - 1);\n"
        "      }\n",
        "        push_assemble(j + 1, j - 1);\n"
        "        ts_reduce(j);  /* BC_VTP36_TS3O_KSTEP (rad0033): the once form where asked */\n"
        "      } else {\n"
        "        if (j + 1 < pieces) push1(j + 1);\n"
        "        ts_reduce(j);\n"
        "        if (j > 0) assemble(j - 1);\n"
        "      }\n",
        guard="BC_VTP36_TS3O_KSTEP",
        max_span=8,
    ),
    _edit(
        "ts3o-kload",
        "      const int4* srcB = my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;\n",
        "      /* BC_VTP36_TS3O_KLOAD: the owner's own slot in the owner's scratch, or its slot in mine */\n"
        "      const int4* srcB = (ts_once ? (const int4*)peers.scratch[p] : my_base) +\n"
        "                         ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;\n",
        guard="BC_VTP36_TS3O_KLOAD",
    ),
    _edit(
        "ts3o-kload-fused",
        "    return my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;\n",
        "    /* BC_VTP36_TS3O_KFUSED (rad0033): as the assemble's source above */\n"
        "    return (ts_once ? (const int4*)peers.scratch[p] : my_base) +\n"
        "           ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;\n",
        guard="BC_VTP36_TS3O_KFUSED",
    ),
    _edit(
        "ts3o-wrapper-sig",
        "void r4d_ar_twoshot_3rank_exact_wp(const int* shard_weights, long pieces, long fuse, long peer_scratch0,\n",
        "void r4d_ar_twoshot_3rank_exact_wp(const int* shard_weights, long pieces, long fuse,\n"
        "                                   long once /* BC_VTP36_TS3O_WRAPPER_SIG (rad0033) */, long peer_scratch0,\n",
        guard="BC_VTP36_TS3O_WRAPPER_SIG",
    ),
    _edit(
        "ts3o-wrapper-call",
        "                       pieces, 0L, 0L, false, fuse);\n",
        "                       pieces, 0L, 0L, false, fuse, once /* BC_VTP36_TS3O_WRAPPER_CALL */);\n",
        guard="BC_VTP36_TS3O_WRAPPER_CALL",
    ),
))

HEADER = FilePatch(path="libr4d/r4d.h", language="none", description="VTP36 write-once second hop", edits=(
    _edit(
        "coded3-declaration",
        "void r4d_ar_twoshot_8rank_exact_coded(const long* peer_scratch, const long* peer_flags,\n",
        "void r4d_ar_coded3(const long*, const long*, long, long, long, long, long, long, long, long,\n"
        "                   long, long, long, long, const int*);\n"
        "void r4d_ar_twoshot_8rank_exact_coded(const long* peer_scratch, const long* peer_flags,\n",
        guard="void r4d_ar_coded3(const long*, const long*",
    ),
    _edit(
        "ts3o-decl",
        "void r4d_ar_twoshot_3rank_exact_wp(const int* shard_weights, long pieces, long fuse, long peer_scratch0,\n",
        "/* BC_VTP36_TS3O_DECL (rad0033): `once` 1, host mailbox only: a rank writes its reduced shard once, in its own\n"
        " * scratch, and its peers assemble from there. */\n"
        "void r4d_ar_twoshot_3rank_exact_wp(const int* shard_weights, long pieces, long fuse, long once,\n"
        "                                   long peer_scratch0,\n",
        guard="BC_VTP36_TS3O_DECL",
    ),
))

PATCHES = (ROWS, ARGS, ENTRY, KERNEL, HEADER)
