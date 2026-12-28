"""rad0032 (VTP36): the three-rank exact two-shot can run in pieces and with the duplex shard weights.

A host-staged three-rank world with one rank behind a narrower link is link-bound in prefill: with the settled
quadratic weights (rad0021) the rank behind the narrow link sends nearly its whole message in the two-shot's first
hop and receives nearly the whole result in its second, so in the lockstep form its link carries one direction at a
time and a call costs about twice the link's one-way time. Upstream already has both remedies, for eight ranks only:

* pieces (`r4d_ar_twoshot_wide_exact_body`, PIECED): each block's words run as a pipeline of K pieces, piece j+1's
  first hop sharing the link with piece j's second, so both directions carry bytes at once;
* the duplex weights (`r4d_ar_weights_duplex`, r4d_ar_links.h): the table that minimises the link time when both
  directions run at once; the rank behind a link of half the rate then owns no shard.

This patch offers both to the three-rank two-shot as two axes of the all-reduce rows, pinned per run with
`--tune-pin` (rad0022), e.g. `all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_duplex=1`:

* `ts_pieces` (1, 2, 4, 8; default 1): the piece count of a three-rank two-shot of at least the instance's piece
  floor (upstream's 262144 elements); smaller messages keep one piece.
* `ts_duplex` (0, 1; default 0): where the settled link weights apply, use the duplex table instead, if the shard
  pair it gives fits the slot (else the settled table).

Which rank owns a word and how a block's words are cut into pieces change only when a word crosses which link, never
its fold (fp32, ascending rank), so every setting gives the bits of the default. With both axes at their defaults the
launch is the one rad0021/rad0024 make. The axes are declared on every all-reduce tunable table, as `ts_min` is, so
one pin is legal for every row the op resolves to; other world sizes do not read them.

Source-pinned to radiance v2.5.0 (e96d7d3f), after rad0021 and rad0024.
"""
from __future__ import annotations

import re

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
        rationale=("long-anchor: the anchor is one whole launch statement; " if (max_span or 0) > 6 else "")
        + "VTP36: three-rank two-shot pieces and duplex weights",
    )


def _axes(table: str, tag: str) -> Edit:
    head = f"static const RadTunable {table}[] = {{\n"
    return _edit(
        f"ts3p-axes-{tag}",
        head,
        head +
        f'  /* BC_VTP36_TS3P_AXES_{tag.upper()} (rad0032): read by the three-rank exact two-shot only */\n'
        '  { "ts_pieces", kArTsPieces, NELEM(kArTsPieces), 1, "three-rank exact two-shot: pieces a block runs as a pipeline (both link directions at once); 1 = lockstep" },\n'
        '  { "ts_pieces_low", kArTsPiecesLow, NELEM(kArTsPiecesLow), 1, "three-rank exact two-shot: pieces per block below the piece floor" },\n'
        '  { "ts_pieces_low_min", kArTsPiecesLowMin, NELEM(kArTsPiecesLowMin), 0, "three-rank exact two-shot: elements from which ts_pieces_low applies; smaller messages run in one piece" },\n'
        '  { "ts_pieces_min", kArTsPiecesMin, NELEM(kArTsPiecesMin), 0, "three-rank exact two-shot: elements from which ts_pieces applies; 0 = the instance piece floor" },\n'
        '  { "ts_fuse", kArTsDuplex, NELEM(kArTsDuplex), 0, "three-rank exact two-shot in pieces: 1 = a step sends the next piece and assembles the previous one in one loop, so both link directions carry bytes at once" },\n'
        '  { "ts_duplex", kArTsDuplex, NELEM(kArTsDuplex), 0, "three-rank exact two-shot: 1 = the duplex link weights where the settled ones apply" },\n',
        guard=f"BC_VTP36_TS3P_AXES_{tag.upper()} ",
    )


ROWS = FilePatch(path="libr4d/r4d_rows.cpp", language="none", description="VTP36 three-rank two-shot axes", edits=(
    _edit(
        "ts3p-values",
        "static const int64_t kArTsMin[]    = { 0, 16384, 32768, 65536, 131072, 262144 };\n",
        "static const int64_t kArTsMin[]    = { 0, 16384, 32768, 65536, 131072, 262144 };\n"
        "/* BC_VTP36_TS3P_VALUES (rad0032): the three-rank exact two-shot's piece count and weight rule. */\n"
        "static const int64_t kArTsPieces[] = { 1, 2, 4, 8, 16 };\n"
        "static const int64_t kArTsPiecesLow[] = { 1, 2, 4 };\n"
        "static const int64_t kArTsPiecesLowMin[] = { 0, 24576, 32768, 40960, 45056, 49152, 53248, 61440, 73728, 98304 };\n"
        "static const int64_t kArTsDuplex[] = { 0, 1 };\n"
        "static const int64_t kArTsPiecesMin[] = { 0, 524288, 1048576, 2097152, 4194304, 8388608 };\n",
        guard="BC_VTP36_TS3P_VALUES",
    ),
    _axes("tAr", "ar"),
    _axes("tArTs4Lane", "ts4lane"),
    _axes("tArLane", "lane"),
    _edit(
        "ts3p-cfg",
        'extern "C" long r4d_cfg_ar_ts_min(const RadArgs* a) {\n'
        '    return (long)tune_i(a, tAr, NELEM(tAr), "ts_min");\n'
        "}\n",
        'extern "C" long r4d_cfg_ar_ts_min(const RadArgs* a) {\n'
        '    return (long)tune_i(a, tAr, NELEM(tAr), "ts_min");\n'
        "}\n"
        "/* BC_VTP36_TS3P_CFG (rad0032) */\n"
        'extern "C" int r4d_cfg_ar_ts_pieces(const RadArgs* a) {\n'
        '    return TUNE(a, tAr, "ts_pieces");\n'
        "}\n"
        'extern "C" int r4d_cfg_ar_ts_pieces_low(const RadArgs* a) {\n'
        '    return TUNE(a, tAr, "ts_pieces_low");\n'
        "}\n"
        'extern "C" long r4d_cfg_ar_ts_pieces_low_min(const RadArgs* a) {\n'
        '    return (long)tune_i(a, tAr, NELEM(tAr), "ts_pieces_low_min");\n'
        "}\n"
        'extern "C" long r4d_cfg_ar_ts_pieces_min(const RadArgs* a) {\n'
        '    return (long)tune_i(a, tAr, NELEM(tAr), "ts_pieces_min");\n'
        "}\n"
        'extern "C" int r4d_cfg_ar_ts_fuse(const RadArgs* a) {\n'
        '    return TUNE(a, tAr, "ts_fuse");\n'
        "}\n"
        'extern "C" int r4d_cfg_ar_ts_duplex(const RadArgs* a) {\n'
        '    return TUNE(a, tAr, "ts_duplex");\n'
        "}\n",
        guard="BC_VTP36_TS3P_CFG",
    ),
))

ARGS = FilePatch(path="libr4d/r4d_args.h", language="none", description="VTP36 three-rank two-shot axes", edits=(
    _edit(
        "ts3p-cfg-decl",
        "long r4d_cfg_ar_ts_min(const RadArgs*);\n",
        "long r4d_cfg_ar_ts_min(const RadArgs*);\n"
        "/* BC_VTP36_TS3P_ARGDECL (rad0032): the three-rank exact two-shot's `ts_pieces`, `ts_pieces_low`, `ts_pieces_low_min`, `ts_pieces_min`, `ts_fuse` and `ts_duplex` axes. */\n"
        "int  r4d_cfg_ar_ts_pieces(const RadArgs*);\n"
        "int  r4d_cfg_ar_ts_pieces_low(const RadArgs*);\n"
        "long r4d_cfg_ar_ts_pieces_low_min(const RadArgs*);\n"
        "long r4d_cfg_ar_ts_pieces_min(const RadArgs*);\n"
        "int  r4d_cfg_ar_ts_fuse(const RadArgs*);\n"
        "int  r4d_cfg_ar_ts_duplex(const RadArgs*);\n",
        guard="BC_VTP36_TS3P_ARGDECL",
    ),
))

ENTRY = FilePatch(path="kernelcommon/rad_ar_entry.h", language="none", description="VTP36 three-rank two-shot pieces and duplex weights", edits=(
    _edit(
        "ts3p-inst",
        "    int  shard_weighted = 0;\n"
        "    int  shard_w[RAD_AR_SYM(MAX_RANKS)] = { 0 };\n",
        "    int  shard_weighted = 0;\n"
        "    int  shard_w[RAD_AR_SYM(MAX_RANKS)] = { 0 };\n"
        "    /* BC_VTP36_TS3P_INST (rad0032): the duplex table for the same links (r4d_ar_weights_duplex), settled\n"
        "     * beside shard_w at three ranks; a launch takes it under the `ts_duplex` axis. */\n"
        "    int  shard_wd_ok = 0;\n"
        "    int  shard_wd[RAD_AR_SYM(MAX_RANKS)] = { 0 };\n",
        guard="BC_VTP36_TS3P_INST",
    ),
    _edit(
        "ts3p-settle",
        "        bool same = true;\n"
        "        for (int r = 1; r < world; ++r) same = same && w[r] == w[0];\n"
        "        if (same) return RAD_OK;   /* equal links: the even split, on the unweighted path */\n",
        "        bool same = true;\n"
        "        for (int r = 1; r < world; ++r) same = same && w[r] == w[0];\n"
        "        if (same) return RAD_OK;   /* equal links: the even split, on the unweighted path */\n"
        "        /* BC_VTP36_TS3P_SETTLE (rad0032): every rank derives the same duplex table from the same rates. */\n"
        "#if RAD_AR_EXTENDED\n"
        "        if (world == 3) {\n"
        "            int wd[RAD_AR_SYM(MAX_RANKS)] = { 0 };\n"
        "            if (RAD_AR_FN(ar_weights_duplex)(gbs, world, wd)) {\n"
        "                in->shard_wd_ok = 1;\n"
        "                std::memcpy(in->shard_wd, wd, sizeof(in->shard_wd));\n"
        "                static std::once_flag said_duplex;\n"
        "                std::call_once(said_duplex, [&wd] {\n"
        '                    std::fprintf(stderr, "[r4d] 3-rank two-shot duplex shard weights (axis ts_duplex): "\n'
        '                                 "%d,%d,%d\\n", wd[0], wd[1], wd[2]);\n'
        "                });\n"
        "            }\n"
        "        }\n"
        "#endif\n",
        guard="BC_VTP36_TS3P_SETTLE",
    ),
    _edit(
        "ts3p-launch",
        "    long off[RAD_AR_SYM(MAX_RANKS) + 1];\n"
        "    const long sh_max = RAD_AR_FN(ar_shard_table)(words16, c.in->world, weights, off);\n"
        "    if (2 * sh_max * 16 > c.in->slot_bytes) return RAD_E_SCRATCH;\n"
        "    const ArInst* in = c.in;\n"
        "    traffic_twoshot(c.in, c.numel, weights, kTrTwoShot);\n"
        '    RAD_AR_TRY("ar_twoshot_3rank_exact",\n'
        "        RAD_AR_FN(ar_twoshot_3rank_exact_w)(weights, in->peer_scratch[0], in->peer_scratch[1],\n"
        "                                   in->peer_flags[0], in->peer_flags[1],\n"
        "                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,\n"
        "                                   c.inp, c.out, c.numel, in->dtype, in->rank,\n"
        "                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,\n"
        "                                   c.pub));\n",
        "    long off[RAD_AR_SYM(MAX_RANKS) + 1];\n"
        "    /* BC_VTP36_TS3P_DUPLEX (rad0032): under `ts_duplex`, the duplex table where the settled one applies and\n"
        "     * its shard pair fits the slot. A function of the message size and the instance, the same on every rank. */\n"
        "    if (weights && c.in->shard_wd_ok && RAD_AR_FN(cfg_ar_ts_duplex)(a) != 0 &&\n"
        "        2 * RAD_AR_FN(ar_shard_table)(words16, c.in->world, c.in->shard_wd, off) * 16 <= c.in->slot_bytes)\n"
        "        weights = c.in->shard_wd;\n"
        "    const long sh_max = RAD_AR_FN(ar_shard_table)(words16, c.in->world, weights, off);\n"
        "    if (2 * sh_max * 16 > c.in->slot_bytes) return RAD_E_SCRATCH;\n"
        "    const ArInst* in = c.in;\n"
        "    traffic_twoshot(c.in, c.numel, weights, kTrTwoShot);\n"
        "    /* BC_VTP36_TS3P_PIECES (rad0032): `ts_pieces` from `ts_pieces_min` elements, by default the instance's\n"
        "     * piece floor, as the eight-rank row. */\n"
        "    const long ts_floor = RAD_AR_FN(cfg_ar_ts_pieces_min)(a) > 0 ? RAD_AR_FN(cfg_ar_ts_pieces_min)(a) : (long)in->pieces_min;\n"
        "    /* below the floor `ts_pieces_low` pieces from `ts_pieces_low_min` elements, one piece under that */\n"
        "    const long ts_low = c.numel >= (long)RAD_AR_FN(cfg_ar_ts_pieces_low_min)(a) ? (long)RAD_AR_FN(cfg_ar_ts_pieces_low)(a) : 1L;\n"
        "    const long ts_pieces = c.numel >= ts_floor ? (long)RAD_AR_FN(cfg_ar_ts_pieces)(a) : ts_low;\n"
        "    if (ts_pieces < 1 || ts_pieces > R4D_AR_TS_MAX_PIECES) return RAD_E_INVAL;\n"
        "    static std::once_flag said_floor;\n"
        "    std::call_once(said_floor, [&] {\n"
        '        std::fprintf(stderr, "[" RAD_AR_TAG "] 3-rank two-shot pieces: %d from %ld elements, below it %d from %ld, else 1\\n",\n'
        "                     (int)RAD_AR_FN(cfg_ar_ts_pieces)(a), ts_floor,\n"
        "                     (int)RAD_AR_FN(cfg_ar_ts_pieces_low)(a), (long)RAD_AR_FN(cfg_ar_ts_pieces_low_min)(a));\n"
        "    });\n"
        "    /* `ts_fuse` needs a step that both sends and assembles: three pieces or more. */\n"
        "    const long ts_fuse = (ts_pieces > 2 && RAD_AR_FN(cfg_ar_ts_fuse)(a) != 0) ? 1L : 0L;\n"
        '    RAD_AR_TRY("ar_twoshot_3rank_exact",\n'
        "        RAD_AR_FN(ar_twoshot_3rank_exact_wp)(weights, ts_pieces, ts_fuse, in->peer_scratch[0], in->peer_scratch[1],\n"
        "                                   in->peer_flags[0], in->peer_flags[1],\n"
        "                                   in->my_scratch, in->my_flags, in->my_seq, in->slot16,\n"
        "                                   c.inp, c.out, c.numel, in->dtype, in->rank,\n"
        "                                   (long)(uintptr_t)s, c.nblocks, c.nthreads, c.drain, c.acq,\n"
        "                                   c.pub));\n",
        guard="BC_VTP36_TS3P_DUPLEX",
        max_span=18,
    ),
))


KERNEL = FilePatch(path="libr4d/r4d_ar_twoshot_Nrank_exact.hip", language="none", description="VTP36 three-rank two-shot in pieces", edits=(
    _edit(
        "ts3p-khelper",
        "// PIECED false fixes pieces at 1, so the unpipelined launch keeps the straight-line kernel.\n",
        "// BC_VTP36_TS3P_KHELPER (rad0032): a first hop and an assemble as one loop. Each pass loads one word from\n"
        "// host or peer memory (the assemble) and stores one there (the first hop), so the link carries both\n"
        "// directions at once; as two loops, or as two kernels, a card's stores keep its read requests off the\n"
        "// link (R9700 at Gen4 x4: 7.0 GB/s out or 6.7 in alone, 7.6 together as two launches, 11.9 in this loop).\n"
        "// The two word ranges are different pieces, so they do not overlap even reduced in place.\n"
        "__device__ __forceinline__ void r4d_ts_push_assemble(\n"
        "    const int4* __restrict__ s_in, int4* __restrict__ d_peer, const int4* __restrict__ s_b,\n"
        "    int4* __restrict__ d_out, int ka, int la, int kb, int lb, int nt) {\n"
        "  for (; ka < la && kb < lb; ka += nt, kb += nt) {\n"
        "    const int4 vin = s_b[kb];\n"
        "    d_peer[ka] = s_in[ka];\n"
        "    d_out[kb] = vin;\n"
        "  }\n"
        "  for (; ka < la; ka += nt) d_peer[ka] = s_in[ka];\n"
        "  for (; kb < lb; kb += nt) d_out[kb] = s_b[kb];\n"
        "}\n"
        "\n"
        "// PIECED false fixes pieces at 1, so the unpipelined launch keeps the straight-line kernel.\n",
        guard="BC_VTP36_TS3P_KHELPER",
    ),
    _edit(
        "ts3p-kparam",
        "    long long* gate, unsigned int* gate_ctr, int pieces_arg, long long* tl_all) {\n",
        "    long long* gate, unsigned int* gate_ctr, int pieces_arg, long long* tl_all,\n"
        "    int ts_fuse /* BC_VTP36_TS3P_KPARAM (rad0032): in pieces, a step's first hop and assemble as one loop */) {\n",
        guard="BC_VTP36_TS3P_KPARAM",
    ),
    _edit(
        "ts3p-kmacro",
        "    unsigned int* gate_ctr, int pieces_arg, long long* tl_all\n"
        "#define R4D_ARTS_ARGS in4, peers, my_base, my_flags, out4, seq_ctrs, sh, slot_stride16, rank,    \\\n"
        "    drain, acq, pub, gate, gate_ctr, pieces_arg, tl_all\n",
        "    unsigned int* gate_ctr, int pieces_arg, long long* tl_all, int ts_fuse\n"
        "/* BC_VTP36_TS3P_KMACRO (rad0032): the fused step follows upstream's per-launch timeline */\n"
        "#define R4D_ARTS_ARGS in4, peers, my_base, my_flags, out4, seq_ctrs, sh, slot_stride16, rank,    \\\n"
        "    drain, acq, pub, gate, gate_ctr, pieces_arg, tl_all, ts_fuse\n",
        guard="BC_VTP36_TS3P_KMACRO",
    ),
    _edit(
        "ts3p-kfused",
        "      for (int k = p0 + tid; k < lim; k += nt) dst[k] = srcB[k];\n"
        "    }\n"
        "  };\n",
        "      for (int k = p0 + tid; k < lim; k += nt) dst[k] = srcB[k];\n"
        "    }\n"
        "  };\n"
        "  // BC_VTP36_TS3P_KFUSED (rad0032): push1(jp) and assemble(ja) of the same block, peer by peer, in one loop\n"
        "  // (r4d_ts_push_assemble). The same words go to the same places as in the two loops.\n"
        "  auto ts_region_b = [&](int p, int owner) -> const int4* {\n"
        "    return my_base + ((size_t)parity * WS + owner) * (size_t)slot_stride16 + sh_max;\n"
        "  };\n"
        "  auto push_assemble = [&](int jp, int ja) {\n"
        "    const int a0 = w0 + jp * pw, a1 = a0 + pw < w1 ? a0 + pw : w1;\n"
        "    const int b0 = w0 + ja * pw, b1 = b0 + pw < w1 ? b0 + pw : w1;\n"
        "    for (int p = 0; p < NPEERS; ++p) {\n"
        "      const int owner = peers.rank[p];\n"
        "      const int len = R4D_TS_LEN(owner);\n"
        "      r4d_ts_push_assemble(in4 + (size_t)R4D_TS_OFF(owner), pa[p], ts_region_b(p, owner),\n"
        "                           out4 + (size_t)R4D_TS_OFF(owner), a0 + tid, a1 < len ? a1 : len, b0 + tid,\n"
        "                           b1 < len ? b1 : len, nt);\n"
        "    }\n"
        "  };\n",
        guard="BC_VTP36_TS3P_KFUSED",
    ),
    _edit(
        "ts3p-kstep",
        "    for (int j = 0; j < pieces; ++j) {\n"
        "      if (j + 1 < pieces) push1(j + 1);\n"
        "      reduce2(j);\n"
        "      if (j > 0) assemble(j - 1);\n"
        "      r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub,\n",
        "    for (int j = 0; j < pieces; ++j) {\n"
        "      /* BC_VTP36_TS3P_KSTEP (rad0032): a step that both sends piece j + 1 and assembles piece j - 1 can do\n"
        "       * the two as one loop. The handshakes and what each vouches for are unchanged. */\n"
        "      if (ts_fuse && j > 0 && j + 1 < pieces) {\n"
        "        push_assemble(j + 1, j - 1);\n"
        "        reduce2(j);\n"
        "      } else {\n"
        "        if (j + 1 < pieces) push1(j + 1);\n"
        "        reduce2(j);\n"
        "        if (j > 0) assemble(j - 1);\n"
        "      }\n"
        "      r4d_ar_handshake<WS>(peers, my_flags, b, rank, v0 + 1u + (unsigned int)j, drain, acq, pub,\n",
        guard="BC_VTP36_TS3P_KSTEP",
    ),
    _edit(
        "ts3p-launch-sig",
        "                              long pieces, long timeline, long form, bool chain = false) {\n",
        "                              long pieces, long timeline, long form, bool chain = false,\n"
        "                              long ts_fuse = 0 /* BC_VTP36_TS3P_LAUNCH_SIG (rad0032) */) {\n",
        guard="BC_VTP36_TS3P_LAUNCH_SIG",
    ),
    _edit(
        "ts3p-launch-arg",
        "(unsigned int*)gate_ctr, np, (long long*)timeline",
        "(unsigned int*)gate_ctr, np, (long long*)timeline, (int)ts_fuse /* BC_VTP36_TS3P_LAUNCH_ARG_GATED */",
        guard="BC_VTP36_TS3P_LAUNCH_ARG_GATED",
        matches=2,
        occurrence=0,  # the chained launch
    ),
    _edit(
        "ts3p-launch-arg-plain",
        "(unsigned int*)gate_ctr, np, (long long*)timeline",
        "(unsigned int*)gate_ctr, np, (long long*)timeline, (int)ts_fuse /* BC_VTP36_TS3P_LAUNCH_ARG_PLAIN */",
        guard="BC_VTP36_TS3P_LAUNCH_ARG_PLAIN",
        matches=2,
        occurrence=1,  # the plain launch
    ),
    _edit(
        "ts3p-wrapper",
        "/* BC_VTP14_TS3W_WRAPPER (rad0021): the three-rank two-shot with a shard table (null: the even split). */\n",
        "/* BC_VTP36_TS3P_WRAPPER (rad0032): the three-rank two-shot with a shard table, a piece count and the fused\n"
        " * step (`fuse` 1). */\n"
        "void r4d_ar_twoshot_3rank_exact_wp(const int* shard_weights, long pieces, long fuse, long peer_scratch0,\n"
        "                                   long peer_scratch1, long peer_flags0, long peer_flags1, long my_scratch,\n"
        "                                   long my_flags, long seq_ctrs, long slot_stride16, long inp, long out,\n"
        "                                   long n_elem, long dtype, long rank, long stream, long nblocks,\n"
        "                                   long nthreads, long drain, long acq, long pub) {\n"
        "  const long ps[2] = {peer_scratch0, peer_scratch1};\n"
        "  const long pf[2] = {peer_flags0, peer_flags1};\n"
        "  ar_twoshot_launch<3>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out, n_elem,\n"
        "                       dtype, rank, stream, nblocks, nthreads, drain, acq, pub, 0L, 0L, shard_weights,\n"
        "                       pieces, 0L, 0L, false, fuse);\n"
        "}\n"
        "\n"
        "/* BC_VTP14_TS3W_WRAPPER (rad0021): the three-rank two-shot with a shard table (null: the even split). */\n",
        guard="BC_VTP36_TS3P_WRAPPER",
    ),
))

HEADER = FilePatch(path="libr4d/r4d.h", language="none", description="VTP36 three-rank two-shot in pieces", edits=(
    _edit(
        "ts3p-decl",
        "/* BC_VTP14_TS3W_DECL (rad0021): the same with a shard table (r4d_ar_shards.h); null is the even split. */\n",
        "/* BC_VTP36_TS3P_DECL (rad0032): the same with a shard table, a piece count (1 to R4D_AR_TS_MAX_PIECES) and,\n"
        " * with `fuse` 1, each middle step's first hop and assemble as one loop. */\n"
        "void r4d_ar_twoshot_3rank_exact_wp(const int* shard_weights, long pieces, long fuse, long peer_scratch0,\n"
        "                                   long peer_scratch1, long peer_flags0, long peer_flags1, long my_scratch,\n"
        "                                   long my_flags, long seq_ctrs, long slot_stride16, long inp, long out,\n"
        "                                   long n_elem, long dtype, long rank, long stream, long nblocks,\n"
        "                                   long nthreads, long drain, long acq, long pub);\n"
        "/* BC_VTP14_TS3W_DECL (rad0021): the same with a shard table (r4d_ar_shards.h); null is the even split. */\n",
        guard="BC_VTP36_TS3P_DECL",
    ),
))

PATCHES = (ROWS, ARGS, ENTRY, KERNEL, HEADER)
