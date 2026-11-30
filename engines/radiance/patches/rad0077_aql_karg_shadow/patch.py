"""RSC26: a host shadow of each launch's kernel arguments, compared with what the card reads when a queue faults."""
from __future__ import annotations

import re

from bigcherry.patcher import Edit, FilePatch


def _edit(id: str, before: str, after: str, guard: str, rationale: str) -> Edit:
    return Edit(id=id, anchor=re.escape(before), mode="replace", text=after, guard=re.escape(guard),
                expect_matches=1, max_span_lines=before.count("\n") + 1, rationale=rationale)


RAD_CORE = FilePatch(path="core/rad_core.h", language="none", description="--aql-karg-shadow setting", edits=(
    _edit("karg-shadow-config",
          "    int   p2p = RAD_P2P_AUTO;         /* --p2p auto|on|off */\n",
          "    int   p2p = RAD_P2P_AUTO;         /* --p2p auto|on|off */\n"
          "    bool  aql_karg_shadow = false;    /* --aql-karg-shadow on|off; BC_RSC26_KARG_SHADOW_CFG */\n"
          "    bool  aql_host_kargs = false;     /* --aql-host-kargs on|off: argument rings in host memory */\n",
          "BC_RSC26_KARG_SHADOW_CFG", "the Config field next to --p2p"),
))

CONFIG = FilePatch(path="core/config.cpp", language="none", description="--aql-karg-shadow option", edits=(
    _edit("karg-shadow-help",
          '    { "--max-num-batched-tokens", "N",  "the largest token count one step may carry" },\n',
          '    { "--aql-karg-shadow",    "MODE",   "on keeps a host copy of every launch\'s kernel arguments and,\\n"\n'
          '                                        "when a queue faults, says where the card read other bytes\\n"\n'
          '                                        "(diagnostic; off by default)" }, /* BC_RSC26_KARG_SHADOW_HELP */\n'
          '    { "--aql-host-kargs",     "MODE",   "on keeps every queue\'s kernel-argument ring in pinned host\\n"\n'
          '                                        "memory, as a card with a small PCI window gets (the card reads\\n"\n'
          '                                        "each launch\'s arguments over the link; off by default)" },\n'
          '    { "--max-num-batched-tokens", "N",  "the largest token count one step may carry" },\n',
          "BC_RSC26_KARG_SHADOW_HELP", "the help entry, before --max-num-batched-tokens"),
    _edit("karg-shadow-parse",
          '        else if (S("--p2p")) {\n',
          '        else if (S("--aql-karg-shadow")) { /* BC_RSC26_KARG_SHADOW_PARSE */\n'
          '            if (!(v = need(i))) return RAD_E_INVAL;\n'
          '            if      (!std::strcmp(v, "on"))  c->aql_karg_shadow = true;\n'
          '            else if (!std::strcmp(v, "off")) c->aql_karg_shadow = false;\n'
          '            else { RAD_ERR("--aql-karg-shadow takes on or off, not \'%s\'", v); return RAD_E_INVAL; }\n'
          '        }\n'
          '        else if (S("--aql-host-kargs")) {\n'
          '            if (!(v = need(i))) return RAD_E_INVAL;\n'
          '            if      (!std::strcmp(v, "on"))  c->aql_host_kargs = true;\n'
          '            else if (!std::strcmp(v, "off")) c->aql_host_kargs = false;\n'
          '            else { RAD_ERR("--aql-host-kargs takes on or off, not \'%s\'", v); return RAD_E_INVAL; }\n'
          '        }\n'
          '        else if (S("--p2p")) {\n',
          "BC_RSC26_KARG_SHADOW_PARSE", "the parser, before --p2p"),
    _edit("karg-shadow-explain",
          '    { "--max-num-batched-tokens", [](const Config& c) { return num(c.max_tok); } },\n',
          '    { "--aql-karg-shadow",    [](const Config& c) { /* BC_RSC26_KARG_SHADOW_EXPLAIN */\n'
          '          return std::string(c.aql_karg_shadow ? "on" : "off"); } },\n'
          '    { "--aql-host-kargs",     [](const Config& c) { return std::string(c.aql_host_kargs ? "on" : "off"); } },\n'
          '    { "--max-num-batched-tokens", [](const Config& c) { return num(c.max_tok); } },\n',
          "BC_RSC26_KARG_SHADOW_EXPLAIN", "the explain table, before --max-num-batched-tokens"),
))

CONFIG_TEST = FilePatch(path="tests/config_test.cpp", language="none", description="--aql-karg-shadow parsing", edits=(
    _edit("karg-shadow-inventory",
          '        { "--tp-ownership", { "kv=1,1,2;ffn=5120,4864,7424;lk=4,4,8;lv=12,12,24" } }, /* BC_VTP14_N2_CONFIG_TEST */\n',
          '        { "--tp-ownership", { "kv=1,1,2;ffn=5120,4864,7424;lk=4,4,8;lv=12,12,24" } }, /* BC_VTP14_N2_CONFIG_TEST */\n'
          '        { "--aql-karg-shadow", { "on" } }, /* BC_RSC26_KARG_SHADOW_INVENTORY */\n'
          '        { "--aql-host-kargs", { "on" } },\n',
          "BC_RSC26_KARG_SHADOW_INVENTORY", "the option inventory lists every option once"),
    Edit(id="karg-shadow-test", anchor=re.escape("TEST(the_p2p_mode_is_one_of_three_names) {"), mode="insert_before",
         text="""TEST(the_karg_shadow_is_on_or_off) { /* BC_RSC26_KARG_SHADOW_TEST */
    Config c;
    CHECK(!c.aql_karg_shadow);
    CHECK_EQ(parse({ "--aql-karg-shadow", "on" }, &c), RAD_OK);
    CHECK(c.aql_karg_shadow);
    CHECK_EQ(parse({ "--aql-karg-shadow", "off" }, &c), RAD_OK);
    CHECK(!c.aql_karg_shadow);
    CHECK_EQ(parse({ "--aql-karg-shadow", "yes" }, &c), RAD_E_INVAL);
    CHECK_EQ(parse({ "--aql-karg-shadow", "" }, &c), RAD_E_INVAL);
    CHECK(!c.aql_host_kargs);
    CHECK_EQ(parse({ "--aql-host-kargs", "on" }, &c), RAD_OK);
    CHECK(c.aql_host_kargs);
    CHECK_EQ(parse({ "--aql-host-kargs", "off" }, &c), RAD_OK);
    CHECK(!c.aql_host_kargs);
    CHECK_EQ(parse({ "--aql-host-kargs", "yes" }, &c), RAD_E_INVAL);
}

""", guard=re.escape("BC_RSC26_KARG_SHADOW_TEST"), expect_matches=1, max_span_lines=1,
         rationale="a new test before the --p2p test"),
))

BRINGUP = FilePatch(path="core/engine_bringup.cpp", language="none", description="the setting reaches the device layer before any queue exists", edits=(
    _edit("karg-shadow-apply",
          "    log_rank_tags(cfg_.tp > 1);\n",
          "    log_rank_tags(cfg_.tp > 1);\n"
          "    /* BC_RSC26_KARG_SHADOW_APPLY: before the first queue exists, so every queue gets its shadow. */\n"
          "#if defined(RAD_HAVE_HIP) && RAD_HAVE_HIP\n"
          "    (void)aql_set_karg_shadow(cfg_.aql_karg_shadow ? 1 : 0);\n"
          "    if (cfg_.aql_host_kargs && aql_force_host_kargs() != RAD_OK) {\n"
          "        RAD_ERR(\"--aql-host-kargs on: the device layer had already started, so the kernel-argument rings cannot be moved \"\n"
          "                \"to host memory; not starting rather than running the experiment on the wrong placement\");\n"
          "        return RAD_E_STATE;\n"
          "    }\n"
          "#endif\n",
          "BC_RSC26_KARG_SHADOW_APPLY", "the one place bring-up starts the device layer"),
))

DEVICE_H = FilePatch(path="core/device/device.h", language="none", description="aql_set_karg_shadow declaration", edits=(
    _edit("karg-shadow-decl",
          "int     aql_force_host_kargs(void);\n",
          "int     aql_force_host_kargs(void);\n"
          "/* Diagnostic: each queue made after this keeps a host copy of the kernel arguments it was given, and a\n"
          " * queue fault's report compares it with what the card reads (BC_RSC26_KARG_SHADOW_DECL). */\n"
          "int     aql_set_karg_shadow(int on);\n",
          "BC_RSC26_KARG_SHADOW_DECL", "next to aql_force_host_kargs"),
))

AQL = FilePatch(path="core/device/aql.cpp", language="none", description="kernel-argument shadow and fault comparison", edits=(
    _edit("karg-shadow-flag",
          "std::atomic<bool> g_force_host_kargs{false};\n",
          "std::atomic<bool> g_force_host_kargs{false};\n"
          "std::atomic<bool> g_karg_shadow{false};   /* BC_RSC26_KARG_SHADOW_FLAG: aql_set_karg_shadow */\n",
          "BC_RSC26_KARG_SHADOW_FLAG", "next to the other pre-start switch"),
    _edit("karg-shadow-fields",
          "    volatile uint32_t* hdp = nullptr;         /* Dev::hdp_flush where `karg` is VRAM */\n",
          "    volatile uint32_t* hdp = nullptr;         /* Dev::hdp_flush where `karg` is VRAM */\n"
          "    std::vector<char>     kshadow;            /* BC_RSC26_KARG_SHADOW_FIELDS: what the host wrote to each slot */\n"
          "    std::vector<uint16_t> kshadow_len;        /*   and how many bytes of it */\n"
          "    std::vector<uint64_t> kshadow_idx;        /*   and for which packet (absolute index + 1; 0 = none) */\n",
          "BC_RSC26_KARG_SHADOW_FIELDS", "the queue's two shadow vectors, empty unless the diagnostic is on"),
    _edit("karg-shadow-create",
          "    s->karg = static_cast<char*>(ka);\n",
          "    s->karg = static_cast<char*>(ka);\n"
          "    if (g_karg_shadow.load(std::memory_order_acquire)) {   /* BC_RSC26_KARG_SHADOW_CREATE */\n"
          "        s->kshadow.assign((size_t)(s->mask + 1) * kKargSlot, 0);\n"
          "        s->kshadow_len.assign((size_t)(s->mask + 1), 0);\n"
          "        s->kshadow_idx.assign((size_t)(s->mask + 1), 0);\n"
          "    }\n",
          "BC_RSC26_KARG_SHADOW_CREATE", "where the ring is placed"),
    _edit("karg-shadow-note",
          "inline void publish(Stream* s, uint64_t idx, uint16_t header, uint16_t setup) {\n",
          "/* BC_RSC26_KARG_SHADOW_NOTE: the host's copy of the arguments written to slot `idx` (the chain record the slot's\n"
          " * tail may also carry is not part of it). Called with the queue locked, where the slot is written. */\n"
          "inline void karg_shadow_note(Stream* s, uint64_t idx, const void* args, size_t n) {\n"
          "    const size_t slot = (size_t)(idx & s->mask);\n"
          "    const size_t m = n < kKargSlot ? n : (size_t)kKargSlot;\n"
          "    std::memcpy(s->kshadow.data() + slot * kKargSlot, args, m);\n"
          "    s->kshadow_len[slot] = (uint16_t)m;\n"
          "    s->kshadow_idx[slot] = idx + 1;\n"
          "}\n\n"
          "inline void publish(Stream* s, uint64_t idx, uint16_t header, uint16_t setup) {\n",
          "BC_RSC26_KARG_SHADOW_NOTE", "before publish(), which both issue paths use"),
    _edit("karg-shadow-issue",
          "    std::memcpy(slot, ka, n);\n",
          "    std::memcpy(slot, ka, n);\n"
          "    if (!s->kshadow.empty()) karg_shadow_note(s, idx, ka, n);   /* BC_RSC26_KARG_SHADOW_ISSUE */\n",
          "BC_RSC26_KARG_SHADOW_ISSUE", "an issued dispatch's slot"),
    _edit("karg-shadow-play",
          "                std::memcpy(slot, tape->karg_host.data() + r.karg_off, r.karg_len);\n",
          "                std::memcpy(slot, tape->karg_host.data() + r.karg_off, r.karg_len);\n"
          "                if (!s->kshadow.empty())   /* BC_RSC26_KARG_SHADOW_PLAY */\n"
          "                    karg_shadow_note(s, idx, tape->karg_host.data() + r.karg_off, r.karg_len);\n",
          "BC_RSC26_KARG_SHADOW_PLAY", "a played chained dispatch's slot"),
    _edit("karg-shadow-report",
          '            RAD_ERR("  argument +%u = %#" PRIx64 ": %s", i * 8, w, where_is((uintptr_t)w).c_str());\n        }\n',
          '            RAD_ERR("  argument +%u = %#" PRIx64 ": %s", i * 8, w, where_is((uintptr_t)w).c_str());\n        }\n'
          '        if (!s->kshadow.empty()) {   /* BC_RSC26_KARG_SHADOW_REPORT */\n'
          "            /* Compared under the queue's submission lock so a submitter cannot rewrite the copy meanwhile, taken without\n"
          '             * waiting: a submitter may hold it while it waits for the queue to advance. */\n'
          '            const size_t slot = (size_t)(rd & s->mask);\n'
          '            if (s->busy.exchange(true, std::memory_order_acquire)) {\n'
          '                RAD_ERR("  kernel arguments: inconclusive, the queue\'s submission lock is held (slot %zu)", slot);\n'
          '            } else {\n'
          '                const char* want = s->kshadow.data() + slot * kKargSlot;\n'
          '                const size_t n = s->kshadow_len[slot];\n'
          '                const char* have = static_cast<const char*>(p->kernarg_address);\n'
          '                if (have != s->karg + slot * kKargSlot) {\n'
          '                    RAD_ERR("  kernel arguments: inconclusive, this packet\'s block is not the queue\'s slot %zu (a recorded pass\'s)", slot);\n'
          '                } else if (s->kshadow_idx[slot] != rd + 1) {\n'
          '                    RAD_ERR("  kernel arguments: inconclusive, slot %zu\'s host copy is for packet %" PRIu64 ", not %" PRIu64, slot,\n'
          '                            s->kshadow_idx[slot] - 1, rd);\n'
          '                } else {\n'
          '                    int diff = 0;\n'
          '                    for (size_t o = 0; o < n; o += 8) {\n'
          '                        uint64_t a = 0, b = 0;\n'
          '                        const size_t m = n - o < 8 ? n - o : 8;\n'
          '                        std::memcpy(&a, want + o, m);\n'
          '                        std::memcpy(&b, have + o, m);\n'
          '                        if (a == b) continue;\n'
          '                        if (++diff <= 8)\n'
          '                            RAD_ERR("  kernel arguments slot %zu +%zu: the slot now holds %#" PRIx64 ", the host wrote %#" PRIx64, slot, o, b, a);\n'
          '                    }\n'
          '                    RAD_ERR("  kernel arguments slot %zu (%zu bytes, packet %" PRIu64 ", lap %" PRIu64 " of a ring of %" PRIu64 "): %s", slot, n, rd,\n'
          '                            rd / (uint64_t)(s->mask + 1), (uint64_t)(s->mask + 1),\n'
          '                            diff ? fmt("%d word(s) differ from the host\'s copy", diff).c_str()\n'
          '                                 : "the slot, read after the fault, equals the host\'s copy (not proof of what the card read)");\n'
          '                }\n'
          '                s->unlock();\n'
          '            }\n'
          '        }\n',
          "BC_RSC26_KARG_SHADOW_REPORT", "after the pointer-shaped argument lines of the fault report"),
    _edit("karg-shadow-where",
          "    const uint64_t now = mono_ns();\n"
          "    for (auto f = g_freed.rbegin(); f != g_freed.rend(); ++f)\n"
          "        if (a >= f->base && a < f->base + (uintptr_t)f->bytes)\n"
          "            return fmt(\"inside FREED %s, freed %.1f s ago\", rec_str(*f, a).c_str(),\n"
          "                       (double)(now - f->freed_ns) * 1e-9);\n"
          "    if (const std::string paged = dev_fault_where((const void*)a); !paged.empty()) return \"in \" + paged;\n",
          "    /* BC_RSC26_KARG_SHADOW_WHERE: a live pageable range (an engine's allocation of 2 MiB or more) is answered before\n"
          "     * freed history: the freed pinned range it may sit over is an address that was reused, not a dead buffer. */\n"
          "    const std::string paged = dev_fault_where((const void*)a);\n"
          "    const uint64_t now = mono_ns();\n"
          "    for (auto f = g_freed.rbegin(); f != g_freed.rend(); ++f)\n"
          "        if (a >= f->base && a < f->base + (uintptr_t)f->bytes) {\n"
          "            if (!paged.empty())\n"
          "                return fmt(\"in LIVE %s; the address was also in %s, freed %.1f s ago (its address reused)\", paged.c_str(),\n"
          "                           rec_str(*f, a).c_str(), (double)(now - f->freed_ns) * 1e-9);\n"
          "            return fmt(\"inside FREED %s, freed %.1f s ago\", rec_str(*f, a).c_str(),\n"
          "                       (double)(now - f->freed_ns) * 1e-9);\n"
          "        }\n"
          "    if (!paged.empty()) return \"in \" + paged;\n",
          "BC_RSC26_KARG_SHADOW_WHERE", "where_is: live pageable ownership before freed history"),
    _edit("karg-shadow-reuse",
          '            r->peer_inflight = false;\n'
          '            *reinterpret_cast<volatile uint64_t*>(r->chain_ctr) = 0;\n',
          '            r->peer_inflight = false;\n'
          '            *reinterpret_cast<volatile uint64_t*>(r->chain_ctr) = 0;\n'
          '            {   /* BC_RSC26_KARG_SHADOW_REUSE: a spare queue follows the setting as it is now, not as it was when made */\n'
          '                const bool want = g_karg_shadow.load(std::memory_order_acquire);\n'
          '                if (want) {\n'
          '                    r->kshadow.assign((size_t)(r->mask + 1) * kKargSlot, 0);\n'
          '                    r->kshadow_len.assign((size_t)(r->mask + 1), 0);\n'
          '                    r->kshadow_idx.assign((size_t)(r->mask + 1), 0);\n'
          '                } else if (!r->kshadow.empty()) {\n'
          '                    std::vector<char>().swap(r->kshadow);\n'
          '                    std::vector<uint16_t>().swap(r->kshadow_len);\n'
          '                    std::vector<uint64_t>().swap(r->kshadow_idx);\n'
          '                }\n'
          '            }\n',
          "BC_RSC26_KARG_SHADOW_REUSE", "a reused spare queue follows the current setting"),
    _edit("karg-shadow-setter",
          "int aql_force_host_kargs(void) {\n",
          "int aql_set_karg_shadow(int on) {   /* BC_RSC26_KARG_SHADOW_SETTER */\n"
          "    aql::g_karg_shadow.store(on != 0, std::memory_order_release);\n"
          "    return RAD_OK;\n"
          "}\n\n"
          "int aql_force_host_kargs(void) {\n",
          "BC_RSC26_KARG_SHADOW_SETTER", "next to aql_force_host_kargs"),
))

PATCHES = (RAD_CORE, CONFIG, CONFIG_TEST, BRINGUP, DEVICE_H, AQL)
