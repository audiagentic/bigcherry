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
    _edit("karg-shadow-option",
          '        opt_int("--max-num-batched-tokens", "N", "the largest token count one step may carry",\n',
          '        opt_bool("--aql-host-kargs", "MODE", "on puts the kernel-argument rings in host memory\\n"\n'
          '                "(diagnostic; off by default)", &Config::aql_host_kargs, "on", "off"),\n'
          '        opt_bool("--aql-karg-shadow", "MODE", /* BC_RSC26_KARG_SHADOW_OPTION */\n'
          '                "on keeps a host copy of every launch\'s kernel arguments and,\\n"\n'
          '                "when a queue faults, says where the card read other bytes\\n"\n'
          '                "(diagnostic; off by default)", &Config::aql_karg_shadow, "on", "off"),\n'
          '        opt_int("--max-num-batched-tokens", "N", "the largest token count one step may carry",\n',
          "BC_RSC26_KARG_SHADOW_OPTION", "the option table entry, before --max-num-batched-tokens"),
))

CONFIG_TEST = FilePatch(path="tests/config_test.cpp", language="none", description="--aql-karg-shadow parsing", edits=(
    Edit(id="rad0077-options",
         anchor=re.escape("const std::map<std::string, std::vector<std::string>> v = {\n"),
         mode="insert_after", text='#include "bc_rad0077_options.inc"\n', guard=re.escape('#include "bc_rad0077_options.inc"'),
         expect_matches=1, max_span_lines=2,
         rationale="our option values come first in the table, from our own file"),
    Edit(id="karg-shadow-test", anchor=r"\Z", mode="insert_after", expect_matches=1,
         text='#include "bc_karg_shadow_config_test.inc"\n', guard=re.escape('#include "bc_karg_shadow_config_test.inc"'),
         rationale="the karg shadow tests: one line at the end, so no upstream change can move it"),
))

BRINGUP = FilePatch(path="core/engine_bringup.cpp", language="none", description="the setting reaches the device layer before any queue exists", edits=(
    _edit("karg-shadow-apply",
          "    if (cfg_.tp > 1) log_rank_tags(true);\n",
          "    if (cfg_.tp > 1) log_rank_tags(true);\n"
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
          "            std::memcpy(slot, tape->karg_host.data() + r.karg_off, r.karg_len);\n",
          "            std::memcpy(slot, tape->karg_host.data() + r.karg_off, r.karg_len);\n"
          "            if (!s->kshadow.empty())   /* BC_RSC26_KARG_SHADOW_PLAY */\n"
          "                karg_shadow_note(s, idx, tape->karg_host.data() + r.karg_off, r.karg_len);\n",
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
    _edit("karg-shadow-reuse",
          '            *reinterpret_cast<volatile uint64_t*>(r->chain_ctr) = 0;\n',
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

OPTIONS = FilePatch(path="tests/bc_rad0077_options.inc", language="none", create=True, description="rad0077 option values", edits=(
    Edit(id="rad0077-options-file", anchor=r"\A", mode="insert_after", guard=re.escape("/* rad0077: our option values, included in the first line of config_test's legal_values table. */"), text=(
    "/* rad0077: our option values, included in the first line of config_test's legal_values table. */\n"
    '        { "--aql-karg-shadow", { "on" } }, /* BC_RSC26_KARG_SHADOW_INVENTORY */\n'
    '        { "--aql-host-kargs", { "on" } },\n'
    )),
))

KARG_TEST = FilePatch(path="tests/bc_karg_shadow_config_test.inc", language="none", create=True, description="--aql-karg-shadow parsing", edits=(
    Edit(id="karg-shadow-test-file", anchor=r"\A", mode="insert_after", guard=re.escape('TEST(the_karg_shadow_is_on_or_off) { /* BC_RSC26_KARG_SHADOW_TEST */'), text=(
    'TEST(the_karg_shadow_is_on_or_off) { /* BC_RSC26_KARG_SHADOW_TEST */\n'
    '    Config c;\n'
    '    CHECK(!c.aql_karg_shadow);\n'
    '    CHECK_EQ(parse({ "--aql-karg-shadow", "on" }, &c), RAD_OK);\n'
    '    CHECK(c.aql_karg_shadow);\n'
    '    CHECK_EQ(parse({ "--aql-karg-shadow", "off" }, &c), RAD_OK);\n'
    '    CHECK(!c.aql_karg_shadow);\n'
    '    CHECK_EQ(parse({ "--aql-karg-shadow", "yes" }, &c), RAD_E_INVAL);\n'
    '    CHECK_EQ(parse({ "--aql-karg-shadow", "" }, &c), RAD_E_INVAL);\n'
    '    CHECK(!c.aql_host_kargs);\n'
    '    CHECK_EQ(parse({ "--aql-host-kargs", "on" }, &c), RAD_OK);\n'
    '    CHECK(c.aql_host_kargs);\n'
    '    CHECK_EQ(parse({ "--aql-host-kargs", "off" }, &c), RAD_OK);\n'
    '    CHECK(!c.aql_host_kargs);\n'
    '    CHECK_EQ(parse({ "--aql-host-kargs", "yes" }, &c), RAD_E_INVAL);\n'
    '}\n'
    )),
))

PATCHES = (RAD_CORE, CONFIG, CONFIG_TEST, BRINGUP, DEVICE_H, AQL, OPTIONS, KARG_TEST)
