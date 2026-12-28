"""rad0017 (VTP14 N3): one all-reduce rendezvous shared by every kernel library in the process.

Kernel libraries are dlopened RTLD_LOCAL, so a static in one is invisible to another. A group whose ranks run different
libraries (libexchange_gfx11 on the RX 7900 XTX, libexchange on the R9700) must still meet at one rendezvous. This patch is
the engine's part; the libraries' part is components/kernel-shared/exchange (share.h and the rules beside it).

- core: rad_bc_shared_slot(key, size, align, init, out, why, len), exported by the engine binary: one zeroed, aligned slot
  per key for the process, constructed once by the first caller and never destroyed. A key asked for with another size or
  alignment is refused with the reason. bc_shared_slot_users(key) names the libraries that resolved it.
- BC_EXCHANGE_KEY (bc_shared_slot.h) is the key of a group's rendezvous, with the protocol's version.
- engine: after declare, the receipt names the libraries sharing the slot (with --rank-devices); buffers of a failed start
  are released after the owning engine drains; the collective overlap queue keeps normal priority.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from bigcherry.patcher import Edit, FilePatch

SRC = Path(__file__).resolve().parent / "src"

# The build identity hashes this file's bytes only (patch_implementation_digest), so the src/ files it
# creates are pinned here: a src/ change must update these digests, which changes this file and the build.
SRC_SHA256 = {
    "bc_shared_slot.cpp": "663c5618be297b2f8b3e9e67f187940e4aaa56cdb2b92e5846aa859d9d832bec",
    "bc_shared_slot.h": "864c6bf1ab0986800af6acfffddfc5cf50f72985ce92adb6d5e48b673d1d7c5b",
    "bc_shared_slot_test.cpp": "e820233bf87f51ea8b038e07cb81612be4b226280e1d8424865d74fb62480492",
}


def _src_text(name: str) -> str:
    data = (SRC / name).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if SRC_SHA256.get(name) != got:
        raise RuntimeError(f"{name}: sha256 {got} is not the pinned {SRC_SHA256.get(name)}; update SRC_SHA256")
    return data.decode("utf-8")


def _edit(id: str, before: str, after: str, *, guard: str, max_span: int | None = None,
          rationale: str = "VTP14 N3: one all-reduce rendezvous across kernel libraries") -> Edit:
    return Edit(
        id=id,
        anchor=re.escape(before),
        mode="replace",
        text=after,
        guard=re.escape(guard),
        expect_matches=1,
        max_span_lines=max_span or max(6, before.count("\n") + 1),
        rationale=rationale,
    )


def _created(path: str, source: str, guard: str) -> FilePatch:
    return FilePatch(
        path=path,
        create=True,
        description="VTP14 N3 " + source,
        language="none",
        edits=(Edit(
            id="create-" + source.replace(".", "-").replace("_", "-"),
            anchor=r"\A",
            mode="insert_after",
            text=_src_text(source),
            guard=re.escape(guard),
            max_span_lines=1,
            expect_matches=1,
            rationale="Created files are anchored at the empty upstream file; create=True rejects any collision.",
        ),),
    )


ENGINE = FilePatch(path="core/engine_bringup.cpp", language="none", description="VTP14 N3 receipt", edits=(
    _edit(
        "n3-engine-include",
        "#include \"plugin/bc_rank_devices.h\" /* BC_VTP14_N1_ENGINE_INCLUDE */\n",
        "#include \"plugin/bc_rank_devices.h\" /* BC_VTP14_N1_ENGINE_INCLUDE */\n"
        "#include \"plugin/bc_shared_slot.h\" /* BC_VTP14_N3_ENGINE_INCLUDE */\n",
        guard="BC_VTP14_N3_ENGINE_INCLUDE",
        max_span=2,
    ),
    _edit(
        "n3-engine-receipt",
        "        if (bc_rank_collectives_agree(colls, &why) != RAD_OK) {\n"
        "            RAD_ERR(\"--rank-devices: the ranks' collectives differ: %s\", why.c_str());\n"
        "            return RAD_E_STATE;\n"
        "        }\n",
        "        if (bc_rank_collectives_agree(colls, &why) != RAD_OK) {\n"
        "            RAD_ERR(\"--rank-devices: the ranks' collectives differ: %s\", why.c_str());\n"
        "            return RAD_E_STATE;\n"
        "        }\n"
        "        /* BC_VTP14_N3_ENGINE_RECEIPT: which libraries met at the shared all-reduce rendezvous. */\n"
        "        {\n"
        "            std::string users;\n"
        "            const std::string k = BC_EXCHANGE_KEY + std::to_string(slot_base_);\n"
        "            for (const std::string& u : bc_shared_slot_users(k))\n"
        "                    users += (users.empty() ? \"\" : \", \") + u;\n"
        "            RAD_INFO(\"rank receipt: all-reduce rendezvous shared by %s\",\n"
        "                     users.empty() ? \"no library (no all-reduce was initialised)\" : users.c_str());\n"
        "        }\n",
        guard="BC_VTP14_N3_ENGINE_RECEIPT",
    ),
))

ENGINE_RETIRE = FilePatch(path="core/engine.cpp", language="none",
                          description="Release failed rendezvous allocations after the owning engine drains",
                          edits=(
    _edit(
        "n3-retire-rank-include",
        '#include "build/startup.h"\n',
        '#include "build/startup.h"\n'
        '#include "plugin/bc_shared_slot.h" /* BC_VTP14_N3_RETIRE_INCLUDE */\n',
        guard="BC_VTP14_N3_RETIRE_INCLUDE",
    ),
    _edit(
        "n3-retire-rank",
        "            r->ctx.shutdown();\n"
        "        }\n"
        "        if (cards_claimed_) {",
        "            r->ctx.shutdown();\n"
        "        }\n"
        "        // BC_VTP14_N3_RETIRE: rank workers have joined, and the library and devices are still live.\n"
        "        bc_shared_slot_retire_owner(owner_);\n"
        "        if (cards_claimed_) {",
        guard="BC_VTP14_N3_RETIRE:",
    ),
))

CTX_LANE_PRIO = FilePatch(path="core/runtime/ctx.cpp", language="none",
                          description="Keep the collective overlap queue at normal priority", edits=(
    _edit(
        "n3-collective-lane-normal-priority",
        "    RAD_TRY(rad_stream_create(&lane1_, 1));\n",
        "    RAD_TRY(rad_stream_create(&lane1_, 0)); /* BC_VTP14_N3_LANE_PRIO: 2.10 raised it; a waiting collective then competes with compute */\n",
        guard="BC_VTP14_N3_LANE_PRIO",
        rationale="2.10's high-priority collective queue cost the three-rank 27B a fifth of its decode rate over host-staged collectives",
    ),
))

PATCHES = (
    CTX_LANE_PRIO,
    ENGINE,
    ENGINE_RETIRE,
    _created("core/plugin/bc_shared_slot.h", "bc_shared_slot.h", "BC_VTP14_N3: one process-wide named slot"),
    _created("core/plugin/bc_shared_slot.cpp", "bc_shared_slot.cpp", "BC_VTP14_N3: see bc_shared_slot.h"),
    _created("tests/bc_shared_slot_test.cpp", "bc_shared_slot_test.cpp", "BC_VTP14_N3 (BigCherry managed patch rad0017)"),
)
