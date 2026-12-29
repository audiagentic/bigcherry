"""Bind the per-library scratch hooks for every exchange provider of this engine."""
import hashlib
import re
from pathlib import Path

from bigcherry.patcher import Edit, FilePatch

# The patch digest must change with the header it installs.
header = (Path(__file__).resolve().parents[2] / "components/libexchange/bc_exchange_park.h").read_bytes()
if hashlib.sha256(header).hexdigest() != "9fd87c482dfb64b0351b1cd5f0b12b3f6fc4947631252d72ecd2a92cd9cd86f7":
    raise RuntimeError("Review bc_exchange_park.h and update the rad0150 digest")


def replace(key, old, new):
    return Edit(id="rum79-park-" + key, mode="replace", anchor=re.escape(old), text=new,
                guard=re.escape(new), expect_matches=1, max_span_lines=1,
                rationale="Bind the complete set of per-engine scratch providers")


PATCHES = [
    FilePatch(path="core/bc_exchange_park.h", create=True, language="none",
              description="Exchange scratch provider list", edits=(
        Edit(id="rum79-park-header", anchor=r"\A", mode="insert_after", text=header.decode(),
             guard="class ExchangePark", expect_matches=1, max_span_lines=1,
             rationale="Install the reviewed libexchange header in the core"),
    )),
    FilePatch(path="core/engine.h", language="none", description="Allow bound scratch callbacks", edits=(
        replace("free", "long long (*ar_park_fn_)(long long)", "std::function<long long(long long)> ar_park_fn_"),
        replace("count", "long long (*ar_parked_bytes_fn_)(long long, int)",
                "std::function<long long(long long, int)> ar_parked_bytes_fn_"),
        replace("restore", "int       (*ar_restore_fn_)(long long)", "std::function<int(long long)> ar_restore_fn_"),
    )),
    FilePatch(path="core/engine_bringup.cpp", language="none", description="Bind every complete provider", edits=(
        replace("include", '#include <dlfcn.h>', '#include <dlfcn.h>\n#include "bc_exchange_park.h"'),
        replace("list", "    ar_restore_fn_ = nullptr;", "    ar_restore_fn_ = nullptr;\n    ExchangePark exchange_park;"),
        replace("park-ptr", "ar_park_fn_         = reinterpret_cast", "auto park = reinterpret_cast"),
        replace("bytes-ptr", "ar_parked_bytes_fn_ = reinterpret_cast", "auto bytes = reinterpret_cast"),
        replace("restore-ptr", "ar_restore_fn_      = reinterpret_cast", "auto restore = reinterpret_cast"),
        Edit(id="rum79-park-collect", mode="replace",
             anchor=r"(?<=auto restore = reinterpret_cast<int \(\*\)\(long long\)>\(fr\);\n)            break;",
             text="            exchange_park.add(pl.handle, park, bytes, restore);",
             guard=r"exchange_park\.add\(", expect_matches=1, max_span_lines=1,
             rationale="Continue after each complete set of exchange hooks"),
        replace("bind", "    const Plugin* ap = reg_->plugin(plugins_.arch_plugin);",
                "    std::move(exchange_park).bind(ar_park_fn_, ar_parked_bytes_fn_, ar_restore_fn_);\n"
                "    const Plugin* ap = reg_->plugin(plugins_.arch_plugin);"),
    )),
]
