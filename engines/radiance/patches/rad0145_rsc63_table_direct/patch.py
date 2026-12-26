"""RSC63 step 2: the n-gram table copy reads the container directly, as the weight load does."""
import re

from bigcherry.patcher import Edit, FilePatch


def edit(key, anchor, text, guard):
    return Edit(id="rsc63-table-direct-" + key, mode="replace", anchor=re.escape(anchor), text=text, guard=re.escape(guard),
                expect_matches=1, max_span_lines=anchor.count("\n") + 1, rationale="one place seen whole")


INCLUDE = '#include "../rad_internal.h"\n'
READ = """        rd.emplace_back([&, lo, hi] {
            for (int64_t o = lo; o < hi && err.load() == RAD_OK; o += piece) {
                const int64_t b = std::min(piece, hi - o);
                const int rc = file.read_at(buf + o, b, foff + o);
"""

COPY = FilePatch(path="core/format/table_copy.cpp", language="none", description="direct reads", edits=(
    edit("include", INCLUDE, '#include "../device/directio.h"   /* BC_RSC63 */\n' + INCLUDE, "/* BC_RSC63 */"),
    edit("read", READ, """        rd.emplace_back([&, lo, hi] {
            /* BC_RSC63_READ: whole 4 KiB blocks bypass the page cache, queued one a thread (a DirectFile a thread:
             * its fallback buffer is not shared safely). The last partial block, an unaligned offset or destination
             * and a failed open read buffered, as before. */
            DirectFile direct;
            const int64_t a = DirectFile::alignment();
            const bool use = foff % a == 0 && reinterpret_cast<uintptr_t>(buf + lo) % a == 0 &&
                             direct.open(file.path(), RAD_DIO_READ | RAD_DIO_ALLOW_BUFFERED) == RAD_OK;
            for (int64_t o = lo; o < hi && err.load() == RAD_OK; o += piece) {
                const int64_t b = std::min(piece, hi - o);
                const int64_t head = use ? b - b % a : 0;
                int rc = head ? direct.read_at(buf + o, foff + o, head) : RAD_OK;
                if (rc >= 0 && head < b) rc = file.read_at(buf + o + head, b - head, foff + o + head);
""", "BC_RSC63_READ"),
))

PATCHES = [COPY]
