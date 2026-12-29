"""Pick an idle queue on the least occupied pipe for the current device."""
import re
from bigcherry.patcher import Edit, FilePatch

def change(key, old, new):
    return Edit(id="rum79-spare-"+key, mode="replace", anchor=re.escape(old),
                text=new, guard=re.escape(new), expect_matches=1,
                max_span_lines=old.count("\n")+1,
                rationale="Use queue occupancy independently of stream priority")

PATCHES = [FilePatch(path="core/device/aql.cpp", language="none",
    description="Prefer the least occupied pipe when reusing a queue", edits=(
    change("hint", """     * Matching high_priority != 0 (lane 1) to parity 1 and normal streams (lane 0) to parity 0
     * keeps dual-lane queues on separate CP pipes instead of colliding on one pipe. */""",
           """     * Count active queues on each pipe, excluding spare queues. Lane priority
     * is independent of placement and both lanes can use normal priority. */"""),
    change("priority", """            const uint8_t want_pipe = high_priority ? 1u : 0u;
            std::lock_guard<std::mutex> lk(g_spare_mu);""",
           """            // Same lock order as a_stream_trim: spares before the stream list.
            std::lock_guard<std::mutex> lk(g_spare_mu);"""),
    change("pick", """                size_t pick = 0;
                for (size_t i = 0; i < v.size(); ++i) {
                    if (v[i]->pipe_hint == want_pipe) { pick = i; break; }
                }""", """                const size_t pick = bc_spare_pick(ord, v);"""),
    change("load", "int a_stream_create(RadStream* out, int high_priority) {", """/* Call with g_spare_mu held. Count a queue as claimed as soon as it
 * leaves the spare list, even before its new owner finishes setup. */
static void bc_pipe_load(int ord, size_t (&load)[2]) {
    std::lock_guard<std::mutex> ls(G().streams_mu);
    for (const Stream* s : G().streams)
        if (s->ord == ord) ++load[s->pipe_hint];
    for (const Stream* s : g_spare[ord]) --load[s->pipe_hint];
}

static size_t bc_spare_pick(int ord, const std::vector<Stream*>& v) {
    size_t load[2] = {};
    bc_pipe_load(ord, load);
    size_t pick = 0;
    for (size_t i = 1; i < v.size(); ++i)
        if (load[v[i]->pipe_hint] < load[v[pick]->pipe_hint]) pick = i;
    return pick;  // FIFO on a tie.
}

int a_stream_create(RadStream* out, int high_priority) {"""),
    change("log", "void stamps_at_exit() { stamps_close(); }", """void stamps_at_exit() { stamps_close(); }

void note_compute_queue(void* stream) {
    Stream* s = ours(stream);
    if (!s || s->ord < 0 || s->ord >= kMaxDevices) return;
    static std::atomic<bool> noted[kMaxDevices]{};
    if (noted[s->ord].exchange(true, std::memory_order_relaxed)) return;
    size_t load[2] = {};
    {
        std::lock_guard<std::mutex> lk(g_spare_mu);
        bc_pipe_load(s->ord, load);
    }
    RAD_INFO("device: card %d compute queue %llu, pipe parity %u, %zu other active queues on that parity",
             s->ord, (unsigned long long)s->q->id, (unsigned)s->pipe_hint, load[s->pipe_hint] - 1);
}"""),
)), FilePatch(path="core/device/aql.h", language="none",
    description="Declare the compute queue diagnostic", edits=(
    change("declare", "void stamps_at_exit();", """void stamps_at_exit();
void note_compute_queue(void* stream);"""),
)), FilePatch(path="core/runtime/ctx.cpp", language="none",
    description="Identify the compute queue at context setup", edits=(
    change("compute", "    /* The second lane is created lazily; see lane_init(). */", """#if RAD_HAVE_HIP
    if (!props.is_host_backend && std::strcmp(device_backend_name(), "aql") == 0)
        aql::note_compute_queue(stream_);
#endif
    /* The second lane is created lazily; see lane_init(). */"""),
))]
