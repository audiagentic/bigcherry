"""RSC57: have the driver take a stream's queue off the card and put it back.

A compute queue of an RX 6900 XT that has been empty for a while can fail to start the next packets; a new packet does not
wake it, a reload does. Only cards the driver runs without MES: with MES a reload removes the queue, which can fail on a
busy card."""
import re

from bigcherry.patcher import Edit, FilePatch


CODE = r'''/* Relies on ROCr 7.2.4: hsa_amd_queue_set_priority calls UpdateQueue even for an unchanged priority
 * (runtime/hsa-runtime/core/driver/kfd, AqlQueue::SetPriority). The API does not promise it: recheck at every ROCm bump.
 * Returns 0 done, 1 not for this card, -1 no such stream, -2 a high-priority stream (its flag may not be its priority). */
int rad_stream_reload(hipStream_t st) {
    Stream* s = ours(st);
    if (!s || !s->q) return -1;
    if (!G().dev[(size_t)s->ord].no_mes) return 1;
    std::lock_guard<Stream> lk(*s);
    if (s->high) return -2;
    return (int)hsa_amd_queue_set_priority(s->q, HSA_AMD_QUEUE_PRIORITY_NORMAL);
}
/* A watchdog's reload from another thread: `sampled` is the read index it saw standing with packets pending. */
int rad_stream_reload_stalled(hipStream_t st, uint64_t sampled) {
    Stream* s = ours(st);
    return s && s->q ? reload_if_stalled(s, sampled) : -1;
}
int rad_stream_progress(hipStream_t st, uint64_t* written, uint64_t* read) {
    Stream* s = ours(st);
    if (!s || !s->q) return -1;
    *written = hsa_queue_load_write_index_scacquire(s->q);
    *read = hsa_queue_load_read_index_scacquire(s->q);
    return 0;
}

'''

NET = r'''/* RSC57: a queue that did not start its packets is started by a reload. These are the watchdogs' reloads: a writer may hold
 * the stream's lock while it waits on the stopped queue, so the lock is only tried, and under it the queue must still stand
 * where it was sampled, with packets pending. 0 reloaded, 1 not for this card, 3 lock busy (try again), 4 it moved or has
 * nothing pending, -2 a high-priority stream, else the runtime's status. */
int reload_if_stalled(Stream* s, uint64_t sampled) {
    if (!G().dev[(size_t)s->ord].no_mes) return 1;
    if (!s->try_lock()) return 3;
    const uint64_t rd = hsa_queue_load_read_index_scacquire(s->q);
    const uint64_t wr = hsa_queue_load_write_index_scacquire(s->q);
    int rc = 4;
    if (s->high) rc = -2;
    else if (rd == sampled && rd < wr) rc = (int)hsa_amd_queue_set_priority(s->q, HSA_AMD_QUEUE_PRIORITY_NORMAL);
    s->unlock();
    if (rc != 4 && rc != -2)
        RAD_WARN("device %d: queue %p has not advanced (written %" PRIu64 ", read %" PRIu64 "): reloaded, status %d", s->ord,
                 (void*)s->q, wr, rd, rc);
    return rc;
}

/* The stream this thread waits for, where the wait would be called stalled: at bring-up nothing else runs that could cover
 * for it. No registry lock is held. */
thread_local Stream* t_waited = nullptr;

bool reload_waited(uint64_t sampled) {
    Stream* s = t_waited;
    return s && s->q && reload_if_stalled(s, sampled) == 0;
}

'''

LAUNCH = ("hipError_t hipLaunchKernel(const void* f, dim3 g, dim3 b, void** args, size_t shm, "
          "hipStream_t st) {\n")
DEV = "    std::atomic<uint64_t> host_epoch{1};\n};\n"
FOUND = "                found = true;\n                break;\n"
DUMP = "void dump_queues(const char* where) {\n"
SAMPLED = "    bool sampled = false;\n"
UNLOCK = "    void unlock() { busy.store(false, std::memory_order_release); }\n"
WAIT = ("    if (const int rc = host_wait(sig); rc < 0) {\n"
        "        restore_ride();\n")
STALLED = "        const OwnerProg op = owner_progress(owner);\n"

PATCHES = (
    FilePatch(path="core/device/aql.cpp", language="none", edits=(
        Edit(id="stream-reload-try-lock", mode="replace", anchor=re.escape(UNLOCK),
             text=UNLOCK + "    bool try_lock() { return !busy.exchange(true, std::memory_order_acquire); }\n",
             guard=re.escape("bool try_lock()"), expect_matches=1, max_span_lines=2,
             rationale="A watchdog must not wait for a writer that waits for the stopped queue."),
        Edit(id="stream-reload-card", mode="replace", anchor=re.escape(DEV),
             text=DEV[:-3] + "    bool        no_mes = false;      /* the driver runs this card without MES firmware */\n};\n",
             guard=re.escape("bool        no_mes = false;"), expect_matches=1, max_span_lines=3,
             rationale="Which cards a queue reload may be used on."),
        Edit(id="stream-reload-detect", mode="replace", anchor=re.escape(FOUND),
             text='''                {
                    /* Read from the driver, not guessed from the version; a folder that cannot be read means no. */
                    std::string fw = bus;
                    for (char& c : fw) c = (char)std::tolower((unsigned char)c);
                    fw = "/sys/bus/pci/devices/" + fw + "/fw_version";
                    /* Only a missing file means no MES; any other failure to look leaves the card out. */
                    g.dev[(size_t)i].no_mes = ::access(fw.c_str(), R_OK | X_OK) == 0 &&
                                              ::access((fw + "/mes_fw_version").c_str(), F_OK) != 0 && errno == ENOENT;
                    if (g.dev[(size_t)i].no_mes) RAD_INFO("device %d: no MES firmware, a stalled queue is reloaded", i);
                }
''' + FOUND, guard=re.escape("no MES firmware, a stalled queue is reloaded"), expect_matches=1, max_span_lines=3,
             rationale="At device discovery, where the PCI address is known."),
        Edit(id="stream-reload-net", mode="replace", anchor=re.escape(DUMP), text=NET + DUMP,
             guard=re.escape("bool reload_waited(uint64_t sampled)"), expect_matches=1, max_span_lines=2,
             rationale="Before the host waits that name the stream."),
        Edit(id="stream-reload-once", mode="replace", anchor=re.escape(SAMPLED),
             text=SAMPLED + "    bool reloaded = false;\n    bool waited_seen = false;\n    uint64_t waited_rd = 0;\n", guard=re.escape("bool reloaded = false;"), expect_matches=1,
             max_span_lines=2, rationale="One reload a wait."),
        Edit(id="stream-reload-before-report", mode="replace", anchor=re.escape(STALLED),
             text='''        /* RSC57: the waited queue alone, before the sum of all queues: anything else that moves would hide it. */
        if (!dma && !reloaded && t_waited && t_waited->q) {
            const uint64_t rd = hsa_queue_load_read_index_scacquire(t_waited->q);
            const bool pending = rd < hsa_queue_load_write_index_scacquire(t_waited->q);
            const bool stands = waited_seen && pending && rd == waited_rd;   /* pending at both samples */
            waited_seen = pending;
            waited_rd = rd;
            if (stands && reload_waited(rd)) {
                reloaded = true;
                return;
            }
        }
''' + STALLED, guard=re.escape("the waited queue alone"), expect_matches=1, max_span_lines=2,
             rationale="The place every host wait looks for progress."),
        Edit(id="stream-reload-waited", mode="replace", anchor=re.escape(WAIT), text="""    t_waited = s;
    const int waited = host_wait(sig);
    t_waited = nullptr;
    if (const int rc = waited; rc < 0) {
        restore_ride();
""", guard=re.escape("t_waited = s;"), expect_matches=1, max_span_lines=3,
             rationale="The stream synchronisation is the one wait that knows its queue."),
        Edit(id="stream-reload-export", mode="replace", anchor=re.escape(LAUNCH), text=CODE + LAUNCH,
             guard=re.escape("int rad_stream_reload(hipStream_t st)"), expect_matches=1, max_span_lines=2,
             rationale="Inside the file's extern C block, so the helper can name it."),
    )),
)
