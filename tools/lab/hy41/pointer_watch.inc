// Private ENG39 diagnostic, included from issue.cpp in the disposable lane.
// Queue snapshots on the issuing stream. Read them only after the step drains.
// A zero allocation serial means the address isn't in the ordinary AQL map
// (e.g. elastic memory). Never treat such a result as a verified allocation.
extern "C" uint64_t hy41_allocation(const void*, size_t);

bool hy41_mapped(const void*, size_t);

static bool verified_span(const void* p, size_t bytes) {
    return hy41_allocation(p, bytes) || hy41_mapped(p, bytes);
}

struct Ctx::Watch {
    static constexpr int operands[] = {2, 3, 6, 7};
    unsigned op, routes, width;
    void* arg[9];
    void* expected[4][86];
    void* initial[4][86];
    void* before[4][86];
    void* after[4][86];
    int offsets[173], sorted[16384];

    int copy(bool post, RadStream stream) {
        for (int i = 0; i < 4; i++) {
            auto dst = post ? after[i] : before[i];
            RAD_TRY(rad_memcpy_async(dst, arg[operands[i]], sizeof(before[i]), stream));
        }
        if (!post) {
            RAD_TRY(rad_memcpy_async(offsets, arg[5], sizeof(offsets), stream));
            RAD_TRY(rad_memcpy_async(sorted, arg[4], routes * sizeof(int), stream));
        }
        return RAD_OK;
    }

    bool check(int rank) const {
        const unsigned rows = width == 1536 ? routes : routes / 16;
        unsigned outside = 0, moved = 0, changed = 0, stale = 0;
        unsigned unknown = !verified_span(arg[0], rows * 1536) +
                           !verified_span(arg[1], rows * 48) +
                           !verified_span(arg[4], routes * sizeof(int)) +
                           !verified_span(arg[5], sizeof(offsets)) +
                           !verified_span(arg[8], routes * width * 2);
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 86; ++j) {
                void* p = before[i][j];
                moved += initial[i][j] != expected[i][j];
                stale += p != expected[i][j];
                changed += p != after[i][j];
                if (!p || p != after[i][j] || p != expected[i][j] ||
                    (uintptr_t)p % ((i & 1) ? 2 : 16)) {
                    fprintf(stderr, "HYWATCH mismatch rank=%d op=%u operand=%d entry=%d "
                            "initial=%p expected=%p before=%p after=%p\n", rank, op, operands[i],
                            j, initial[i][j], expected[i][j], p, after[i][j]);
                    fflush(stderr);
                    return false;
                }
            }
        }

        // Replay every wave's row selection, including the zero-filled tail
        // of expert slots that the other owners compute.
        if (offsets[0] != 0) return false;
        for (int i = 0; i < 172; ++i) {
            if (offsets[i + 1] < offsets[i] || unsigned(offsets[i + 1]) > routes) return false;
            if (offsets[i] == offsets[i + 1]) continue;
            const unsigned k = 2 * (i & 1);
            outside += !verified_span(before[k][i / 2], width * 768);
            outside += !verified_span(before[k + 1][i / 2], width * 24);
        }
        unsigned covered = 0;
        for (unsigned group = 0; group < routes / 16 + 172; ++group) {
            unsigned id = 0;
            for (unsigned bit = 128; bit; bit >>= 1) {
                const unsigned next = id + bit;
                if (next <= 172 && next + unsigned(offsets[next]) / 16 <= group) id = next;
            }
            const unsigned begin = offsets[id];
            const unsigned row = begin + (group - id - begin / 16) * 16;
            const unsigned end = id == 172 ? routes : unsigned(offsets[id + 1]);
            if (row >= end) continue;
            if (row != covered) return false;
            covered = std::min(row + 16, end);
            if (id == 172) continue;
            for (unsigned src = row; src < covered; ++src) {
                const unsigned ar = width == 1536 ? src : unsigned(sorted[src]) / 16;
                if (ar >= rows) return false;
            }
        }
        const bool complete = covered == routes;
        fprintf(stderr, "HYWATCH rank=%d op=%u width=%u routes=%u live=%d covered=%u "
                "table=%p allocation=%llu x=%p scale=%p sorted=%p offsets=%p y=%p "
                "moved=%u stale=%u changed=%u unknown=%u outside=%u\n", rank, op, width, routes,
                offsets[172], covered, arg[2], (unsigned long long)hy41_allocation(arg[2], sizeof(before[0])),
                arg[0], arg[1], arg[4], arg[5], arg[8], moved, stale, changed, unknown, outside);
        return complete;
    }
};

int Ctx::watch_collect() {
    RAD_TRY(rad_stream_sync(stream_));
    if (lane1_) RAD_TRY(rad_stream_sync(lane1_));
    for (int i = 0; i < watch_count_; ++i) {
        const Watch& w = watch_[i];
        if (!w.check(rank())) {
            fprintf(stderr, "HYWATCH invalid rank=%d op=%u routes=%u terminal=%d\n",
                    rank(), w.op, w.routes, w.offsets[172]);
            fflush(stderr);
            return RAD_E_INVAL;
        }
    }
    watch_count_ = 0;
    fflush(stderr);
    return RAD_OK;
}
