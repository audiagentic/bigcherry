#pragma once

// Lane route inverse, token reduce and publish kernels (pure move of moe_remote_gpu.h, RCS02).
#include "moe_lane_common.h"
#include "lane_publish_contract.h"

namespace r3_moe_gpu {

__global__ void lane_route_inverse(const int32_t* sorted, int32_t* inv, uint32_t routes, uint32_t slots) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= routes) return;
    const int32_t flat = sorted[i];
    if (flat >= 0 && (uint32_t)flat < slots) inv[flat] = (int32_t)i;
}

/* R3_MOE_WORKER_COMBINE, chunked (RAD42): where a large-lane reduce publishes its chunks. cnt: kCombineChunks counters in
 * this card's memory, zeroed before the kernel; seq_out: this helper's Header::chunks.seq[k] row (mapped host memory), or
 * null when the step is not chunked; seq: this request's sequence. */
struct LaneChunks {
    uint32_t* cnt;
    uint32_t* seq_out;
    uint32_t seq;
};

/* Every token block of the reduce, written row or not, counts itself into its chunk; the block that completes a chunk
 * publishes the request sequence for it with a system-scope release. Each thread has drained its own mapped-host stores
 * (s_waitcnt) before the barrier, so the chunk's rows are in host memory before its word is. */
__device__ inline void lane_chunk_publish(const LaneChunks& c, uint32_t token, uint32_t rows) {
    using namespace r3::moe_shm;
    if (!c.seq_out) return;
    __syncthreads();
    if (threadIdx.x != 0) return;
    __threadfence_system();
    const uint32_t chunk = token / kCombineChunkRows;
    const uint32_t in_chunk = min(rows - chunk * kCombineChunkRows, kCombineChunkRows);
    const uint32_t prev = __hip_atomic_fetch_add(&c.cnt[chunk], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (prev + 1u == in_chunk) {
        __threadfence_system();
        __hip_atomic_store(&c.seq_out[chunk], c.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* One row a token with any helper route: the router-weighted sum of its helper-computed experts, slot
 * order, f32 accumulator, narrowed once to bf16 (moe_gather arithmetic over the slots this helper owns).
 * Tokens without a route are not written; the engine's merge reads only tokens it routed here. */
__global__ void lane_reduce_tokens(const uint16_t* down, const int32_t* inv,
                                   const float* ew, uint16_t* dst, uint32_t rows, uint32_t hidden,
                                   uint32_t poison, LaneShape shape, LaneChunks chunks) {
    using namespace r3::moe_shm;
    const uint32_t token = blockIdx.x;
    if (token >= rows) return;
    __shared__ int32_t row[kMaxTopK];
    __shared__ float w[kMaxTopK];
    __shared__ uint32_t any;
    if (threadIdx.x == 0) {
        any = 0;
        for (uint32_t slot = 0; slot < shape.top_k; ++slot) {
            const uint32_t flat = token * shape.top_k + slot;
            row[slot] = inv[flat];
            w[slot] = ew[flat];
            any |= row[slot] >= 0 ? 1u : 0u;
        }
    }
    __syncthreads();
    if (any) {   /* a block without a route writes nothing but still counts into its chunk */
    uint16_t* out = dst + (uint64_t)token * hidden;
    for (uint32_t col = threadIdx.x; col < hidden; col += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t slot = 0; slot < shape.top_k; ++slot) {
            if (row[slot] < 0) continue;
            const uint64_t at = (uint64_t)(uint32_t)row[slot] * hidden + col;
            acc += w[slot] * __uint_as_float((uint32_t)down[at] << 16);
        }
        uint32_t u = __float_as_uint(acc);
        u += 0x7fffu + ((u >> 16) & 1u);
        out[col] = poison == 1u ? (uint16_t)0x447au : poison == 2u ? (uint16_t)0 : (uint16_t)(u >> 16);
    }
    /* Mapped host memory is fine-grained/uncached. Drain every writer wave's posted stores
     * before the later release flag, matching libr4d's no-P2P all-reduce host path. */
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");   /* gfx12 splits the wait counters */
#else
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");   /* the gfx10 / gfx11 spelling of the store drain */
#endif
    }
    lane_chunk_publish(chunks, token, rows);
}

/* lane_reduce_tokens, eight columns a thread: 16-byte loads of the expert rows and one 16-byte store to the mapped
 * result. Per column the arithmetic is the scalar kernel's (slot order, f32 accumulator, one bf16 rounding), so the
 * output is bit-identical; the 2-byte stores to uncached host memory ran at ~12 GB/s. */
__global__ void lane_reduce_tokens_v(const uint16_t* down, const int32_t* inv,
                                     const float* ew, uint16_t* dst, uint32_t rows, uint32_t hidden,
                                     uint32_t poison, LaneShape shape, LaneChunks chunks) {
    using namespace r3::moe_shm;
    const uint32_t token = blockIdx.x;
    if (token >= rows) return;
    __shared__ int32_t row[kMaxTopK];
    __shared__ float w[kMaxTopK];
    __shared__ uint32_t any;
    if (threadIdx.x == 0) {
        any = 0;
        for (uint32_t slot = 0; slot < shape.top_k; ++slot) {
            const uint32_t flat = token * shape.top_k + slot;
            row[slot] = inv[flat];
            w[slot] = ew[flat];
            any |= row[slot] >= 0 ? 1u : 0u;
        }
    }
    __syncthreads();
    if (any) {   /* a block without a route writes nothing but still counts into its chunk */
    uint4* out = reinterpret_cast<uint4*>(dst + (uint64_t)token * hidden);
    for (uint32_t c8 = threadIdx.x; c8 < hidden / 8; c8 += blockDim.x) {
        float acc[8];
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) acc[k] = 0.0f;
        for (uint32_t slot = 0; slot < shape.top_k; ++slot) {
            if (row[slot] < 0) continue;
            const uint4 d = *reinterpret_cast<const uint4*>(down + (uint64_t)(uint32_t)row[slot] * hidden + (uint64_t)c8 * 8);
            const uint32_t dw[4] = {d.x, d.y, d.z, d.w};
#pragma unroll
            for (uint32_t k = 0; k < 4; ++k) {
                acc[2 * k] = fmaf(w[slot], __uint_as_float(dw[k] << 16), acc[2 * k]);
                acc[2 * k + 1] = fmaf(w[slot], __uint_as_float(dw[k] & 0xffff0000u), acc[2 * k + 1]);
            }
        }
        uint32_t o[4];
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t h[2];
#pragma unroll
            for (uint32_t j = 0; j < 2; ++j) {
                uint32_t u = __float_as_uint(acc[2 * k + j]);
                u += 0x7fffu + ((u >> 16) & 1u);
                h[j] = poison == 1u ? 0x447au : poison == 2u ? 0u : (u >> 16);
            }
            o[k] = h[0] | (h[1] << 16);
        }
        out[c8] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
    asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
    }
    lane_chunk_publish(chunks, token, rows);
}


/* Every mapped result writer has drained before this kernel can run. Publish completion with a
 * system-scope release; the engine-side join waits with a system-scope acquire. A pre-queued wait released at burst end
 * (RAD20) is above the lane's publish limit (device memory, set by the helper while it parks): it publishes nothing. */
/* R3_MOE_WORKER_TRACE (RAD40): one stage stamp of this request, on the helper's clock. */
__global__ void lane_stage_stamp(r3::moe_shm::Request* q, uint32_t i) {
    if (blockIdx.x || threadIdx.x) return;
    q->stage_trace[i] = wall_clock64();
}

/* A native large lane's result, one block a token: the rows its routes name (lane_mark_rows; the engine's merge reads no
 * other) from the program's output to mapped host memory, each counted into its combine chunk as the lane reduce does.
 * words: 16-byte words a row. */
__global__ void lane_native_rows(const uint4* src, const uint8_t* mask, uint4* dst, uint32_t rows, uint32_t words,
                                 LaneChunks chunks) {
    const uint32_t token = blockIdx.x;
    if (token >= rows) return;
    if (mask[token]) {
        for (uint32_t c = threadIdx.x; c < words; c += blockDim.x)
            dst[(uint64_t)token * words + c] = src[(uint64_t)token * words + c];
#if defined(__GFX12__)
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
        asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
    }
    lane_chunk_publish(chunks, token, rows);
}

#if R3MOE_NATIVE_PREQUEUE
// Canceled slots cannot write the result or publish completion.
__global__ void native_dynamic_finish(r3::moe_shm::Request* q, uint32_t* done,
    const uint32_t* state,const uint4* src,uint4* dst,uint32_t seq,uint32_t hidden) {
    if(*state==0)return;
    if(threadIdx.x==0) q->stage_trace[1]=wall_clock64();   /* the block's recorded ops are done and this launch has begun */
    if(*state==1) {
        const uint32_t n=q->rows*(hidden/8);
        for(uint32_t i=threadIdx.x;i<n;i+=blockDim.x)dst[i]=src[i];
        __threadfence_system();
    }
    __syncthreads();
    if(threadIdx.x==0){q->trace[4]=wall_clock64();lane_store_sys_rel(done,seq);}
}
#endif

__global__ void lane_publish_done(r3::moe_shm::Request* q, uint32_t* done_sequence, uint32_t sequence,
                                  const uint32_t* publish_limit) {
    if (blockIdx.x || threadIdx.x || !r3::lane_publish::permitted(sequence, __atomic_load_n(publish_limit, __ATOMIC_RELAXED))) return;
    q->trace[4] = wall_clock64();   /* R3_MOE_WORKER_TRACE: this device's clock */
    /* No Request completion words: the GPU engine proves completion by the lane's done_sequence alone, and each mapped
     * store here would sit between the helper's work and the release the engine waits on. The lane's epoch/slot are for
     * the quiescence check (r3_moe_wait_drained), not for the per-layer wait. */
    /* Main's completion: one release of done_sequence and nothing else over the link. The lane's done epoch/slot are
     * written by the helper CPU when it acknowledges a drain (worker_lanes.h), not here on every request: hardware
     * bisect showed these two per-request stores cost most of slice C's decode overhead. */
    lane_store_sys_rel(done_sequence, sequence);
}

}  // namespace r3_moe_gpu
