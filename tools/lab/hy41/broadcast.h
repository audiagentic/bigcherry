// Compiled inside the exchange plugin alongside the native one-shot dispatch.
// Every block uses the existing sequence, parity, release and acquire protocol.
// One writer per message. No copy of either peer's zero contribution.
#pragma once

namespace {
__global__ void hy41_publish(int4* data, R4DArWidePeers<int4, 2> peers,
                            const int4* local, unsigned* flags, unsigned* seq,
                            int stride, int rank, int owner, int words,
                            int drain, int acq, int pub) {
    __shared__ unsigned ticket, slot;
    r4d_ar_seq_take(seq, R4D_AR_WIDE_MAX_BLOCKS, ticket, slot);
    const int span = (words + int(gridDim.x) - 1) / int(gridDim.x);
    const int first = int(blockIdx.x) * span;
    const int end = first + span < words ? first + span : words;
    const size_t offset = (size_t(slot) * 3 + owner) * stride;
    if (rank == owner) {
        for (int k = first + threadIdx.x; k < end; k += blockDim.x) {
            const int4 word = data[k];
            peers.scratch[0][offset + k] = word;
            peers.scratch[1][offset + k] = word;
        }
    }
    r4d_ar_handshake<3>(peers, flags, blockIdx.x, rank, 2u * ticket, drain, acq, pub);
    if (rank != owner)
        for (int k = first + threadIdx.x; k < end; k += blockDim.x)
            data[k] = local[offset + k];
}
// Both peers already hold the normalised input. Each sends the gate logits
// of its own half to the attention owner. Never send KV rows or keys.
// The slot is disjoint by sender, including on repeated changes of M.
__global__ void hy41_collect_gate(const int4* half_gate, int4* gate,
                                   R4DArWidePeers<int4, 2> peers, const int4* local,
                                   unsigned* flags, unsigned* seq, int stride,
                                   int rank, int words, int drain, int acq, int pub) {
    __shared__ unsigned ticket, slot;
    r4d_ar_seq_take(seq, R4D_AR_WIDE_MAX_BLOCKS, ticket, slot);
    const int span = (words + int(gridDim.x) - 1) / int(gridDim.x);
    const int first = int(blockIdx.x)*span;
    const int end = first+span < words ? first+span : words;
    const size_t base = size_t(slot)*3*stride;
    if (rank) {
        // The first peer of either sender is rank zero.
        const size_t to = base + size_t(rank)*stride;
        for (int i = first+threadIdx.x; i < end; i += blockDim.x)
            peers.scratch[0][to+i] = half_gate[i];
    }
    r4d_ar_handshake<3>(peers, flags, blockIdx.x, rank, 2u*ticket, drain, acq, pub);
    if (!rank) {
        constexpr int cols = 8192/8;
        for (int i = first+threadIdx.x; i < end; i += blockDim.x) {
            const int pos = (i/cols)*2*cols+i%cols;
            gate[pos] = local[base+stride+i];
            gate[pos+cols] = local[base+2*stride+i];
        }
    }
}

// Each peer reads a compact stripe of the expanded window values. The
// owner packs its own columns locally. All ranks use the same peer span,
// grid and ticket progression, including the last partial grid block.
__global__ void hy41_stripes(const int4* input, int4* out, R4DArWidePeers<int4, 2> peers,
                             const int4* local, unsigned* flags, unsigned* seq, int stride,
                             int rank, int width, int cols, int rows, int drain, int acq, int pub) {
    __shared__ unsigned ticket, slot;
    r4d_ar_seq_take(seq, R4D_AR_WIDE_MAX_BLOCKS, ticket, slot);
    const int home = width - 2*cols;
    const int words = rows*cols;
    const int span = (words + int(gridDim.x) - 1) / int(gridDim.x);
    const int first = int(blockIdx.x) * span;
    const int end = first + span < words ? first + span : words;
    const size_t offset = size_t(slot) * 3 * stride;
    if (!rank) {
        for (int k = first + threadIdx.x; k < end; k += blockDim.x) {
            const int pos = (k/cols)*width + home + k%cols;
            peers.scratch[0][offset+k] = input[pos];
            peers.scratch[1][offset+k] = input[pos+cols];
        }
    }
    r4d_ar_handshake<3>(peers, flags, blockIdx.x, rank, 2u * ticket, drain, acq, pub);
    if (rank) {
        for (int k = first + threadIdx.x; k < end; k += blockDim.x)
            out[k] = local[offset+k];
    } else {
        for (int k = blockIdx.x*blockDim.x+threadIdx.x; k < home*rows; k += gridDim.x*blockDim.x)
            out[k] = input[(k/home)*width + k%home];
    }
}
}

extern "C" int hy41_broadcast(const RadArgs* args, RadStream stream) {
    ArCall call{};
    if (!args) return RAD_E_INVAL;
    const long stripe = r4d_geti_or(args, "projection_heads", 0);
    const long collect = r4d_geti_or(args, "collect_gate", 0);
    if (collect && (stripe || collect != 1 || args->n_t != 2)) return RAD_E_SHAPE;
    RadArgs source = *args;
    // ar_setup checks the full input. A stripe has a separately checked compact output.
    if ((collect || stripe) && source.n_t == 2) source.n_t = 1;
    const int rc = ar_setup(&source, &call, 0);
    if (rc != RAD_OK) return rc;
    const ArInst* in = call.in;
    const long owner = r4d_geti_or(args, "owner", -1);
    if (in->world != 3 || owner < 0 || owner >= 3 || in->rank < 0 || in->rank >= 3 ||
        in->dtype != 0 || in->esize != 2 || call.inp != call.out ||
        call.numel % 8 || in->slot16 <= 0 || in->slot16 > INT_MAX / 2 ||
        !in->my_scratch || !in->my_flags || !in->my_seq) return RAD_E_SHAPE;
    R4DArWidePeers<int4, 2> peers{};
    for (int i = 0; i < 2; ++i) {
        if (!in->peer_scratch[i] || !in->peer_flags[i]) return RAD_E_STATE;
        peers.rank[i] = i < in->rank ? i : i + 1;
        peers.scratch[i] = (int4*)in->peer_scratch[i];
        peers.flags[i] = (unsigned*)in->peer_flags[i];
    }
    int blocks = call.nblocks;
    if (blocks <= 0 || blocks > R4D_AR_WIDE_MAX_BLOCKS ||
        call.nthreads < 64 || call.nthreads > 1024) return RAD_E_SHAPE;
    if (collect) {
        const RadTensor* y = r4d_opt(args, 1);
        if (owner || call.numel < 8192 || call.numel > 16*8192 || call.numel % 8192 ||
            call.numel/8 > in->slot16 || args->t[0].dtype != RAD_BF16 ||
            !y || !y->data || y->dtype != RAD_BF16 || !r4d_contig(y) ||
            !r4d_aligned(y->data,16) || r4d_addr(y) == call.inp ||
            r4d_numel(y) != 2*call.numel) return RAD_E_SHAPE;
        hy41_collect_gate<<<blocks, call.nthreads, 0, (hipStream_t)stream>>>(
            (const int4*)call.inp, (int4*)y->data, peers, (const int4*)in->my_scratch,
            (unsigned*)in->my_flags, (unsigned*)in->my_seq, int(in->slot16),
            in->rank, int(call.numel/8), call.drain, call.acq, call.pub);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (stripe) {
        constexpr int heads = 64, value = 256, elems = heads * value;
        const RadTensor* y = r4d_opt(args, 1);
        const int64_t rows = call.numel / elems;
        if (owner != 0 || (stripe != 8 && stripe != 16) || call.numel % elems ||
            rows < 1 || rows > 1024 || rows*stripe*value/8 > in->slot16 ||
            args->t[0].dtype != RAD_BF16 || !y || y->dtype != RAD_BF16 || !r4d_contig(y) ||
            !r4d_aligned(y->data,16) || r4d_addr(y) == call.inp ||
            r4d_numel(y) != rows * value * (in->rank ? stripe : heads - 2*stripe))
            return RAD_E_SHAPE;
        hy41_stripes<<<blocks, call.nthreads, 0, (hipStream_t)stream>>>(
            (const int4*)call.inp, (int4*)y->data, peers, (const int4*)in->my_scratch,
            (unsigned*)in->my_flags, (unsigned*)in->my_seq, int(in->slot16),
            in->rank, elems/8, int(stripe)*value/8, int(rows), call.drain, call.acq, call.pub);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    for (long at = 0; at < call.numel / 8; ) {
        const long left = call.numel / 8 - at;
        const int words = int(left < in->slot16 ? left : in->slot16);
        hy41_publish<<<blocks, call.nthreads, 0, (hipStream_t)stream>>>(
            (int4*)call.inp + at, peers, (const int4*)in->my_scratch,
            (unsigned*)in->my_flags, (unsigned*)in->my_seq, int(in->slot16),
            in->rank, int(owner), words, call.drain, call.acq, call.pub);
        if (hipGetLastError() != hipSuccess) return RAD_E_DEVICE;
        at += words;
    }
    return RAD_OK;
}
