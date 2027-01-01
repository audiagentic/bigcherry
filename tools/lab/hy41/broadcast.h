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
}

extern "C" int hy41_broadcast(const RadArgs* args, RadStream stream) {
    ArCall call{};
    const int rc = ar_setup(args, &call, 0);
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
