// Two speculative rows share the decode of each vocabulary weight.
// Stage the six activation blocks once per CTA. Use the same split,
// ordered dot products, scale application and final reduction as libr3d.
__global__ __launch_bounds__(64) void head_pair(const uint8_t *a, const float *as, const uint8_t *b,
                                                const uint16_t *bs, float *partial, int pitch) {
    __shared__ uint32_t acts[2][3][64];
    const int n = blockIdx.x * 64 + threadIdx.x;
    const int g0 = blockIdx.y * 3;
    for (int i = threadIdx.x; i < 384; i += 64) {
        const int r = i / 192, j = (i % 192) / 64, k = i % 64;
        const int offset = r * pitch + (g0 + j) * 128 + 2 * k;
        acts[r][j][k] = e4m3x2_to_f16x2(uint32_t(a[offset]) | (uint32_t(a[offset + 1]) << 8));
    }
    __syncthreads();
    __shared__ uint4 tile[8][64];
    float sum[2] = {};
#pragma unroll 1
    for (int block = 0; block < 3; ++block) {
        const int g = g0 + block;
        // One 128-byte group per eight neighbouring lanes. Transpose
        // in LDS so all dot products retain their native reduction order.
        if (block)
            __syncthreads();
#pragma unroll
        for (int t = threadIdx.x; t < 512; t += 64) {
            int row = (t / 8), k = t % 8;
            const uint8_t *p = b + (blockIdx.x * 64 + row) * 3072 + g * 128 + k * 16;
            tile[k][row ^ k] = *(const uint4 *)p;
        }
        __syncthreads();
        const float scale = bf16_to_f32(bs[(n / 128) * 24 + g]);
        float dot[2] = {};
#pragma unroll
        for (int k = 0; k < 64; k += 8) {
            uint32_t pair[8];
            auto load = tile[k / 8][threadIdx.x ^ (k / 8)];
            const unsigned packed[] = {load.x, load.y, load.z, load.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                unsigned code = (packed[i >> 1] >> (16 * (i & 1))) & 65535u;
                unsigned x = __builtin_amdgcn_perm(0u, code, 0x04010400u);
                // E4M3 normal and subnormal values as an exact 2^-8 scaled half.
                unsigned mag = x & 0x007f007fu;
                pair[i] = ((x & 0x00800080u) << 8) | (mag << 7);
                if ((mag & 127u) == 127u)
                    pair[i] |= 0x7e00u;
                if ((mag >> 16) == 127u)
                    pair[i] |= 0x7e000000u;
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int p = 0; p < 8; p += 2)
                    dot[r] = dot4_f16x4(acts[r][block][k + p], acts[r][block][k + p + 1], pair[p],
                                        pair[p + 1], dot[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
            sum[r] += (dot[r] * 256.0f * as[r * 24 + g]) * scale;
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
        partial[(blockIdx.y * 2 + r) * 60416 + n] = sum[r];
}
