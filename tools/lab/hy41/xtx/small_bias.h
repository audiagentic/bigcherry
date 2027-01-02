// Keep libgeneric's ascending K accumulation. Stage 32 adjacent columns
// of the weight matrix with four 16-byte reads per column. Each wave
// processes a row. Multiple rows per lane amortise the weight load.
using Octet = uint16_t __attribute__((ext_vector_type(8)));
template <int Rows>
__global__ __launch_bounds__(128) void small_bias(const uint16_t *a, const uint16_t *w,
                                                  const float *bias, uint16_t *out, int m, int n) {
    __shared__ Octet tile[32][5];
    int tid = threadIdx.x;
    int row = tid / 32, lane = tid % 32;
    int col = blockIdx.x * 32 + lane;
    float sum[Rows] = {};
#pragma unroll 1
    for (int k = 0; k < 1536; k += 32) {
        const uint16_t *src = w + (blockIdx.x * 32 + tid / 4) * 1536 + k + (tid % 4) * 8;
        Octet chunk = *reinterpret_cast<const Octet *>(src);
        if (k)
            __syncthreads();
        tile[tid / 4][tid % 4] = chunk;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            Octet weights = tile[lane][t];
#pragma unroll
            for (int j = 0; j < Rows; ++j) {
                int r = row + j * 4;
                const auto *p = a + (r < m ? r : 0) * 1536 + k + t * 8;
                Octet x = *reinterpret_cast<const Octet *>(p);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    sum[j] = fmaf(bf16_to_f32(x[i]), bf16_to_f32(weights[i]), sum[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
        int r = row + j * 4;
        if (r < m)
            out[r * n + col] = f32_to_bf16(__fadd_rn(sum[j], bias[col]));
    }
}
