"""Insert the Hy4.1 lab launches after the composed engine's operand checks."""

import sys
from pathlib import Path


def insert(text, anchor, code):
    if text.count(anchor) != 1:
        raise ValueError("unexpected Radiance source at " + anchor)
    return text.replace(anchor, code + "\n" + anchor)


def generate(src):
    b = (src / "libgeneric/gen_gemm_bf16_nt_bias.hip").read_text()
    b = insert(b, 'extern "C" int gen_rad_gemm_bf16_nt_bias(', '#include "small_bias.h"')
    b = insert(
        b,
        "    const int rc = GEN_EMIT(",
        """
    if (M>=1 && M<=16 && K==1536 && (N==3072 || N==12288) && !R && !act &&
        B && B->dtype==RAD_F32 && !(gen_addr(W)%16) && !(gen_addr(A)%16) &&
        lda==K && ldc==N) {
        static thread_local bool seen=false;
        if (!seen) { seen=true; fprintf(stderr,"HY01 compact bias M=%lld N=%lld\\n",M,N); }
        auto run = [&](auto fn) {
            return GEN_EMIT(stream, fn, dim3((unsigned)N/32), dim3(128), 0,
                (const uint16_t*)A->data, (const uint16_t*)W->data,
                (const float*)B->data, (uint16_t*)Y->data, (int)M, (int)N);
        };
        const int status = M<=4 ? run(small_bias<1>) :
                           M<=8 ? run(small_bias<2>) : run(small_bias<4>);
        if (status!=RAD_OK) return status;
        return hipGetLastError()==hipSuccess ? RAD_OK : GEN_NO(RAD_E_DEVICE);
    }""",
    )
    Path("bias.hip").write_text(b)
    h = (src / "libr3d/r3d_gemm_fp8a16_nt_m1.hip").read_text()
    h = insert(h, 'extern "C" int r3d_rad_gemm_nt_q_fp8(', '#include "head_pair.h"')
    # This isolated row has no tuning table. Keep the stock auto split.
    if h.count("r3d_cfg_gemm(a, &c);") != 1:
        raise ValueError("expected one FP8 tuning site")
    h = h.replace("r3d_cfg_gemm(a, &c);", "c={};")
    h = insert(
        h,
        "    const int e = r3d_gemm_nt_q_fp8_ex(",
        """
        if (M==2 && N==60416 && K==3072 && pb1==128 && group==128 && sk==8 &&
            a8 && bs16 && a_ld==K && y_ld==N && !(r3d_addr(B)%16)) {
            static thread_local bool seen=false;
            if (!seen) { seen=true; fprintf(stderr,"HY01 paired draft M=2 N=60416\\n"); }
            head_pair<<<dim3(944,8),64,0,(hipStream_t)s>>>((const uint8_t*)A->data,
                (const float*)AS->data,(const uint8_t*)B->data,(const uint16_t*)BS->data,
                (float*)a->scratch,3072);
            if (hipGetLastError()!=hipSuccess) return RAD_E_DEVICE;
            gemm_q_reduce<<<472,256,0,(hipStream_t)s>>>((const float*)a->scratch,
                (uint16_t*)Y->data,2,60416,60416,8);
            return hipGetLastError()==hipSuccess ? RAD_OK : RAD_E_DEVICE;
        }""",
    )
    Path("head.hip").write_text(h)


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
