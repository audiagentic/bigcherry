"""Host replay of the actual native gather launcher and write body, with HIP scheduling stubbed.

Set RADIANCE_TAIL_SOURCE to a source-matched Radiance tree. No device is opened.
The serial replay uses top_k=1 and one column; it proves bounds, not GPU numerics.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[3]
PACKAGE = ROOT / "engines/radiance/patches/rad0093_f2s_device_routed_test"


def test_native_gather_view_bounds(tmp_path):
    source = os.environ.get("RADIANCE_TAIL_SOURCE")
    if not source:
        pytest.skip("RADIANCE_TAIL_SOURCE required for actual native source replay")
    source = Path(source)
    compiler = shutil.which("c++")
    assert compiler
    spec = importlib.util.spec_from_file_location("tail_patch", PACKAGE / "patch.py")
    patch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patch)
    original = (source / "libr3d/r3d_moe_gather.hip").read_text()
    assert original.count(patch.GATHER_BEFORE) == 2
    fixed = original.replace(patch.GATHER_BEFORE, patch.GATHER_AFTER)
    prelude = r'''
#include <cstdint>
#include <climits>
#include <cstdlib>
#include <string>
#include <vector>
#include <cstdio>
#include <cmath>
#include "r3d_args.h"
#undef R3D_NO
#define R3D_NO(x) (x)
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(x)
#define __shared__ static
#define __syncthreads() ((void)0)
#define __expf expf
struct dim3 { unsigned x,y,z; dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
static dim3 blockIdx, threadIdx(0), gridDim;
using hipStream_t = void*;
static int launches;
static unsigned launched_rows;
static int hipGetLastError() { return 0; }
static float bf16_to_f32(uint16_t x) { return float(x); }
static uint16_t f32_to_bf16(float x) { return uint16_t(x); }
#define R3D_KLAUNCH(fn,grid,blk,stream,...) do { \
    ++launches; gridDim=(grid); launched_rows=gridDim.x; \
    for(blockIdx.x=0;blockIdx.x<gridDim.x;++blockIdx.x) fn(__VA_ARGS__); \
} while(0)
'''
    driver = r'''
static RadTensor tensor(void* data, int rows, int width, uint32_t dtype) {
    RadTensor t{}; t.data=data; t.dtype=dtype; t.rank=2;
    t.shape[0]=rows; t.shape[1]=width; t.stride[0]=width; t.stride[1]=1; return t;
}
int main() {
    // Exact live extent sits between guards in real shared backing storage.
    for(int cycle=0;cycle<20;++cycle) for(int total : {1,2,8,16,63,64,65,66,127,128,129,2,129,1,129})
      for(int base=0;base<total;base+=64) for(bool inverse : {false,true}) {
        int rows=std::min(64,total-base);
        std::vector<uint16_t> out(258,333), weights(64,1), expert(64,1);
        std::vector<int32_t> sorted(rows,-1);
        RadTensor tensors[6]{};
        tensors[0]=tensor(expert.data(),rows,1,RAD_BF16);
        tensors[1]=tensor(weights.data(),rows,1,RAD_BF16);
        tensors[2]=tensor(sorted.data(),rows,1,RAD_I32);
        tensors[5]=tensor(out.data()+1,rows,1,RAD_BF16);
        RadParam params[3]{};
        params[0]=RAD_INT("M",64); params[1]=RAD_INT("n",1); params[2]=RAD_INT("top_k",1);
        RadArgs a{}; a.t=tensors; a.n_t=6; a.p=params; a.n_p=3;
        launches=0;
        auto run = [&]() { return inverse ? r3d_rad_moe_gather_inv(&a,nullptr) : r3d_rad_moe_gather(&a,nullptr); };
        if(run()!=0 || launches!=1 || launched_rows!=(unsigned)rows) { puts("launch extent"); return 1; }
        for(int i=0;i<(int)out.size();++i)
            if((i==0 || i>rows) && out[i]!=333) { puts("output redzone"); return 2; }
        tensors[1].shape[0]=rows-1; launches=0;
        if(run()==0 || launches) { puts("short weights"); return 3; }
        tensors[1].shape[0]=rows;
        tensors[5].shape[0]=65; launches=0;
        if(run()==0 || launches) { puts("above band"); return 4; }
      }
    puts("native gather launch and redzones PASS");
}
'''
    # Keep the offending shared kernel and both real RadArgs entrypoints intact.
    body = "\n".join(line for line in fixed.splitlines() if not line.startswith("#include"))
    for name, code, passes in [("fixed", body, True), ("band-mutant", body.replace(patch.GATHER_AFTER.strip(), patch.GATHER_BEFORE.strip()), False)]:
        cpp = tmp_path / (name + ".cpp")
        cpp.write_text(prelude + code + driver)
        binary = tmp_path / name
        built = subprocess.run([compiler, "-std=c++17", "-I"+str(source / "abi"), "-I"+str(source / "libr3d"), str(cpp), "-o", str(binary)], capture_output=True, text=True)
        assert built.returncode == 0, built.stderr
        result = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
        assert (result.returncode == 0) == passes, result.stdout + result.stderr
        if not passes:
            assert "launch extent" in result.stdout
