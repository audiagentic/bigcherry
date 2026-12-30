# HY01 mixed three-card trial

HY01 owns this temporary experiment. Can two RX 7900 XTX cards and a Radeon
PRO R9700 serve Hy4.1-Flash with a million INT8 KV positions and RAM-resident
Engram tables? This is a development runtime for one model and one client.
Keep it out of release bundles. Retire it when the supported lane implements
the split, table format and admission policy, or when HY01 rejects the trial.

## What changes

* The source for all 14 rows in build.py is Radiance 2.14.0
  (9de96b5faed138c869a36611e8f269d229454c4c, Apache-2.0, libr4d).
  The experiment compiles those rows for gfx1100 with BigCherry's
  bc_gfx11_compat.h. The sparse kernel uses the gfx11 scalar wait and a
  single buffer to prevent reuse before reads finish. The R9700 uses its
  existing gfx1201 rows. The RX 6900 XT lacks the required WMMA path.
* tp3.patch assigns 8/8/16 sparse heads and 16/16/32 sliding heads,
  equal FFN widths and explicit weight spans. The layout disables peer
  access and drafting. The base rad0056 fix preserves declared latent
  INT8 row widths. cache_fixture.patch supplies meaningful mixed-format
  cache rows to the kernel checker for one sequence.
* fp8.patch specializes the gfx11 tiled GEMM for the separate device
  code and scale tensors in this model. It removes host probes of device
  pointers. Do not use this library with general packed-plane inputs.
* surplus.patch gives each rank its own residual weight budget after KV.
  host_pool.patch limits preferred pinned memory using the measured spill.
  Both apply only to the isolated trial runtime. Keep the host reserve,
  leave host KV off and check admission on every start.
* engram.cpp changes only the four BF16 Engram tables to E4M3 with one
  BF16 scale per 96-element row. This is lossy. Check quality against the
  original before any promotion. Other tensors keep their offsets.
  No model data is included here.

## Reproduce

Use Linux, ROCm 7.2.4, GCC 14, CMake, Ninja, OpenMP, OpenSSL development
headers, Python 3 and the lane's FFmpeg environment. Set ROCM_PATH and point PKG_CONFIG_PATH at FFmpeg 6 lib/pkgconfig. Use
a build lease. Supply an **already composed** BigCherry 2.14.0 serving-core
source with this revision of rad0056, the build's runtime-prefix SDK,
a local 2140.7.1 reference runtime directory and a new absolute output path
under artifacts/lab. Use a private output directory outside the checkout.
The script copies its inputs and rebuilds the affected targets. Never apply
the patches directly in shared source, model or installed runtime trees.

```sh
lab=tools/lab/hy41
bash "$lab/rebuild.sh" "$composed" "$sdk" "$bundle" "$out"
echo "7db1eebb741c359efbb2ff22c81bca34143941892a07241c76453d5767db570d  $model" | sha256sum -c - &&
  OMP_NUM_THREADS=6 "$out/engram" "$model" "$out/hy41-ram.rad"
```

Use the original Eniga Hy4.1-Flash INT4 container. The converter checks the
pinned directory hash, opens a new output exclusively and commits its header
last. Allow 201 GiB logical space, about 143 GiB on a sparse filesystem.
On failure start again with a new output name. Preserve the original file.

In a GPU lease, serve with `bash "$out/serve.sh"`. Check that the log shows
the expected three ranks and RAM placement. The endpoint is loopback only,
port 18441. From another shell run `python3 "$out/retrieve.py"` after the
settings summary. It prints the response and fails on wrong or warm retrieval.
Use a fresh server for each size. Stop with SIGTERM and confirm session.json
reports stopped and no errors. Work products stay in the output directory.
Reverting consists of stopping this runtime and selecting the stock bundle.

To repeat the gfx1100 reference check on one leased XTX, run the trial's
engine/bin/rad-kbench with the following arguments.

```sh
"$out/engine/bin/rad-kbench" -m "$out/hy41-ram.rad" --home "$out/dev/radiance_home" \
  --kernels libhy41_gfx11:libr3d-bc:libr3d:libgeneric_gfx11:libexchange_gfx11:libref \
  --mm-max-patches 0 --max-ctx 512 --max-tok 8 --max-cases 1 --kv-cache-dtype i8 \
  --op ihc_ --op gate_mul --op engram_ --op mla_ --op attn_kv_sink --op idx_score --op idx_pool_gated
```

The [hardware record](../../../docs/evidence/2026-12-30-hy41-tp3/README.md)
distinguishes allocated capacity from measured retrieval length.

For a numerical spot check, sample.cpp reads the original and converted
payloads independently at the expected offsets. It fails on incomplete
reads, nonfinite values and zero reference energy. Use the same source tree
and pass the original followed by the converted file.

```sh
c++ -std=c++20 -O2 -I"$composed/abi" "$lab/sample.cpp" -o "$out/sample"
"$out/sample" "$model" "$out/hy41-ram.rad"
```
