# GLM11 local junction experiment

This standalone benchmark tests GLM15 step 7. No layout loads this library.
The input represents a completed reduction. The preceding synthetic linear
operation supplies that input during timing. The exchange is unchanged and
excluded. Both linear operations use the same IQ8R rows with default splits
in both arms. The three-card layout pins only the exchange.

The declared control on gfx1100 uses libgeneric_gfx11 for rmsnorm_bf16
and add_bf16, then libr3d-bc for rmsnorm_had_quant_iq8r_bc. On gfx1201
the first two come from libgeneric and rmsnorm_had_quant_iq8r from libr4d.
The surrounding gemm_iq8r_nt_m16_bc operations come from the matching
card overlay. The benchmark checks chain level 2 on all four rows and
requires a chaining AQL stream. The candidate uses a private launch ABI.

Use a completed HIP lane build and its matching composed source. Under the
build lease, from this folder, with cards hidden and ROCM_PATH set, run

```bash
bash build.sh "$SRC" "$OUT"
python3 link.py "$BUILD" "$OUT"
for arch in gfx1100 gfx1201; do
    "$OUT/bench" "$BUILD/radiance_home/kernels" --rows "$arch"
done
```

The link script uses the lane's Ninja commands for rad-kbench so AQL sees
the same exported HIP symbols. Only use a trusted local build. It writes
a separate executable under OUT. Use absolute paths.

Under the GPU lease run once with each card visible alone as device zero.
Set arch to the corresponding name above and use new output paths.

```bash
set -eo pipefail
"$OUT/bench" "$BUILD/radiance_home/kernels" "$OUT/junction-$arch.so" "$arch" \
    "$OUT/$arch.bin" | tee "$OUT/$arch.log"
```

Stop on a failure. Compare the complete byte dumps before interpreting times.

```bash
cmp "$OUT/gfx1100.bin" "$OUT/gfx1201.bin"
python3 report.py "$OUT/gfx1100.log" "$OUT/gfx1201.log"
```

Each device compares the separate and fused operations for 1 through 64
and 2,048 rows, including BF16 rounding ties, zero rows and groups,
output padding, and absent output. The timing checks the neighboring
linear outputs as well. Restore the initial residual before each timed
batch of 64 successive updates. Each ABBA quartet contributes one paired
saving. Take the median of three quartets. The first geometry goes from
attention to FFN and the second from FFN to attention. The smaller saving
between devices at each geometry gives a conservative screen. At 8, 32
and 64 rows compare 52 of each against 240, 420 and 630 microseconds,
respectively. One row and unchained runs are diagnostic only. Excluding the
final FFN gives 103 potential junctions. A passing screen warrants review
before engine integration. It does not establish a served gain.

The four control callbacks on each card advertise chain 2. The benchmark
requests the production chained path. In particular the current m16 GEMM
checks r4d_chain_rows_ok and can fall back to ordinary launches above 32
rows. Preserve that behavior on both sides at 64. Record the actual packet
forms when interpreting the 64-row result. Do not claim that every packet
chained just because the stream accepted chaining. The timed case uses FP32
gains and reuses the input buffer for the post-norm and BF16 output, as in
the three-rank graph. Discard the lab after the integration decision.
