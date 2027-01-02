# Hy4.1 draft head and expert transfer trials

Lab only. These files do not change the composed engine, default plugins or
production layouts. See the [timing record](../../../../docs/evidence/2027-01-02-eng39-splits/kernels/README.md)
for the observed differences and limitations.

Build with the [parent lab](../README.md)'s composed Radiance source tree
under the build lease. Use a new, private output directory.

```sh
bash "$lab/xtx/build.sh" "$src" "$out"
```

The build inserts two narrow launches behind the original input checks.
It keeps the engine's block geometry, scale and output format checks and
the original kernels as fallbacks. No model rewrite is needed. The
two-row draft head reads 128 consecutive bytes with eight adjacent
lanes, then transposes in shared memory. Each output lane decodes the
weight once for both proposal rows. Scaling by a power of two keeps
the FP8 mantissas intact. Restore the factor before applying the two
block scales. Keep floating point contraction off, as in libr3d.

The Engram kernel follows the serving reference's ascending summation
order. It processes 32 output columns together and uses a padded shared
tile for the weights. The faster matrix-instruction prototype gave
different BF16 results and is excluded from this build.

Run the comparison under exclusive build and GPU leases with the test
devices visible. It checks the paired plugin against the parent runtime
on each visible gfx1100 device. The tested layout selects libgeneric for
the Engram bias and libr3d for FP8 vocabulary projection. Require a result on each intended device
and zero differing or non-finite outputs. Stop on any GPU fault.

```sh
"$out/check" "$home/kernels/libr3d.so" "$home/kernels/libgeneric_gfx11.so" \
    "$out/both/libhyfast_gfx11.so"
```

In an isolated copy only, choose **one** plugin from the output.
Use `head/libhyfast_gfx11.so` for just the paired vocabulary projection
or `both/libhyfast_gfx11.so` for the compact BF16 biased GEMM too.
Copy it into the private runtime's kernels directory and add
`libhyfast_gfx11` before `libr3d` in the lab YAML kernel list.
Confirm the rank receipts and the `HY01 paired draft` message on both
projection ranks. For the second variant also require the
`HY01 compact bias` messages. Plugin discovery alone proves neither.

To test the independent expert path, apply `pipeline.patch` with
`git apply -p1` inside a **scratch copy** of the parent lab. Build
`libhyfour.so` and `fourth_check` there with the parent rebuild flags.
Run `fourth_check` separately from each tensor rank with the devices
ordered as in the lab and the same expert partition. Only after all
pass, substitute that library in the isolated runtime. Look for three
`HY01 pipelined prompt` messages. Two nonblocking streams alternate
256-route chunks on the expert device. Each owns one scratch buffer.
Both must finish before the producer reads the results. This changes
prompt activation and result transfers only. It leaves decode prequeue,
weight placement and tensor-rank prefetch policy untouched.
