# GLM11 gated IQ8R comparison

Use the same lane for the engine and both plugins. Keep cards hidden for the build and row lookup.
With a build lease, use an output directory on an executable filesystem.

```sh
python3 link.py "$BUILD" "$OUT"
A="$BUILD/radiance_home/kernels/libr3d-bc.so"
B="$BUILD/experimental_home/kernels/libr3d-exp.so"
"$OUT/bench" "$A" "$B" --rows
```

Only the card team runs the comparison with a leased, visible XTX. Use the full lease on the first
run. Save the build ID, plugin digests and device settings with the log.

```sh
timeout 900 "$OUT/bench" "$A" "$B" --run > "$OUT/gated.log"
```

Check the final PASS. The byte comparison covers both chain settings, three activation modes,
zero and nonzero products, all combinations of optional output and padding, and the narrow
workgroup packing thresholds. It checks the codes, shared scales and unrotated BF16 output.
A mismatch stops before timing. At 65 rows and above both implementations issue an ordinary kernel
even when chaining is requested.

Timing compares the two row launches at 5,120, 7,424 and 9,984 columns in four ABBA rounds.
Discard the first round. Compare the medians of the six samples per arm separately at each size
and chain setting. Decide on the served SiLU width of 9,984 at 1, 8, 16, 32, 64, 128, 256, 512, 1,024 and 2,048 rows. Retain the production row on a repeatable loss. The row lookup and microbenchmark
do not establish selection in a served model. Require a live start with issuance evidence before promotion.
