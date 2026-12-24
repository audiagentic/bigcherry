# Experimental RX 6900 XT kernels

## Summary

Isolates experimental expert rows for the RX 6900 XT in a separate kernel library: four MXFP4 rows and one IQR row.

## Outcome

Not shipped. The MXFP4 helper rows work, but were slower than keeping those experts on the engine GPUs. The IQR row
(KSR12) is under test.

## Detail

The build stages this plugin in `experimental_home/kernels`. Release packaging excludes it.
Use it only in a test home ahead of `libr2d-bc` in the helper's list. No production layout depends on it.

The four rows serve NemoChonk's expert format (MXFP4 weights, group-32 E4M3 activations) on a gfx1030
remote-MoE helper. They work, but the helper was slower than running those experts on the engine cards.

`moe_gemm_iqr_bounded_bc` (KSR12, `moe_iqr_bounded.hip`) is upstream's `r2d_moe_gemm_q_iqr` with a launch grid
bounded by its rows. Upstream starts a workgroup for a part-filled segment of every expert, so a decode request of a
few rows starts thousands of empty groups that each walk the offsets of all experts. This row includes upstream's
kernel unchanged and gives it a bounded grid and a binary search for the expert of a row; the output bytes are
upstream's. Its layout hooks are libr4d's vector and threaded ones (same stored bytes), narrowed to the forms the
RDNA2 kernel is compiled for.

The shipped `archs.yaml` does not list `mxfp4_up` for gfx1030, because no shipped library serves it there.
An experiment adds `mxfp4_up` to the `formats` of its test home's copy.

List each row in `rows.toml` with its active plan or a reason to hold it. When promoting a row, move its
source to `libr2d-bc`, restore the format in `archs.yaml` and remove its entry here.
