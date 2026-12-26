# Experimental RX 7900 XTX kernels

## Summary

Isolates experimental RX 7900 XTX kernel rows, including DeepSeek, GGML and wide IQ8R projections.

## Outcome

Not shipped. The component test checks row membership and descriptors; no production layout depends on this library.

## Detail

The build stages this plugin in `experimental_home/kernels`. Release packaging excludes it.
Use it only in a test home ahead of `libr3d-bc`. No production layout depends on it.

The 17 DeepSeek and GGML rows come from the upstream descriptor tables.
The wide IQ8R multi-projection row supplies the experimental rad0109 caller.

The native IQ8R product reads one scale per 256 values. The two-tile row covers
17–32 input rows and can chain with its producer. Every wave must reach the
completion signal, including waves that only contribute partial sums. The
33–64 row uses three or four tiles and runs unchained. Both launchers keep
the existing weight layout and delegate unsupported strides and alignments
to the int8 GEMM unit.
Three RSC46 rows read the packed 16/8 cache at head size 256, page size 4 and GQA12: prefill, decode and gated
decode, built from upstream's XTX templates by `kernel-shared/packed`. Their two KV stores are in `libr3d-bc`, which a
layout that selects them must also list. Only the candidate `flashnext-tp2xtx-bf16i8` selects them. On a card
(26 December 2026) they match their references and are slower than 8/8 when serving, so they stay experimental.

Both XTX plugins build the same K-parallel templates. Only this plugin registers
the wide multi-projection launcher. The existing gfx11 compatibility headers
are restricted to the transferred units.

List each row in `rows.toml` with its active plan or a reason to hold it.
The component test checks the embedded plugin name, exact row membership
and the original row descriptors in `row_answers.json`. When promoting a
row, move its source and descriptor to the production plugin and remove its
entry here.
