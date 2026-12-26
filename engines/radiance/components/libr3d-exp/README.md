# Experimental RX 7900 XTX kernels

## Summary

Isolates 22 experimental RX 7900 XTX kernel rows, including DeepSeek, GGML and wide IQ8R projections.

## Outcome

Not shipped. The component test checks row membership and descriptors; no production layout depends on this library.

## Detail

The build stages this plugin in `experimental_home/kernels`. Release packaging excludes it.
Use it only in a test home ahead of `libr3d-bc`. No production layout depends on it.

The 17 DeepSeek and GGML rows come from the upstream descriptor tables.
The wide IQ8R multi-projection row supplies the experimental rad0109 caller.
GLM11 adds a native gfx1100 gated IQ8R quantiser. It rounds the product to BF16 before rotating each half of the group and computing one scale for both. The production row remains in place.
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
