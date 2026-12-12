# RUM32 D3: libr3d-bc rows a recorded DeepSeek replay reaches (2026-12-13)

One rad-kbench replay of the recorded ds41-all fixture over libr3d-bc and libref on a gfx1100 with --coverage-write (`libr3d-bc-rows-reached.txt`, 18 rows).
The replay exits 1 on a known mismatch: `stream_gate_add_bf16_bc` (n 5120, hc 4, M 1) against libref, rel 0.43 (tol 6e-3). It is not new; the row stays listed as reached.

The fixture exercises 18 of libr3d-bc's DeepSeek rows (attention sink, index candidates/score/topk, rope rows, ggml qk256/qk32 gemv and embed/logits, mhc mix,
moe gather/scatter, router topk, softmax pool, stream gate, token map, entry store, gemm_bf16_nt_m16). The other DeepSeek-era rows (ggml-native, further mhc forms)
are not reached by this fixture; whether a served DeepSeek graph reaches them waits on a shipped DeepSeek config export (D3-0 note).
