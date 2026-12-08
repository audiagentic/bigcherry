# RCS29 S13: libr3d-bc's collective rows on mixed-card ranks

## Failure
With libr3d-bc in place of libr3, `qwen27b-tp3-q8` (two gfx1100 ranks, one gfx1201 rank on libr4d) stopped at engine start:
`[r4d] all-reduce group timed out at 1 of 3 ranks`, then `kernel 'ar_gather_3rank_host' (libr4d) failed to initialise`.

- A traced declare showed the gfx1201 rank creating an 8192-element all-reduce instance that the gfx1100 ranks never created; a
  breakpoint on `Registry::init_instance` showed two inits per size ladder on the gfx1100 ranks, three on the gfx1201 rank.
- The 8192 band bound comes only from libr4d's `ar_twoshot_8rank_exact[_host]` rows; libr3 carried them, libr3d-bc did not.
- Separately, `bc_rank_collectives_agree` compares kernel names across ranks, and libr3d-bc's carried `_bc`.

## After the fix
Build: radiance lane from `main` with #2466 and this change. Control: shipped lists and libr3. Candidate: libr3 absent from the
kernels directory, `libr3` -> `libr3d-bc` in the list and in the gfx1100 helper entry of `archs.yaml`. Power profile `stock`.
Order: control, candidate, candidate, control, one lease per arm. Texts: 5 short greedy prompts, an image prompt, 3 long
prefills, 2 x 600-token decodes (hashes), then 8 concurrent streams.

| Configuration | Texts, 4 arms | Long prefill TTFT s, control / candidate | Decode ms per token, control / candidate | 8 streams tok/s, control / candidate |
|---|---|---|---|---|
| qwen27b-tp3-q8 (6184-token prompts) | identical | 2.28-2.43 / 2.19-2.40 | 7.94-8.57 / 7.95-8.57 | 699-708 / 703-705 |
| flashnext-tp2xtx, helpers started (30057) | identical | 18.2-19.0 / 18.2-18.9 | 10.17-10.24 (a2 10.08-10.15) / 10.06-10.13 | 302-308 / 309 |
| qwen27b-2xtx (6184) | identical | 2.33-2.41 / 2.13-2.20 | 9.34-10.39 / 9.31-10.36 | 483-508 / 518 |

(Decode ranges span the two different prompts.) The first control arm of flashnext-tp2xtx also had two slow first prompts
(2.2 s and 4.4 s against 1.0 s in the other three arms), a cold cache.

- tp3 declare against the control: 582 bands each, no errors, no device band without a kernel.
- tp3 serve: each rank 779 collective bands; the rendezvous shared by `libr3d-bc.so` and `libr4d.so`; `libr3.so` not mapped.
- The two `ar_hc_write` rows (collective 1, as libr3 answers) served in flashnext-tp2xtx.
