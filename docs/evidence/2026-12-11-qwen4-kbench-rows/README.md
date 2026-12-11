# Qwen4 hot rows on gfx1100: libr3d-bc (ours) against stock libr3d, kbench (2026-12-11)

`rad-kbench -m <qwen4 iq8r df2 .rad> --timing-only --max-cases 1 --bench-flush default`, one 7900 XTX (gfx1100, card 0),
bc-radiance 2090.3.0 libraries, stock power. Ours = the engine's kernel list (`libbciqr:libr3d-bc:libgeneric...:libr3moe:libref`),
stock = `libbciqr:libr3d:libgeneric_gfx11:libr3moe:libref`. Device us per call, cold weights; ours was run twice (noise column
in `rows.csv`: 0 to 0.8%, hc_enter/hc_write up to 3%). `run.sh` is the command. Kernel timing only, not engine results.
All rows with M <= 16 and both sides in `rows.csv`.

| row (decode M = 1 to 4) | ours us | stock us | ratio | note |
|---|---:|---:|---:|---|
| hc_read inject=1 (n2048 hc4 lr256 e4m3), the engine's 80 sites | 24.1 / 24.3 / 25.2 | 17.7 / 19.0 / 22.2 | 1.36 / 1.28 / 1.14 | ours slower; M=8 1.03 |
| hc_read inject=0 (`hc_read_e4m3_general_bc`), 2 sites | 37.8 / 42.8 / 49.0 | 15.1 / 15.8 / 18.8 | 2.5 to 2.7 | M=8: 112.5 vs 21.9 us (5.1x) |
| hc_write_read inject=1 (`hc_write_read_e4m3_bc`) | 40.7 / 46.5 / 51.8 | 18.1 / 19.6 / 22.6 | 2.3 | M=8 4.7x; 4 sites, not on the shipped decode path hot list |
| hc_enter / hc_write | 2.5 / 2.9 | 2.45 / 2.9 | 1.0 | equal |
| gemm_nt_q N=2048 K=6144 | 21.9 to 22.6 | 18.5 to 19.1 | 1.17 to 1.18 (M<=4) | ours slower; 10 sites |
| gemm_nt_q N=256 K=2048 / N=512 K=2048 | 4.6 / 4.8 | 4.0-4.4 / 4.6-5.0 | 1.05 to 1.15 | launch-floor bound (2.4 us floor) |
| gemm_nt_q N=2048 K=10240 | 28.1 | 65.3 | 0.43 | ours faster |
| gemm_nt_q other shapes (N 1024 to 12288) | | | 0.86 to 1.00 | ours equal or faster; M>=8 0.7 to 0.9 |
| logits_gemm (n_vocab 248320) | 584 to 634 | 584 to 630 | 1.00 | equal |
| moe_gemm_q i8a8h (N=1024 K=2048 parts=2 / N=2048 K=512), n_expert=256 | M1 59.6 / 19.4; M4 282 / 72 | no row | missing | libr3d has no row for the IQ8R expert tables |

Engine weight of each row (same arm, 2090.3.0 `--profile-ops`, ms of op time per profiled step, 22.3 ms): moe_gemm_q 6.1 (80 sites,
76 us), hc_read inject=1 3.8 (80 sites, 48 us in the engine against 24 us here), ar_gather_hc_write + ar_hc_write 3.1,
gemm_nt_q N=6144 K=2048 0.93, N=2048 K=2048 0.56, N=512 K=2048 0.46, hc_read inject=0 about 0.08.

Headroom, with the stated assumptions:
- hc_read inject=1: matching the stock row (about 5 us at M=3 or 4, 7 us at M=1 or 2) is 0.4 to 0.5 ms of the 3.8 profiled ms, about 2% of the
  step. The engine pays 48 us a call against 24 us here, so the gap to the kernel row (launch gaps, contention) is larger than the gap to stock.
- hc_read inject=0 and hc_write_read: 2.5x to 5x slower than stock, but only 2 and 4 sites (0.08 ms), under 0.5% of the step.
- gemm_nt_q N=2048 K=6144: 3.4 us a call at M<=4 times 10 sites: 0.03 ms. Negligible.
- moe_gemm_q: no stock row to compare. Touched-bytes estimate (top_k=8 experts per token, gate+up parts, int8, 8 x 2 x 1024 x 2048 at M=1):
  about 560 GB/s at M=1 and 480 GB/s at M=4 if routing is spread, against 700 GB/s read ceiling measured on this card (cold, 256 MiB
  rotation): 70 to 80% of the ceiling, so at most 1.3x to 1.5x from tile choice on the 6.1 ms category (about 1.5 to 2 ms profiled),
  an upper bound that depends on the routing spread and on what `parts` means in the byte count.

## Follow-up: what not to chase

- **moe_gemm_i8a8_bc tile sweep: not done, on purpose.** The decode kernel is upstream's fixed instantiation
  `moe_gemm_q_kernel<MT=1, NTL=4, WGM=1, WGN=4, ...>` (16 rows x 64 columns, 4 waves). Its one alternative, two K blocks a pass
  (FK 256), is static-asserted off for the int8 plane (it needs the fold to sum scale groups, W4 2 to 5 only), so no knob exists
  for i8a8; any other tile is a new instantiation in upstream `r4d_moe.hip` (an engine patch on a hot file, whole-unit rebuild per
  variant). Bound from the rows above: dense `gemm_nt_q` N=12288 reaches 760 GB/s, the cold ceiling on this card. The moe row,
  counting top_k x M distinct experts (random routing assumed) x 2 x 1024 x 2048 bytes, reaches about 563 GB/s at M=1 (74%), 450 at
  M=4 (59%), 610 at M=8 (81%), 700 at M=16 (92%). A decode step verifies up to 8 tokens, so M=8 is the relevant band: at most
  1.2x of 6.1 profiled ms, under 1 ms profiled and about 0.6 ms of the 13.4 ms real step (under 5%), and only if a tile change
  reached the ceiling; upstream's tuning notes measured the 16- and 64-row and 128-column variants as slower. It fails the
  "beats ours on every M band" bar in expectation.
- **hc_read 48 us in the engine against 24 us here is the chain wait, not the kernel.** The engine launches `hc_read_e4m3` in its
  chained form (`chain 2`): the packet processor's barrier bit is dropped and the kernel itself waits, in `r4d_chain_wait`, for
  the queue's completion counter to reach the work in front of it (`r4d_chain.h`). `--profile-ops` times the event pair around
  the launch, so the chained row's time includes the wait for the preceding collective or the helper's reply; `rad-kbench` calls
  the plain form, which never waits. The ops' time sum in the profile (23.7 ms) exceeds the profiled step (22.3 ms) for the same
  reason. The gap is therefore time the step spends waiting on its predecessor, already counted there, and not a launch-chain
  or operand cost of hc_read. Nothing to tune in the row; the only hc_read headroom is the 5 to 7 us against stock above.
