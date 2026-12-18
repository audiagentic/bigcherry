# RUM26: W4NL64 helper lanes on the engine's expert block

Status: N1 to N3 delivered; N4 measured 2026-12-17 and closed: the private W4 small lane stays (see "Result"). Plan item: RUM26. Files are under `engines/radiance/components/moe-remote/`.

## Now

W4NL64 lanes take the helper's own branch of `enqueue_lane`: activation prepare, route count, prefix and scatter (`moe_lane_front.h`), table select, `moe_gemm_q` (the owned W4 rows, small-row GEMV included), the lane gated quant (`moe_lane_quant.h`), then inverse and reduce (`moe_lane_reduce.h`). IQ8R, IQR and IQ2 lanes run the engine's `MoeQ` through `NativeHelperExecutor`. The GEMM rows are the same on both paths, so moving W4 changes no expert kernel: it changes what runs around them and how it is queued.

## What stands between W4 and the native block

1. **Input.** The executor feeds BF16 rows or the int8 pair. W4 reads the rotated E4M3 pair the engine publishes (`hr.q`, `hr.s`, `hr_in`), a third input kind.
2. **Pre-queue.** The private W4 small lanes are pre-queued. The native pre-queue serves IQ8R helpers with power save and refuses forced moves and a placement policy (`component.toml`, `runtime/prequeue`); the executor also stages the E4M3 pair, so W4 qualifies once its lanes are native. Flash-Next runs three helpers with combine. A native W4 small lane without the pre-queue is launched per request; its cost is unmeasured and is expected to be a decode regression.
3. **Link traffic and combine chunks.** A large native lane moves only the rows its routes name, in (the private sparse copy) and out (`lane_native_rows`, which publishes combine chunks as it writes). Copying every row had slowed a 28k-token first token from 7.54 s (main) to 9.02 s; with routed rows only it is 7.65 s (Flash-Next, four cards, one run each).
4. **Sum order.** Whether the block's gather reproduces `lane_reduce_tokens` bit for bit is unverified. If it does not, the cutover needs the output-quality comparison.

## Slices

| Slice | Change | Proof | Card window |
| --- | --- | --- | --- |
| N1 | The executor takes the rotated E4M3 pair; `MoeQ` declares the helper's W4NL64 program | declare test against the built libraries: every band has a row, and the `moe_gemm_q` rows are the ones the helper selects (gfx1201, gfx1100; gfx1030 if libr2d-bc loads without a card) | none |
| N2 | Measure native against private lanes on captured requests (`r3_moe_worker --compare`), on a branch that is not merged | output difference and µs per request at M = 1, 4, 8 and a large lane, per helper card | one helper card at a time, no production stop beyond the lease |
| N3 | Native pre-queue for what Flash-Next runs: the W4 pair, several helpers, combine, per generation tables | the pre-queue contract test; greedy tokens equal | yes, with N4 |
| N4 | Cutover and deletion: `moe_lane_front.h`, `moe_lane_reduce.h`, `moe_lane_quant.h`, the W4 branch of `enqueue_lane`, `lane_select_tables`, `select_w4_rows`, their settings (with `records-migrate`) | Flash-Next old and new alternating in one session, decode and prefill; Gate E | yes |
| N5 | One input path for native lanes: the host-side id and weight assembly in `enqueue_native` goes, the pre-queue's device scatter serves every lane size (IQ8R, IQ2 too) | Qwen4 IQ8R and IQ2 old and new alternating | yes |

N2 decides N3 and N4: if a native lane is slower than the private one and N3 cannot close it, the private kernels stay with that measurement as the recorded reason. Scatter, reduce, front and quant have no separate slice: the block's own ops replace them in N4 or they stay for the reason N2 finds.

Not in these slices: weight plane choice and staging (no public loader API, recorded in the plan item), the rad0012 pins (per-instance options on the owned rows, can ride N4's window) and rad0102 (stays; it exits when upstream owns a claim API).

## Rule learned from the small-row delivery

The helper selects its W4 row once, at its row capacity. A row the helper selects must admit that capacity and choose its form inside `launch` (2090.28.2 regressed decode this way; #3067).

## Result (2026-12-17)

N4 ran on cards and is closed: the native W4 lanes are 0.8 ms a step (3.5%) slower than main with equal fixes, +6 us a request on every helper card, with equal quality (KL identical to main's own floor). The measurement, the cause (two extra ordered dispatches per small request, inside Radiance's `MoeQ` block and its output copy) and the numbers are in the RUM26 plan item. The private W4 front, reduce and quant kernels stay until then, as the N2 rule says.

Launch counts were matched (scatter in the front kernel, counts as the core's routing table; no Radiance patch) and the slowest helper's GPU time equals the private lane's, yet the native build stays 0.6 ms a step (2.8%) slower, in engine wait and round trip, cause not found. The numbers are in the RUM26 plan item; the branch `node/rum26-n4-w4-native` holds the work.
