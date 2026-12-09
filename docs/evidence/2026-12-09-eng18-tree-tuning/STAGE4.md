# ENG18 stage 4 — matched three-card remeasurement

Four **equal-recipe, unprofiled** runs on the same installed read-only release, with independent `agent-lease --wait` acquisition per arm. Each had four single requests at seeds 17–20 (128 requested output tokens), eight concurrent requests at seeds 100–107 (96 requested output tokens), an independent 43,752-token archive prefill, and a 26,007-token long-prompt continuation. The first long prompt ended immediately (one EOS token). The second produced variable lengths (not a valid paired same-output decode rate), so the 43,752-token result supports **prefill only**, not 262K-session decode. Power policy, rank kernel lists, model weights, TP3 ownership, tuning pin and every other knob matched; only speculative depth and tree KV format differ. Engine per-step timing below is **unprofiled**. The user output single-stream medians follow the server-provided `predicted_per_second` field, as in stage 1. Eight-stream throughput is aggregate engine `decode_tokens_total / engine_step_seconds_decode_total`.

| Arm | KV | 1 stream median tok/s | 1 stream median step ms | 8 stream tok/s | 8 stream ms/step | 43,752-token cold prefill tok/s | 1stream ID parity vs production | 8stream parity vs production |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| n3 production | `bf16_i8` | 153.247 | 19.405 | 630.288 | 37.068 | 2371.758 | 4/4 | 8/8 |
| n7 chain (default short policy) | `bf16_i8` | 188.740 | 21.660 | 390.453 | 77.917 | 2367.361 | 4/4 | 6/8 |
| n7 chain, `draft-short-from=2` | `bf16_i8` | 189.389 | 21.532 | 659.521 | 37.319 | 2401.390 | 4/4 | 6/8 |
| n13 tree | `bf16` | 187.920 | 25.691 | 615.385 | 38.311 | 2370.989 | 2/4 | 6/8 |
| n15 tree | `bf16` | 175.885 | 27.250 | 616.717 | 39.118 | 2372.295 | 3/4 | 6/8 |

Source: [final_comparison.json](final_comparison.json); underlying JSON contains per-seed request rates, per-phase counters, real output hashes, long-prompt TTFT and completed eight-stream counters, without local machine paths.

**The 8-stream policies are different.** The n13 engine announces at startup: `from 2 decoding sequences on, 'dflash2' runs its short block of 4 row(s), a tree of 3 node(s) over it`. Therefore the apparent collapse of its 13-node acceptance benefit at eight streams is **expected**. Its eight-stream acceptance is ~16.42 target-accepted draft tokens per engine step, versus n3's ~16.21 (across eight streams). The default n7 chain does **not** shorten at that load and instead runs ~77.9 ms/step. The known settings-only `draft-short-from=2` variant is the appropriate fair n7 comparison, which stage 1 already measured twice at ~625.5 and ~626.9 aggregate tok/s, versus ~393 in the full n7 chain; it retains the 7-token chain at one stream. See stage-1 evidence for those independent sessions.

**Matched n7-short2 qualification.** Revalidation completed under its own waited lease on the same release: `draft-short-from=2` gives **189.389 tok/s** at one stream, **659.521 tok/s** at eight streams and **37.319 ms/step** at eight streams, with 4/4 single-stream and 6/8 eight-stream output ID parity versus n3. It retains the full seven-token chain at one stream and uses the short four-row drafter once two or more streams are decoding. It is an opt-in, settings-only candidate; do not promote to production without stable cross-seed output parity and ABBA under real long-context sessions.

**Operational shutdown gate (failed for n7-short2).** All requested completions, per-request hashes, stats deltas and the eight-stream load were collected. However, after the engine child exited, `bc-serve stop` returned nonzero when its strict VRAM-release check timed out after 60 seconds: residual device use was **32,768 bytes on each gfx1100 rank** and **28,672 bytes on gfx1201** above the measured baseline. The n7-short2 receipt has `owner_rc=1` and `stop_rc=1` although it was marked `status=completed` by the benchmark script; every other matched baseline and tuning arm had both exit codes zero. The small residual does not alter the recorded decode counters, but it **fails the operational acceptance gate**. Investigate and recheck clean release under an exclusive lease before using n7-short2 outside an experiment; no managed or production config was changed.

**Output parity is a promotion gate, not an assumed property.** At identical BF16/I8, the n7 one-stream outputs match n3 4/4. n13 and n15 require BF16 KV and differ from the production cache format, so their cross-format parity failures do not isolate tree acceptance correctness. Even same-format repeats have limited greedy output drift (one of four for repeated n13 BF16), and concurrency hashes are not all identical; until a controlled same-format top-logprob/IDs comparison passes, no tree row or new tuning should replace production.

**BF16/I8 tree-attention row investment decision:** Not yet. A 13-node tree must beat a **tuned n7 chain using the production KV** before mixed-KV tree-attention on all three GPUs is worth a new implementation. The current 13-node BF16 result (187.9 single-stream tok/s) does *not* beat n7 BF16/I8 (188.7), the 15-node tree loses, and the verified n7-short2 setting is approximately 7.2% faster than the tree at eight streams without requiring new kernel code. In a best-case, if n13's 25.69 ms step were reduced to the n7 chain's 21.66 ms while accepted work stayed equal, its ~187.9 tok/s would scale by roughly 19% to approximately 223 tok/s on these prompts. **That is conditional headroom, not a measured speedup.** The incremental cost sits in the uncalibrated gfx1100 GDN tree verification and synchronization, not the `dflash_tree` selector. The attention row itself is under 1 ms/step in the synchronized per-op profile; BF16/I8 support alone cannot plausibly remove the GDN bottleneck. Revisit this decision only after a measured, correct gfx1100 GDN tree replacement or another upstream row significantly closes that step-time gap.

Reproduce the settings-only experiment without touching production (write the YAML to a scratch path, not to the shipped config):

```sh
python3 tools/lab/radiance/arm_yaml.py \
  --base engines/radiance/configs/qwen27b-tp3-long-q8.yaml \
  --out n7-short2-lab.yaml \
  --set models.qwen27b.num-speculative-tokens=7 \
  --set models.qwen27b.draft-short-from=2
```

The generated arm was source-diff checked: exactly those two leaves changed, with KV format, ownership, rank order, power profile and existing collective tune pin intact. Launch only inside the standard short GPU lease using an allowed test port.

Next stage: add checked GDN tree M=8/13/15/16 operand fixtures and make the gfx1100 `rad-kbench` launch-floor calibration measurable; test every candidate at the real per-rank geometry and KV, then implement an opt-in managed `libr3d-bc` row only if the per-row benchmarks and serving parity demonstrate a reproducible gain. Recheck 262K long agent turns and ABBA mixed-load behavior before enabling any production change.
