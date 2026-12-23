# Radiance feature review, 22 December 2026

At BigCherry `364676b4d`, recipe 2.11.0 (`127f164786e1`), the existing report covered 38 features across 20 shipped configs and seven Nano candidates. All 27 headers resolved. The inventory reported zero unresolved patch references. This was a metadata review. Performance figures below come from previous runs.

## Ranked opportunities

**Cache 1 · Qwen4 TP2 IQ4R.** [Previous allocation tests](../2026-12-14-qwen4-tp2-xtx-contexts/README.md) planned 2,097,212 KV tokens with resident experts and saw 238–239 tok/s on one short stream. That leaves the largest ready-to-test increase over 65,536 × 4. Verify the shipped shape, then 393,216 × 4 and 1,048,576 × 2 with independent cold prefixes, generation headroom and simultaneous decoding. Check resident experts, retrieval, admission, spill and decode under load at each step. Retain depth 3. Fixed 7 lost 239 to 220 tok/s. Keep IQ8R and single-card IQ4R as separate baselines.

**Cache 2 · Qwen27B.** [The long run](../2026-12-20-long-context-800k/README.md) retrieved 5/5 keys on one 737,175-token prompt. Its 933,424-token pool covered 1.14 full contexts despite eight slots. At 262,144 then 819,200, measure actual simultaneous fills and force eviction, branch reuse and warm restore at equal pool size. Compare upstream copy-all with overlap on the same host tier. [Low-pressure gains](../2026-12-09-eng18-memory/README.md) leave restore cost open. Keep pipeline and draft policy fixed. Separate BF16 from mixed KV at equal length and depth.

**Throughput 1 · Glimmer.** [GLM10](../../planning/completed/run-glimmer-tp3/GLM10.md) already measured experimental TP2 undrafted 32K prefill dropping from 21.8 to 15.6 s and TP3 drafted 32K rising from 1,760 to 2,190 tok/s. Collect the TP3 exactness control, drafted TP2 and TP2 mixed-cache results before repeating anything. Verify mixed latency with shipped splits. The alternate FFN split regressed decode. Separately check DFlash2 acceptance on real prompts given 7.11 easy versus 3.52 real tokens/step. Reuse existing verification trials.

**Throughput 2 · Flash-Next.** Start with four GPUs. Match fixed depth 3 against eligible upstream adaptive MTP at 1/6/8 streams, then vary load policy alone. Record actual draft mode and acceptance by position. [Historical helper waits](../2026-12-17-flashnext-handoff-split/README.md) warrant a current trace before changing placement. Compare i8 with BF16/I8 at four slots and identical placement first. Retain the small R9700 control. Apply wins to other layouts only after checking their admission limits and helper paths.

**Nano qualification prerequisite.** [NCK measurements](../2026-12-21-nck-frontier/README.md) include four live 262,144-token BF16 sessions on resident A. Early A/B failed numerical gates. Keep scratch arithmetic results separate from managed qualification. At 1,048,064 tokens the diagnostic saw 596.26 s BF16 versus 599.39 s BF16/I8 to first token and 46.8 versus 46.6 tok/s. Keep BF16 as reference. Require NCK13 quality and a measured capacity or speed benefit before switching. Reuse NCK14/15 prefill work and NCK19 selection. Preserve undrafted controls.

## Historical load comparison

[Gate E release 2110.11.0](../2026-11-24-gate-e-runs/README.md). Real8 is aggregate throughput for eight submitted requests. Active concurrency depends on admission. Compare changes within a row.

| Config | ~1K prefill tok/s | Real1 tok/s | Real8 tok/s | Mixed first / pause s |
|---|---:|---:|---:|---:|
| glimmer15-tp2-xtx-iq8r | 1876 | 115.7 | 286.9 | 7.45 / 1.51 |
| flashnext-4gpu | 3890 | 132.6 | 259.5 | 2.07 / 0.54 |
| qwen27b-tp3-q8 | 2695 | 155.8 | 533.1 | 3.08 / 1.37 |
| qwen4-tp2-xtx-iq8r | 5808 | 223.6 | 515.2 | 5.00 / 0.34 |

## Coverage and reproduction

Run `PYTHONPATH=tools python3 -m bigcherry --engine radiance feature-report --all --inventory --model-root "$MODEL_ROOT" --json` with the project CLI. Here 21 headers resolved in the standard root. Repeat with the six unresolved candidate YAML paths as positional arguments in place of `--all` and the NCK02 cache as model root. Replace only those rows by exact preset name. Count states from the resolved profiles.

- Pipeline is explicit on all five Qwen27B presets. The other 22 need a check of defaults, supported paths and actual dispatch. Mixed prefill has six authored entries and 21 to review.
- Host KV is auto on six, explicitly zero on 12 and unspecified on nine Flash-Next presets. Check prefix reuse and eviction costs before changing host policy. Expert host allocation is separate.
- 23 positive draft depths and four explicit zeros leave runtime selection open. Adaptive MTP has 16 review, four blocked and seven unknown entries. DFlash2 has ten review and 17 unknown. Verify the pack and effective path before tuning.
- For each leased comparison use the same build, prompts, seeds, power and topology, vary one factor and repeat the control. Attach native diagnostic snapshots and paired run receipts. Record resident KV tokens, actual concurrency, cold and restored first-token p95, decode gaps, prompt and generated tok/s, quality and fallback. Treat unknown or stale evidence as open. Keep release comparisons separate.

## Authored limits

The first seven rows are candidates. Context × slots is a pair of ceilings. Batch is the token budget, host is KV MiB and pipe is pipelined prefill. A dash means omitted.

| Preset | TP | Context × slots | Batch | KV | Host | Draft depth | Pipe |
|---|---:|---:|---:|---|---:|---|---|
| [nemochonk-r9700-1m-bf16i8](../../../engines/radiance/configs/candidates/nemochonk-r9700-1m-bf16i8.yaml) | 1 | 1048576 × 1 | 2048 | bf16_i8 | 0 | 3 | — |
| [nemochonk-r9700-1m](../../../engines/radiance/configs/candidates/nemochonk-r9700-1m.yaml) | 1 | 1048576 × 1 | 2048 | bf16 | 0 | 3 | — |
| [nemochonk-r9700-bf16head](../../../engines/radiance/configs/candidates/nemochonk-r9700-bf16head.yaml) | 1 | 262144 × 4 | 2048 | bf16 | 0 | 0 | — |
| [nemochonk-r9700](../../../engines/radiance/configs/candidates/nemochonk-r9700.yaml) | 1 | 262144 × 4 | 2048 | bf16 | 0 | 3 | — |
| [nemochonk-tp3-pair-2x1m](../../../engines/radiance/configs/candidates/nemochonk-tp3-pair-2x1m.yaml) | 3 | 1048576 × 2 | 2048 | bf16 | 0 | 0 | — |
| [nemochonk-tp3-pair](../../../engines/radiance/configs/candidates/nemochonk-tp3-pair.yaml) | 3 | 262144 × 4 | 2048 | bf16 | 0 | 0 | — |
| [nemochonk-tp3-three](../../../engines/radiance/configs/candidates/nemochonk-tp3-three.yaml) | 3 | 262144 × 4 | 2048 | bf16 | 0 | 0 | — |
| [flashnext-2xtx-combine](../../../engines/radiance/configs/flashnext-2xtx-combine.yaml) | 1 | 262144 × 8 | 2048 | i8 | — | 3 | — |
| [flashnext-2xtx-rdna2-head](../../../engines/radiance/configs/flashnext-2xtx-rdna2-head.yaml) | 1 | 262144 × 8 | 2048 | i8 | — | 3 | — |
| [flashnext-2xtx-rdna2-tail-combine](../../../engines/radiance/configs/flashnext-2xtx-rdna2-tail-combine.yaml) | 1 | 262144 × 8 | 2048 | i8 | — | 3 | — |
| [flashnext-2xtx-rdna2-tail](../../../engines/radiance/configs/flashnext-2xtx-rdna2-tail.yaml) | 1 | 262144 × 8 | 2048 | i8 | — | 3 | — |
| [flashnext-2xtx](../../../engines/radiance/configs/flashnext-2xtx.yaml) | 1 | 262144 × 8 | 2048 | i8 | — | 3 | — |
| [flashnext-4gpu-bf16i8](../../../engines/radiance/configs/flashnext-4gpu-bf16i8.yaml) | 1 | 262144 × 4 | 2048 | bf16_i8 | — | 3 | — |
| [flashnext-4gpu](../../../engines/radiance/configs/flashnext-4gpu.yaml) | 1 | 262144 × 8 | 2048 | i8 | — | 3 | — |
| [flashnext-r9700](../../../engines/radiance/configs/flashnext-r9700.yaml) | 1 | 8192 × 1 | 64 | i8 | 0 | 3 | — |
| [flashnext-tp2xtx-r9700](../../../engines/radiance/configs/flashnext-tp2xtx-r9700.yaml) | 2 | 65536 × 6 | 2048 | i8 | — | 3 | — |
| [flashnext-tp2xtx](../../../engines/radiance/configs/flashnext-tp2xtx.yaml) | 2 | 131072 × 8 | 2048 | i8 | — | 3 | — |
| [glimmer15-tp2-xtx-iq8r](../../../engines/radiance/configs/glimmer15-tp2-xtx-iq8r.yaml) | 2 | 262144 × 8 | — | i8 | auto | 7 | — |
| [glimmer15-tp3-iq8r](../../../engines/radiance/configs/glimmer15-tp3-iq8r.yaml) | 3 | 262144 × 8 | — | i8 | auto | 7 | — |
| [qwen27b-2xtx](../../../engines/radiance/configs/qwen27b-2xtx.yaml) | 2 | 8192 × 6 | 4096 | bf16_i8 | auto | 3 | on |
| [qwen27b-tp3-long-q8-bf16](../../../engines/radiance/configs/qwen27b-tp3-long-q8-bf16.yaml) | 3 | 262144 × 8 | 2048 | bf16 | 0 | 3 | on |
| [qwen27b-tp3-long-q8](../../../engines/radiance/configs/qwen27b-tp3-long-q8.yaml) | 3 | 819200 × 8 | 2048 | bf16_i8 | auto | 7 short from 2 | on |
| [qwen27b-tp3-q8-capacity](../../../engines/radiance/configs/qwen27b-tp3-q8-capacity.yaml) | 3 | 262144 × 8 | 2048 | bf16_i8 | auto | 3 | on |
| [qwen27b-tp3-q8](../../../engines/radiance/configs/qwen27b-tp3-q8.yaml) | 3 | 8192 × 8 | 4096 | bf16_i8 | auto | 7 short from 2 | on |
| [qwen4-r9700-iq4r](../../../engines/radiance/configs/qwen4-r9700-iq4r.yaml) | 1 | 393216 × 4 | — | i8 | 0 | 7 adaptive | — |
| [qwen4-tp2-xtx-iq4r](../../../engines/radiance/configs/qwen4-tp2-xtx-iq4r.yaml) | 2 | 65536 × 4 | — | i8 | 0 | 3 | — |
| [qwen4-tp2-xtx-iq8r](../../../engines/radiance/configs/qwen4-tp2-xtx-iq8r.yaml) | 2 | 262144 × 4 | — | i8 | 0 | 3 | — |
