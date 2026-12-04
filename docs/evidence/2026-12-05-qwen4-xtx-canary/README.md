# Qwen4 TP2 XTX text canary

**WORKING: both shipped targets reached running, answered three coherent temperature-0 prompts, and stopped cleanly.**

Fresh base `28db53527` (2041.19.4). Reused the diagnostic experiment-composed bundle: the diff from diagnostic base `47afa74b6` contains only evidence/planning/event changes. Composition is the pinned Radiance 2.4.1 ABI47 plus `qwen4-converter-bridge`, source slice `9e120be73d03408da0dc79da9167e165`, build plan `3f4b61aa33ac177477ad34d52331399f`, effective build `1363b971675bde6f830fb439989aa7ec`, runtime bundle `36de0760426f46c6bb9149afb984959b`. Engine SHA-256 `d52bb9569a8673cbfd8f76745c7d6939dc9ba9521c212a06a03dd241701a1b46`. Candidate checkpoint revision `849378c8db0d4537b7c6731738147378729d8920`.

Used bundle-native `bc-serve explain` then `serve` with explicit `--configs experiments/radiance/RSC35-qwen4-qualification`, matching `--native-config`, candidate model root, experiment engine binary and runtime home. Only the XTX pair was leased, with a 90-minute TTL for each run. No production files changed, no page-cache workaround, no helper cards.

Original YAMLs unchanged: context4096, seq1, batch64, expert_tiered, exact TP2, P2P off, libr3/libref. Both offline explains exited 0. Native measured planning automatically retried host-pool20480 as 33975 MiB (+13495 MiB host reservation); no hand-picked fit constant or context reduction. No admission refusal remained.

| Target | Seconds to running | Peak sampled family RSS (B) | Peak VRAM each card (B) | Admitted KV tokens | KV MiB/rank |
|---|---:|---:|---:|---:|---:|
| `2xtx.yaml` | 46.658 | 96,229,613,568 | 18,553,954,304 | 4156 | 73.98 |
| `2xtx-mtp-i8.yaml` | 40.488 | 96,293,019,648 | 19,113,664,512 | 4164 | 86.97 |

RSS includes mapped/shared model pages and may count shared pages repeatedly. Peaks are samples during owner polling and after requests, not guaranteed instantaneous maxima. Both stop and owner exits were 0; leases were free afterward.

Requests used chat completions, temperature0, max_tokens96. The Paris answers hit the token cap; the other answers finished normally.

## 2xtx

- Prompt: "The capital of France is"
  Answer: "Paris.\n\nIt's France's capital and largest city, located in the north-central part of the country along the Seine River. It has served as the capital for most of French history (with a brief exception during WWII, when Vichy France administered"
  Finish: `length`.
- Prompt: "If Ana has 3 apples and gives 1 away, how many remain? Answer briefly."
  Answer: "Ana has 2 apples left."
  Finish: `stop`.
- Prompt: "Write one sentence about why plants need sunlight."
  Answer: "Plants need sunlight because it powers photosynthesis, the process that converts light energy, water, and carbon dioxide into the sugars they use for growth and energy."
  Finish: `stop`.

## 2xtx-mtp-i8

- Prompt: "The capital of France is"
  Answer: "Paris.\n\nIt's France's capital and largest city, sitting in the north-central part of the country along the Seine River. It's also the country's political, cultural, and economic center, home to landmarks like the Eiffel Tower, the Louvre,"
  Finish: `length`.
- Prompt: "If Ana has 3 apples and gives 1 away, how many remain? Answer briefly."
  Answer: "2 apples."
  Finish: `stop`.
- Prompt: "Write one sentence about why plants need sunlight."
  Answer: "Plants need sunlight because it powers photosynthesis, the process that converts light energy, water, and carbon dioxide into the sugars they use for growth and energy."
  Finish: `stop`.

MTP engine log confirms three serial draft passes per step, native i8 KV, and selected `attn_decode_h256_gqa8_bs4_i8`, `attn_prefill_h256_gqa8_bs4_i8` and `kv_store_i8` rows. Response timings expose accepted/proposed counts: France56/126 (44.44%), apples4/15 (26.67%), sunlight27/60 (45.00%); aggregate87/201 (43.28%). Photosynthesis content matches exactly between runs. France and apples differ literally but agree in meaning. This is no token-parity claim: both KV precision and speculation changed. No same-checkpoint BF16 reference, long-context, helper or production qualification was performed.

Code added/removed: **0/0**. Evidence/authoritative records are the only additions. Raw commands, results, status, measurement attempts and engine logs remain in work-root runs `qwen4-xtx-canary` and `qwen4-xtx-mtp-canary`. SHA-256 receipts:

- `qwen4-xtx-canary/run.py`: `3d3e8fb35f63b4e3f6e0593c47f6c192614c9588fe698b6236c5fe1adfe76604`.
- `qwen4-xtx-canary/explain.log`: `3ec72a3646d5299a8027b83f4a62f354109e28bcf877747ed2dbfcbf8e5c3aa8`.
- `qwen4-xtx-canary/serve.log`: `228eaa59a652860bae81d58effb1ed99843750d640b5638603180a39ef797c0c`.
- `qwen4-xtx-canary/status.json`: `71426d63fa0143ab86db18a35034b1317e45d6f84b059729d0fb3af0a46abf1a`.
- `qwen4-xtx-canary/result.json`: `1fd2b09aa93f634bd51d9f68a600ff036a627fb2a48e8bc7f2adda0a9f3c7b90`.
- `qwen4-xtx-canary/stop.log`: `f247a76b2893208aae7751dbf51f4c495efacfb6d9e743802870300f31ac45c8`.
- `qwen4-xtx-mtp-canary/run.py`: `e4af564409d973abd2acd2cc8cfd8610c43659865f23a3cceb7ca5c4e7647a96`.
- `qwen4-xtx-mtp-canary/explain.log`: `f14d6e1c0c01f84405a120ca9bd4d699c352a8ee3d957c182b2ebfe0c1f5e7d8`.
- `qwen4-xtx-mtp-canary/serve.log`: `5cb6e20a258911fcfb956e435f062df5833133b6eaf0d904cba5d03cb866f6f6`.
- `qwen4-xtx-mtp-canary/status.json`: `2094f5f449ee5e904f61345851e23136fa22b811825f6cac0d9c1ce22f6e8613`.
- `qwen4-xtx-mtp-canary/result.json`: `fd0358bafb8d95cce6b77bf43c556a513fb16f8685bd2ef0f17cb28e947cded8`.
- `qwen4-xtx-mtp-canary/stop.log`: `f247a76b2893208aae7751dbf51f4c495efacfb6d9e743802870300f31ac45c8`.
