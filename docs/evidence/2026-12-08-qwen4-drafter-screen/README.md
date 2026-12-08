# Qwen4 IQ8R drafting and short-row screens — 2026-12-08

## Scope and provenance

These are isolated experimental serving screens, not a released-runtime acceptance gate. They use the same historical private whole-expert engine and R9700 helper, two 7900 XTX engine ranks, no peer-to-peer, and 336 helper-owned experts. The default owned kernel plugin was built against upstream Radiance `63965a4e`; historical runtime receipts were checked against an independent copy rather than modifying a shared runtime. Tests used an exclusive GPU lease, fresh runtime/cache/work directories, one 459-token prompt and 512 generated tokens. Except for the DN ABBA experiment, each reported arm is a single screen. Engine throughput is pure decode, with zero mixed steps; wall throughput includes prefill. Results and quality gates are in `summary.json` (original summary hashes recorded). Do not infer broad workload or production equivalence from these tests.

## Drafter comparisons

| Configuration | Engine tok/s | Accepted / proposed | Acceptance | ms/step |
|---|---:|---:|---:|---:|
| DFlash2 depth 3 | 200.214 | 317 / 579 | 54.75% | 13.1983 |
| Original MTP depth 3 | 167.142 | 296 / 639 | 46.32% | 14.2972 |
| Updated MTP depth 1 | 169.379 | 238 / 271 | 87.82% | 11.0889 |
| Updated MTP depth 2 | 192.438 | 301 / 416 | 72.36% | 12.7164 |
| Updated MTP depth 3 | 196.268 | 326 / 549 | 59.38% | 14.1716 |
| Updated MTP depth 4 | 196.694 | 342 / 668 | 51.20% | 15.4957 |
| DFlash2 INT8 head depth 3 | 198.492 | 317 / 579 | 54.75% | 13.3128 |

The updated MTP checkpoint revision is `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`; original revision `849378c8db0d4537b7c6731738147378729d8920`. The 31 changed checkpoint tensors are all MTP tensors. CPU conversion reused the target trunk: 21,608 non-drafter weights, 42,434 planes and 57,511,669,754 bytes compared exactly; the original and updated MTP also have byte-identical derived draft heads. Updated MTP adds 541 drafter entries (1,013,532,160 stored bytes); do not mistake the complete container size for MTP size. Updated MTP d3 gains 17.43% over original d3 but remains slower than DFlash2. D1 failed the quality gate (357/512 token prefix and max common top-logprob difference 1.14694); d2 passed with max common top-logprob delta below 8.59e-6; d3/d4 and original d3 matched exactly.

The INT8 DFlash2 head was converted from pinned RadixArk/Qwen4-35B-A3B-Dflash2 revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`. Original recipe extracted from the existing container; only `dflash.draft_head.weight` changed from U2/F16/U8 group 128 to symmetric I8/F16 group 128. Independent verification of 21,684 unchanged weights, 42,541 planes and 58,049,100,282 bytes, and matching drafter metadata. Head size 139,059,200 -> 516,505,600 bytes. Selected INT8 vocabulary GEMM confirmed in graph; exact output IDs and top-20 log probabilities. Equal accepted counts do not prove identical candidate sets. No improvement on this workload; retain U2.

## Conditional acceptance: DFlash2 depth 3 vs 7

Fresh measurement: d3 200.229 tok/s, d7 199.715 tok/s. All 512 output IDs and top-20 log probabilities matched exactly. Existing Prometheus counters were captured from the same before/after responses as the throughput calculation. An earlier independent snapshot accidentally included a startup decode step; it was rejected by the reconciliation gate, not treated as a model failure.

| Position | d3 reached | d3 accepted | d7 reached | d7 accepted |
|---:|---:|---:|---:|---:|
| 1 | 193 | 147 | 165 | 130 |
| 2 | 147 | 97 | 130 | 85 |
| 3 | 97 | 73 | 85 | 61 |
| 4 | — | — | 61 | 36 |
| 5 | — | — | 36 | 20 |
| 6 | — | — | 20 | 8 |
| 7 | — | — | 8 | 5 |

All counts reconcile: d3 317 accepted of 579 proposals, d7 345 of 1,155. At d7, 505 proposals reached verification, 160 were rejected, and 650 never reached verification because a preceding token failed. First-three conditional rates are similar, but sampled anchor contexts differ across depths. No matched-context candidate trace or proof of absence of a drafter bug. Depth 7 does not improve throughput in this screen. Previously measured four-stream wall throughput also regressed at d7; historical multi-stream quality differences remain a confounder.

## Owned short-row IQ8R DN candidate

Private default-off candidate for sorted M1–4, parts=1, E128, N2048, K512, group=128. Full build and 29 layout/shape checks passed; 125 original row descriptors unchanged; 8/8 synthetic native/candidate GPU comparisons exact with guard/tail checks. ABBA changed only the plugin; 40 intended rank-zero DN bands changed winner, larger M remained native, quality and other winners unchanged. A1/B1/B2/A2 engine rates 200.280/200.501/200.570/200.079 tok/s. Mean +0.178%, wall +0.159%; no promotion, insufficient performance effect. The candidate is not registered in the shipped component. No current full managed runtime performance claim.

## Disposition and next gates

- Whole-expert ownership and native device-owned weight tables already landed as opt-in capabilities in #2453 and #2454 respectively. The full current managed worker/engine integration and activation remain to qualify; do not infer readiness from the private runtime.
- Keep DFlash2 depth 3 and the U2 head as the experimental baseline; retain MTP control and updated variant for later work. No new serving defaults, model publication or deployment in this evidence change.
- Before tree speculation, audit Qwen4's architecture-specific declaration, hybrid state and convolution rollback, KV/HC commit, remote expert ownership, and target verification. Existing common DFlash2 tree selector and engine tree infrastructure are useful prerequisites, not proof of Qwen4 compatibility.
- For drafter improvement, trace candidate recall and selected tokens on identical starting contexts. Use held-out workloads before promoting a trained or wider-selector variant.
- Preserve existing power-of-two depth paths. Non-power-of-two blocks require kernel admission/indexing and engine validation; they were not tested here.
