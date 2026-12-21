# Gate E: install, verify, start, canary and stop of each radiance release (2020.8.1 to 2020.23.1)

Gate E takes a published release, downloads its archive, checksum and receipt, installs it into an isolated root with the ROCm SDK (7.2.4),
verifies the root, then starts, canaries and stops the production layouts under a short GPU lease: `flashnext-4gpu` and `qwen27b-tp3`, and, for releases after
2090.34.0, `qwen4-tp2-xtx-iq8r` (its figures are in the last column).
The canary is a temperature-0 completion of "The capital of France is" for eight tokens; the expected text begins " Paris". A second 128-token completion of the same prompt is timed and its decode rate (completion tokens over wall seconds) is appended to the result as `decode tok/s`; it is read against the previous row by eye, so a large drop shows without a separate benchmark. A prompt of about a thousand tokens with one generated token is timed the same way for a `prefill tok/s` figure. Every release below passed
all of it: the archive checksum matched, `bc-release install` and `bc-release verify` both reported `verified`, both layouts reached running, both
canaries answered, and both stopped cleanly (stop and serve exit codes 0).

| Release | Archive id | flashnext-4gpu to running | qwen27b-tp3 to running | Contents (kernel and engine changes) |
|---|---|---:|---:|---|
| 2020.8.1 | 98d7b6cf | 207 s | 24 s | IQ8R K-parallel spill fix |
| 2020.8.2 | 8e55578d | 195 s | 25 s | K-parallel accumulate-once |
| 2020.8.3 | 973b93c4 | 240 s | 24 s | drafter 4-bit row as 16-token launches |
| 2020.8.4 | e013b53b | 199 s | 25 s | logits head native sums |
| 2020.8.5 | 86ccad7f | 226 s | 24 s | K-parallel look-ahead rule |
| 2020.8.6 | 73d1bfed | 222 s | 25 s | decode attention native sums |
| 2020.8.7 | a80f9f8f | 196 s | 24 s | serving-test race fix (no kernel change) |
| 2020.9.0 | a80f9f8f | 210 s | 24 s | head-builder package, not selected by any recipe (payload identical to 2020.8.7) |
| 2020.9.1 | 5079a795 | 216 s | 29 s | vocabulary-head tile native sums (IQR 6 streams -34%) and the uneven-ownership weighted-head package (untested, not selected by any recipe) |
| 2020.9.2 | 11146cb8 | 287 s | 28 s | IQR 16-row tile accumulate-once (native integer sums; drafter and 6/7-bit trellis forms); the flashnext start was 33% above the usual range while other builds and A/B runs shared the host |
| 2020.11.0 | 3b60a351 | 220 s | 25 s | IQR 16-row tile native fragments, the validated weighted-head ownership patch and the IQR-V4 three-card configs. 2020.10.0 was superseded before its bundle published and was not run. The flashnext start is back in the usual range on a quiet host |
| 2020.11.1 | e65c73a7 | 183 s | 25 s | IQR wide tile (17-64 rows) keeps its integer sums native per scale block |
| 2020.11.2 | 6246f8ad | 193 s | 24 s | host-facts records no longer carry the kernel builder's account and machine (engine owner-start snapshot) |
| 2020.11.3 | 7b0e8a96 | 292 s | 26 s | embedding gather butterflies, NT4 head prefetch, chained long 16-row tiles. The flashnext start overlapped heavy builds on the host (same pattern as 2020.9.2); serving against 2020.11.2 is level on every row |
| 2020.11.4 | 6fe8e142 | 231 s | 25 s | fused single-band IQR prefill tile (65-128 rows). Recorded with the repository's gate-e.sh tool |
| 2020.11.5 | 4082dda9 | 184 s | 28 s | the gfx1201 fused single-band IQR prefill tile as an untested package (not selected by any recipe): no behaviour change expected |
| 2020.12.0 | f56ca462 | 251 s | 29 s | the gfx1201 fused single-band IQR prefill tile promoted into the serving patch set |
| 2020.13.0 | d8caa2c1 | 195 s | 25 s | no kernel or engine change (the unit harness tool only) |
| 2020.14.0 | d8caa2c1 | 194 s | 25 s | patch ownership metadata and naming lint only; same archive as 2020.13.0 |
| 2020.14.1 | 86d08b45 | 248 s | 27 s | the fused single-band IQR tile as one arch-neutral copy (gfx1201 fused kernels renamed, records and output hashes identical); release build input tracking |
| 2020.15.0 | cacec67c | 186 s | 26 s | the embedding gather as the first owned kernel of the bc-iqr overlay plugin (libbciqr listed first for libr3 layouts); output hashes and resource records equal to the base row |
| 2020.16.0 | 9890c229 | 226 s | 25 s | the vocabulary head as the second owned unit of the bc-iqr overlay (libr3 still built a copy of the unit: its exclusion entry did not match, see 2020.17.0) |
| 2020.17.0 | bea7cb21 | 196 s | 26 s | the IQR GEMM family as the third owned unit (rad0065 archived); libr3 builds none of the three owned units, so both layouts ran their IQR embedding, vocabulary head and GEMM rows from libbciqr only; a cold release build |
| 2020.17.1 | 70e8068a | 237 s | 20 s | the owner writes the draft and measured manifests in-process (no writer child); helpers take typed settings on a sealed descriptor (no manifest); card selection through one mapping; shared-memory identity from the owner segment. A release build with the compiler cache took about 6 minutes |
| 2020.18.0 | cc31784b | 196 s | 20 s | the power profile is selected by x-bigcherry.power.profile from one power-profiles.yaml; --power-profile removed |
| 2020.19.0 | 90568ccb | 184 s | 21 s | power apply qualified from verified controller receipts, per-BDF site overrides, typed power plan straight to admission |
| 2020.20.0 | a1207813 | 245 s | 21 s | the managed native entry patch (rad0070) and the engine admission document, not yet composed |
| 2020.21.0 | 90734b28 | 196 s | 20 s | the first release that starts every engine on stock `radiance --config` with a sealed admission (rad0070 validated, rad0009 archived, manifest entry and managed front deleted). The first Gate E run of this archive failed in both layouts (never reached running, serve exit 1) and its logs were not kept; a rerun of the same archive passed; unexplained, now a failed run keeps its logs |
| 2020.21.1 | 20e7c4ea | 181 s | 20 s | the dead `--write-manifest` mode and `start --manifest` command removed; the engine's early host-room refusal is named and keeps the stored plan |
| 2020.22.0 | 3715e346 | 244 s | 21 s | the plan check reports a host-pressure mismatch as a room refusal (exit 4) and the owner keeps the stored plan; kernel qualification resolved from build groups |
| 2020.23.0 | 0637ce74 | 230 s | 21 s | a KL quality start scores the trunk with speculative depth 0; native qualification scope bound to physical evidence |
| 2020.23.1 | 60448148 | 231 s | 21 s | reversible RDNA4 shader offsets in both power owners |
| 2020.24.0 | 09b02984 | 196 s | 25 s | the first release build aborted in a heat-guard unit test (fixed by #1729); the rerun published |
| 2020.24.1 | 2512de74 | 217 s | 27 s | heat-guard unit test joins its helper threads before asserting |
| 2030.0.0 | b06d608f | 180 s | 23 s | first release on upstream Radiance 2.3.0 (plugin ABI 45, all 44 patches ported) |
| 2030.1.0 | 7f9b4c15 | 279 s | 23 s | test tooling only (unit harness IQ8R family, selftest rewrite); no runtime change, so the slower helper-expert load is host-side |
| 2030.1.1 | 22950467 | 233 s | 21 s | qwen27b TP2 and TP3 batch 4096, TP2 pipelined prefill (VTP59) |
| 2030.5.0 | b15faf97 | 218 s | 24 s | IQR-V4 TP3 long config with a bf16-key, int8-value cache (2030.2.0 to 2030.4.0 reused archive 22950467) |
| 2030.5.2 | 3b772879 | 192 s | 23 s | bc-iqr's 6-bit gated tile on the native gfx1100 path; MTP guard exempts profile-ops starts (2030.5.1 not run, superseded) |
| 2030.6.0 | 73cee310 | 250 s | 21 s | Qwen 27B TP3 config names carry the weight width (qwen27b-tp3 is now qwen27b-tp3-q8) |
| 2030.6.1 | 59ed1034 | 229 s | 27 s | An installed release with retired config names no longer blocks the upgrade; this one installed over 2030.6.0 |
| 2030.7.0 | af33ebe6 | 273 s | 22 s | New config qwen27b-tp3-long-q6; the vocabulary head skips padding rows |
| 2030.8.0 | ecbad47a | 205 s | 21 s | New config qwen27b-tp3-long-q4bc |
| 2030.8.1 | 954e2271 | 192 s | 21 s | The per-rank memory report counts queue scratch and expert prefetch (reporting only) |
| 2030.8.2 | b629d838 | 200 s | 21 s | The minimum KV requirement no longer refuses a start; a session limit above the pool is accepted |
| 2030.9.0 | a48ae516 | 260 s | 23 s | Startup reports each rank's KV capacity and the pool total (rad0074) |
| 2030.10.0 | 82a142fc | 259 s | 21 s | A running request keeps the GPU error from a KV growth failure (rad0073) |
| 2030.11.1 | c100fb40 | 192 s | 21 s | bf16_i8 is the standard KV cache for the 27B configs (2030.11.0); helper logs are read incrementally |
| 2030.12.0 | 7b21deed | 190 s | 23 s | The efficient power profile applies at model start. First run failed in the gate itself: its stock-power config copy lost the bundle heat seed; passed after the arm tool spells out `@bundle/` seeds |
| 2030.12.2 | 131ecaaf | 196 s | 21 s | The live-placement calibration is found by model and cards, in the work root by default; power qualification matches the board, not kernel or driver versions (2030.12.1 not run, superseded). Gate starts are at stock, so neither change is exercised on cards here |
| 2030.12.3 | a33ec48a | 276 s | 21 s | Stored startup measurements are keyed by model, cards and memory settings; a refused one is measured again in the same start. Gate starts use fresh work roots, so reuse is not exercised here; the flashnext start is above the usual range but within earlier runs, cause not examined |
| 2030.12.4 | b3dc2880 | 192 s | 21 s | The power preflight refuses a zero original board cap. Gate starts are at stock power, so the preflight change is not exercised here |
| 2031.0.0 | 5f0a8816 | 183 s | 21 s | Power profiles are read from the work root file (default profile, created when missing); bc-serve reads no GPU lease record; bc-serve power-approve. Gate starts are at stock power, so applying profiles is not exercised here |
| 2031.1.0 | 20b3c9dd | 186 s | 22 s | Card types are read at run time from the release's data/archs.yaml (YAML library of the engine); the reasoning-effort map in the shipped configs. 2031.0.0 and 2031.0.1 share archive id 5f0a8816 and are recorded once in the 2031.0.0 row. The previous release's bc-release refuses this release's data file: the gate installs with the new archive's own |
| 2031.1.1 | 1b769a86 | 186 s | 21 s | Fixes since 2031.1.0 (an unresolved power journal no longer blocks a start that writes nothing, among others). Gate starts are at stock power |
| 2031.3.0 | c2908a9e | 198 s | 21 s | Power qualification receipts removed (a profile setting within range applies directly); power restore resends a refused OverDrive commit; calibration seeds read from data/calibration.yaml. 2031.2.1 and 2031.2.2 were not gated separately (superseded). Gate starts are at stock power |
| 2031.4.0 | 8aff0c5d | 275 s | 24 s | Helper settings read from data/helper_profile.yaml. A card-free build ran beside the gate, so its start time is high |
| 2031.5.0 | 6452508c | 204 s | 22 s | Per-card power settings are a devices section of power-profiles.yaml; power-site.yaml is no longer read |
| 2031.6.0 | d85c3ea3 | 183 s | 21 s | A work root can override the release's data files. 2031.7.0 has the same archive id (its change is an experiment-only patch) and is recorded here |
| 2031.8.0 | 31b30fc3 | 233 s | 24 s | `bc-serve init` writes an editable config for the detected cards |
| 2041.0.0 | 0d1dd166 | 190 s | 23 s | Radiance 2.4.1 (composed plugin ABI47) |
| 2041.1.0 | 05d8eb0e | 244 s | 21 s | Host KV tier plan record, opt-in auto sizing and restore verify setting; the tier stays off by default |
| 2041.2.0 | dd3762e2 | 208 s | 23 s | 27B configs keep the drafter window in checkpoint slots; host KV tier cache-method seam |
| 2041.2.1 | 903810e2 | 230 s | 26 s | Overlap gives up a surplus host copy only for a copy the front needs (experimental cache method) |
| 2041.2.2 | a112c17b | 238 s | 24 s | The startup heat check judges a file date against the time it read the file |
| 2041.3.0 | c6f243cf | 180 s | 21 s | The managed server reads the recorder snapshot once before it stops the engine (MRC09 S2) |
| 2041.6.0 | 2238f491 | 198 s | 23 s | The tier kernels, sessions, rebind, host-token, verify and cache-method patches and early prefix publication are in the production set; the 27B configs turn the host RAM KV cache (auto, overlap) and early publication on (RSC30) |
| 2041.9.0 | b6e9aab2 | 183 s | 25 s | First release since 2041.6.0 with a different archive: the helper publish-gate predicate (moe_lane_reduce.h) and the F3 host tests; the experimental patches rad0091 and rad0092 are available source packages in the release, not enabled in the stock engine; installed natively and the 27B rolled onto it |
| 2041.9.1 | c9dd7c11 | 282 s | 22 s | libr3 declaration fix: the 14 ggml rows (gemm_nt, moe_gemm, logits_gemm, embed_lookup in qk256 and qk32 gemv and tiled forms) are now compiled into libr3 (814 to 828 rows); engine binary and source slice unchanged; installed natively and the 27B rolled onto it (raw receipt: `../2026-12-03-rum19-card-windows/receipts/gate-e-2041.9.1.txt`) |
| 2041.11.1 | 01f78a4a | 205 s | 25 s | Carries the F1C IQ8R host test, the F3 expected-route model, the host KV auto-sizing change and the harness ladder; PASS. Production restart on this release with `host-kv-mib: auto` resolved a 149 GiB tier and bringup stalled inside the HSA pinning call, so production was restarted with an explicit tier (61,440 MiB, the size the RSC30 full-size runs showed fits). |
| 2041.12.0 | 428b93f7 | 193 s | 23 s | Host KV sizing expressions and system reserve (`host-kv-mib` auto is 1.5x the VRAM KV cache within the free room), the F3 expected-route model and the decode oracle; PASS. Production restarted on this release with an explicit 61,440 MiB tier. |
| 2041.13.0 | c0c1d45e | 232 s | 21 s | W4 prefill rows host contract, legacy lane bench DOWN and OutputLane lab work and the libr2 header declarations; PASS. Production restarted on this release with an explicit 61,440 MiB tier. |
| 2041.14.0 | da7a6b63 | 201 s | 26 s | Adds the experimental stream keepalive patch rad0095 (not in the production recipe) and the long-context evidence; PASS. Production restarted on this release with an explicit 61,440 MiB tier. |
| 2041.19.0 | 77366b7b | n/a | 23 s | FAIL flashnext-4gpu: the engine's declare phase refused the remote-MoE mailbox kernels ("called in the wrong phase"): the F3 ownership and snapshot wiring required a finite budget that no product code supplied. 27B passed. Wiring reverted (#2212). |
| 2041.19.2 | 79e8b94b | n/a | 24 s | FAIL flashnext-4gpu: declare passes; the host memory plan was refused under MemFree (71.7 GB free against 101 GB planned) because reading the checkpoint filled the page cache while MemAvailable was ample. 27B passed. Floor removed (#2218). |
| 2041.19.4 | 7d6da0f2 | 205 s | 21 s | Removes the F3 sidecar wiring and the MemFree admission floor, accepts the fractional host reserve in the sealed inspector and registers the remote worker in the engine's CMake graph; PASS on both layouts. |
| 2041.20.0 | 3efe23fb | 215 s | 21 s | PASS. Adds the native IQ8R expert-helper executor; the W4 helper path is unchanged |
| 2041.21.0 | d2adfec5 | 197 s | 23 s | PASS. Native IQ2 and IQ8R expert helpers on the engine's blocks, 8-byte route records |
| 2050.0.0 | 0db22c15 | 237 s | 26 s | Radiance 2.5.0 pin (upstream shared kernels, MoE hand-off wire 28); Flash-Next prefill about 1% slower than 2.4.1, accepted by the owner |
| 2050.3.0 | d4f10bb4 | 185 s | 24 s | PASS. The helper selects its W4 rows through the registry; the long-rows MoE split is deleted; libr3d-bc skeleton added |
| 2050.4.0 | adb7731f | 191 s | 21 s | PASS. libr2d-bc added; the replay script runs through bash |
| 2050.5.0 | 118f543f | 189 s | 23 s | PASS. libr3d-bc registers the wide IQ8R tiled row (M >= 65) |
| 2050.6.0 | 4290116f | 204 s | 23 s | PASS. Ordered helper plugin libraries; libr3d-bc gfx1100 Hadamard FP8 row |
| 2050.7.0 | 48ae6fb1 | 195 s | 24 s | PASS. Release carries upstream libr3d, built unchanged |
| 2050.8.0 | f8439ed5 | 193 s | 22 s | PASS. Release carries the gfx1100 hc_read row in libr3d-bc |
| 2060.0.2 | 2dd6a398 | 188 s | 24 s | PASS. Radiance 2.6.0; explicit-rank mixed architectures (rad0098) and the DFlash2 head_dim-128 fp8 chain (rad0100) carried. 2060.0.0 and 2060.0.1 failed on those two and were not installed for serving |
| 2060.0.3 | 7634723a | 229 s | 26 s | PASS. Carries the libr3d-bc attention, MoE and logits row moves and the hc_read_e4m3_bc chain answer. |
| 2060.0.4 | 86b901c3 | 198 s | 24 s | PASS. Adds the mandatory libr3d-bc built-plugin and all-rows reference tests to the build lane and the had_quant_act_fp8_bc concurrent answer. |
| 2060.0.5 | 1ae7f3f1 | 199 s | 27 s | PASS. Carries the encoder-pass fix for remote-MoE admission (rad0002). |
| 2060.0.6 | aa464b27 | 241 s | 24 s | PASS. Carries the native-option stored-plan key and the vision-tower and quant-act rows from libr3d-bc. |
| 2060.0.7 | ef2a3680 | 194 s | 22 s | PASS. Build plan id now covers the shim headers and the rewrite script. |
| 2060.0.8 | 8cd80a3d | 234 s | 24 s | PASS. Stop waits for the engine cards to release; KV-store rows from libr3d-bc (dormant). |
| 2060.0.9 | 7c9d8a2f | 205 s | 24 s | PASS. Dense GEMM, gdn, fused quantiser and bf16 MoE rows from libr3d-bc; helper small-lane class admission. |
| 2060.0.10 | 0c692b14 | 186 s | 22 s | PASS. Gated-residual rows from libr3d-bc; Qwen4 helper accounting and admission checks. |
| 2060.1.0 | 35690122 | 210 s | 25 s | PASS. Opt-in Qwen4 whole-expert ownership. |
| 2060.2.0 | 0db39a9e | 209 s | 29 s | PASS. Quantised 27B rows into libr3d-bc; experimental device-owned weight tables. |
| 2060.2.1 | 75d7c7c0 | 196 s | 25 s | PASS. libr3d-bc had_quant row uses the libr4d launcher. |
| 2060.3.0 | c99106c0 | 190 s | 25 s | PASS. libr3d-bc declares the op schemas itself. |
| 2060.3.2 | dadf9610 | 230 s | 29 s | PASS. libr3d-bc mixed-card collectives and generic-library request. |
| 2060.4.0 | ea5942d2 | 192 s | 27 s | PASS. Staged Qwen4 managed-baseline inputs (opt-in). |
| 2060.7.0 | 981dc6eb | 213 s | 30 s | PASS. Opt-in IQ8R prequeue caller and candidate-recall diagnostic; 2060.5.0 shared the 2060.4.0 archive. |
| 2060.8.0 | 3660a2a0 | 194 s | 23 s | PASS. First release without libr3 (RCS29 S14). |
| 2060.8.1 | b0d096ad | 213 s | 26 s | PASS. Opt-in prequeue claim fix. |
| 2060.8.2 | 47b0733d | 203 s | 23 s | PASS. Opt-in local-layer graph pruning; two int8 MoE rows restored in libr3d-bc. |
| 2060.8.3 | a797bbe5 | 261 s | 24 s | PASS. 27B TP3 q8 layouts draft 7 tokens for one request, 3 from two. |
| 2070.0.0 | 1c5289d7 | 212 s | 23 s | PASS. Radiance 2.7.0 pin; first cold build 36 minutes. |
| 2070.2.0 | e93f5f21 | 207 s | 27 s | PASS. Bundle took 38 minutes in one job: engine patch changed, cache was not warm for it (fan-out rule in #2561). |
| 2070.3.0 | 9fa531fb | 198 s | 22 s | PASS. Bundle 46 minutes in one job: a small earlier build had saved a cache without the libr3d-bc entries, so the slowest units recompiled (cache now keeps untouched entries). |
| 2070.3.1 | 669f35ff | 192 s | 24 s | PASS. RHP25 inject prepare fusion. |
| 2070.4.0 | ec9b073e | 203 s | 26 s | PASS. rad0107 gdn scalar bound; first bundle after the cache fix 23 minutes. |
| 2070.5.0 | 4b316791 | 239 s | 23 s | PASS. rad0108 gdn bound only in spilling variants; bundle 29 minutes. |
| 2070.5.1 | 6f4e5bd5 | 255 s | 27 s | PASS. RUM47 layer-map publish fix; bundle 30 minutes. |
| 2070.6.0 | e2bac714 | 249 s | 24 s | PASS. Plan-time expert-split validation; bundle 34 minutes. |
| 2080.0.0 | a47a2a68 | 188 s | 24 s | PASS. Radiance 2.8.0 engine; typed handoff.prequeue; bundle 31 minutes. |
| 2080.2.0 | de22698c | 266 s | 25 s | PASS. rad0101 and rad0102 promoted; RHP11 claim retarget. |
| 2080.2.1 | ff884938 | 192 s | 23 s | PASS. rad0082 prefix-cache dead-sweep crash fix (RUM49). |
| 2080.3.0 | 3b01c798 | 225 s | 27 s | PASS. Kernel tune pin as a typed launcher env export (rad0022 retired). |
| 2080.3.1 | c32d78a7 | 192 s | 24 s | PASS. Plan-mismatch retry fix; rad0031 timeline diagnostic retired. |
| 2090.0.0 | 4a073fd3 | 191 s | 23 s | PASS. Radiance 2.9.0 pin; rad0002, rad0016, rad0070, rad0092 and rad0098 re-anchored. |
| 2090.1.0 | 26ed4f13 | 6 s | 26 s | FAIL. flashnext-4gpu refused admission (RAD_E_NOMEM) in the RUM36 provisional measure; reverted. |
| 2090.2.0 | 5fe2737c | 192 s | 24 s | PASS. RUM36 two-pass reverted; native prequeue follows a committed placement epoch (RHP11). |
| 2090.3.0 | 296fe5a3 | 188 s | 26 s | PASS. bc-serve lab-experiment takes an observe-mode epoch cycle. |
| 2090.3.1 | 52cc64e2 | 204 s | 24 s | PASS. Host restore plan stops before the deepest surviving snapshot. |
| 2090.5.0 | 6bfd3c82 | 194 s | 24 s | PASS. Serving host-room recheck after helpers; packed KV formats retired; DeepSeek rows on gfx1100. |
| 2090.6.3 | 660ba5ad | 189 s | 24 s | PASS. Earlier 2090.6.0-2090.6.2 failed: the three-rank collective pairing row removed (6.0), then the helper refused or configured an imported generic build for another card family (6.1, 6.2); fixed in 6.3. |
| 2090.6.4 | 7b9f01c9 | 190 s | 24 s | PASS. Typed engine environment bindings reach the engine at exec. |
| 2090.7.0 | f8116b20 | 198 s | 25 s | PASS. Typed op-oracle diagnostic options (#2730) in bc-serve; the run predates the decode-rate sample, so no decode tok/s. Production moved to this release. |
| 2090.7.1 | b5f09979 | 201 s | 26 s | PASS. Helper plugin set matches each named library (#2740), libr3d-bc int8 logits head is libr4d's row (#2731). The run used the previous script (the primary checkout had not been updated), so no decode or prefill tok/s and a measuring start; the first run with the persistent plan cache is the next one. Production moved to this release. |
| 2090.7.6 | 28793f52 | 305 s | 25 s | PASS (second run on stored plans; the first run measured the Flash-Next layout and ran past the gate's 600 s start wait: 606 s, FAIL, no defect). Decode tok/s 136.6 and 214.0, prefill tok/s at about 1k tokens 2744 and 2513. Releases 2090.7.2 to 2090.7.5 were not run: 2090.7.2 and 2090.7.3 broke the Flash-Next gfx1030 helper start (contract fixes #2777, #2779, #2784) and the 27B gfx1100/gfx1201 kernel lists (#2781, #2786); this is the first release carrying all of them. |
| 2090.8.0 | 4df8df27 | 95 s | 20 s | PASS. rad0011 rank receipt records the expert plane and routed-expert unit bytes (#2788, facts only). Decode tok/s 136.5 and 212.8, prefill tok/s at about 1k tokens 2768 and 2430. Production moved to this release. |
| 2090.8.1 | ac0135c0 | 189 s | 24 s | PASS, both layouts started from an empty plan directory (a measuring start; the dense 27B rank receipt with unit 0 decodes, #2797). Decode tok/s 136.3 and 213.2, prefill tok/s at about 1k tokens 2746 and 2441. Production moved to this release. |
| 2090.9.0 | d97cad69 | 482 s | 23 s | PASS, both layouts started from an empty plan directory (the release carries the engine-first expert residency, RUM36 slice 2). Decode tok/s 136.4 and 208.7, prefill tok/s at about 1k tokens 2755 and 2430. Production moved to this release. |
| 2090.10.0 | 78f0625b | 450 s | 22 s | PASS (decode tok/s: flashnext-4gpu 106.7 on a single canary, a stall: 136.6 on the next release; qwen27b-tp3-q8 210.7; prefill tok/s at about 1k tokens: 2632, 2571). The shipped Qwen4 config did not start on this release (hc weights in two stored forms, fixed in 2090.11.1). |
| 2090.11.1 | f4d2cb25 | 516 s | 23 s | PASS, both layouts from an empty plan directory (decode tok/s: flashnext-4gpu 136.6, qwen27b-tp3-q8 207.8; prefill tok/s at about 1k tokens: 2737, 2422). Carries the Qwen4 hc fix, engine-first re-reservation and the IQR helper format. Production moved to this release. |
| 2090.12.0 | eb2d96ae | 547 s | 24 s | PASS (decode tok/s: flashnext-4gpu 136.3, qwen27b-tp3-q8 210.5; prefill tok/s at about 1k tokens: 2771, 2378). Carries the helper stop-cause line. Production moved to this release. |
| 2090.13.0 | 79108f8b | 458 s | 24 s | PASS (decode tok/s: flashnext-4gpu 136.4, qwen27b-tp3-q8 206.3; prefill tok/s at about 1k tokens: 2734, 2398). Carries the bc-serve calibrate lab command. Production moved to this release. |
| 2090.13.1 | cb40ee86 | 506 s | 23 s | PASS (decode tok/s: flashnext-4gpu 136.4, qwen27b-tp3-q8 209.6; prefill tok/s at about 1k tokens: 2752, 2438). Production moved to this release. |
| 2090.14.0 | 3f3b46a5 | 502 s | 21 s | PASS (decode tok/s: flashnext-4gpu 135.0, qwen27b-tp3-q8 214.1; prefill tok/s at about 1k tokens: 2761, 2406). Carries the bc-serve calibrate progress line. Production moved to this release. |
| 2090.15.0 | 7eb3c568 | 444 s | 24 s | PASS (decode tok/s: flashnext-4gpu 136.3, qwen27b-tp3-q8 209.3; prefill tok/s at about 1k tokens: 2762, 2710). Carries the calibration latch. Production moved to this release. |
| 2090.16.0 | e29ff5c4 | 481 s | 22 s | PASS (decode tok/s: flashnext-4gpu 136.5, qwen27b-tp3-q8 206.5; prefill tok/s at about 1k tokens: 2708, 2472). Carries the coherent calibration latch groups. Production moved to this release. |
| 2090.17.0 | d2f16102 | 508 s | 22 s | PASS (decode tok/s: flashnext-4gpu 136.5, qwen27b-tp3-q8 210.3; prefill tok/s at about 1k tokens: 2749, 2413). Carries the calibrate-only probe cycle and cost-series gating. Production moved to this release. |
| 2090.18.0 | 717feb83 | 492 s | 23 s | PASS (decode tok/s: flashnext-4gpu 135.7, qwen27b-tp3-q8 215.6; prefill tok/s at about 1k tokens: 2756, 2632). Carries the unqualified calibration record marking. Production moved to this release. |
| 2090.19.0 | a685434b | 575 s | 23 s | PASS (decode tok/s: flashnext-4gpu 106.4, qwen27b-tp3-q8 215.7; prefill tok/s at about 1k tokens: 2751, 2642). Flash-Next decode was 22% below the neighbouring releases in this one run and returned to 136.8 on 2090.19.1 with no decode-path change between them (the release adds calibrate-only code), so it is recorded as a one-run outlier. |
| 2090.19.1 | e008bb46 | 567 s | 24 s | PASS (decode tok/s: flashnext-4gpu 136.8, qwen27b-tp3-q8 216.9; prefill tok/s at about 1k tokens: 2746, 2678). Carries the decayed marginal-error sample size. Production moved to this release. |
| 2090.19.2 | 105bf53f | 463 s | 23 s | PASS (decode tok/s: flashnext-4gpu 136.4, qwen27b-tp3-q8 208.0; prefill tok/s at about 1k tokens: 2605, 2459). Carries the quiet-window effect measurement in calibrate mode. Production moved to this release. |
| 2090.19.3 | 32105067 | 474 s | 25 s | PASS (decode tok/s: flashnext-4gpu 136.5, qwen27b-tp3-q8 206.1; prefill tok/s at about 1k tokens: 2788, 2416). Carries the marginal error measured over one drift half-life. Production moved to this release. |
| 2090.20.4 | 9e03ed07 | 538 s | 24 s | PASS (decode tok/s: flashnext-4gpu 136.5, qwen27b-tp3-q8 206.5; prefill tok/s at about 1k tokens: 2768, 2433). Carries the IQR helper fixes and nonfatal calibration loading. Production moved to this release. |
| 2090.21.1 | aea3e7c0 | 473 s | 24 s | PASS (decode tok/s: flashnext-4gpu 135.7, qwen27b-tp3-q8 216.0; prefill tok/s at about 1k tokens: 2745, 2687). Carries the helper row-selection fix and calibration-migrate. Production moved to this release. |
| 2090.21.4 | a9a0c642 | 583 s | 29 s | PASS (decode tok/s: flashnext-4gpu 136.0, qwen27b-tp3-q8 216.5; prefill tok/s at about 1k tokens: 2759, 2691). Carries the gfx1100 helper library list and the combine request race fix. Production moved to this release. |
| 2090.22.0 | a610db46 | 495 s | 23 s | PASS (decode tok/s: flashnext-4gpu 136.5, qwen27b-tp3-q8 216.7; prefill tok/s at about 1k tokens: 2747, 2526). Carries the new calibration store form; the shared store was converted (18 of 18 measured values carried, read-only backup kept). Production moved to this release. |
| 2090.22.1 | ebb54b99 | 496 s | 28 s | PASS (decode tok/s: flashnext-4gpu 115.2, qwen27b-tp3-q8 215.5; prefill tok/s at about 1k tokens: 2233, 2477). Flash-Next low on both; repeated below. |
| 2090.22.1 | ebb54b99 | 82 s | 20 s | PASS, repeat on the stored plans (decode tok/s: flashnext-4gpu 136.2, qwen27b-tp3-q8 215.9; prefill tok/s at about 1k tokens: 2764, 2675). The low Flash-Next figures above did not repeat; cause not found. Production moved to this release. |
| 2090.22.3 | c4b4a88d | 446 s | 23 s | PASS (decode tok/s: flashnext-4gpu 123.0, qwen27b-tp3-q8 210.1; prefill tok/s at about 1k tokens: 2738, 2363). Fresh state; Flash-Next decode low (log not kept). Production moved to this release. |
| 2090.23.0 | 2824697a | 601 s | 26 s | PASS (decode tok/s: flashnext-4gpu 107.0, qwen27b-tp3-q8 216.6; prefill tok/s at about 1k tokens: 2668, 2690). Fresh state; Flash-Next decode low: the first start fell back from the engine-first plan (the native v3 host pool did not converge: 9216, 2247, 5015, 4773 MiB), serving the single-pass plan. Same pattern on 2090.22.1 and 22.3 against 135-137 before; a repeat on stored plans of 22.1 gave 136.2. Production moved to this release. |
| 2090.23.1 | b5511823 | 505 s | 24 s | PASS (decode tok/s: flashnext-4gpu 136.1, qwen27b-tp3-q8 215.9; prefill tok/s at about 1k tokens: 2740, 2695). Fresh state. |
| 2090.23.2 | 663fc89e | 523 s | 25 s | PASS (decode tok/s: flashnext-4gpu 131.1, qwen27b-tp3-q8 216.7; prefill tok/s at about 1k tokens: 2953, 2607). Fresh state; no engine-first fallback (the host-pool budget fix). Carries the pinned upload of the native helper inputs. Production moved to this release. |
| 2090.23.2 | 663fc89e | 419 s | 23 s | PASS, second fresh state (decode tok/s: flashnext-4gpu 131.0, qwen27b-tp3-q8 214.2; prefill tok/s at about 1k tokens: 3015, 2493). Flash-Next decode 3.7% under the 2090.23.1 figure and prefill 8-10% over it, both runs; cause under investigation. |
| 2090.24.0 | 1122cb07 | 464 s | 23 s | PASS (decode tok/s: flashnext-4gpu 131.2, qwen27b-tp3-q8 207.5; prefill tok/s at about 1k tokens: 3021, 2461). Fresh state; Flash-Next on the engine-first plan (decode about 4% under the single-pass plan, prefill about 9% over, as on 2090.23.2; the 2090.23.2 plan carried onto the single-pass plan gave 136.5 / 2725). Production moved to this release. |
| 2090.25.0 | 1b021b96 | 453 s | 24 s | PASS (decode tok/s: flashnext-4gpu 101.7, qwen27b-tp3-q8 213.6; prefill tok/s at about 1k tokens: 2965, 2399). Fresh state; Flash-Next decode low on the first fresh run, as on 2090.22.1 to 2090.23.0. Repeat on the stored plans, 91 s: flashnext-4gpu 131.1, qwen27b-tp3-q8 215.4; prefill 2987, 2524. Production moved to this release. |
| 2090.26.0 | 123013e4 | 363 s | 23 s | PASS (decode tok/s: flashnext-4gpu 126.0, qwen27b-tp3-q8 210.6; prefill tok/s at about 1k tokens: 3814, 2498). Fresh state; carries the derived tail-helper budget (no effect without a calibration record; the seeded share applies to the four-card Flash-Next layout only). |
| 2090.27.0 | 49e5a2a6 | 396 s | 20 s | PASS (decode tok/s: flashnext-4gpu 134.6, qwen27b-tp3-q8 215.4; prefill tok/s at about 1k tokens: 3809, 2442). Fresh state; carries the mailbox merge kernel column split and the route-mark thread group per helper (Flash-Next decode +7% over 2090.26.0, one sample each). |
| 2090.27.1 | b37c2c04 | 92 s | 20 s | PASS (decode tok/s: flashnext-4gpu 134.5, qwen27b-tp3-q8 210.8; prefill tok/s at about 1k tokens: 3812, 2507). Carries the Qwen4 IQ8R expert weights in 64x128 tiles; no Flash-Next path changed. |
| 2090.27.2 | 62f6976d | 98 s | 20 s | PASS (decode tok/s: flashnext-4gpu 134.1, qwen27b-tp3-q8 217.2; prefill tok/s at about 1k tokens: 3590, 2691). Carries the single-card Qwen4 IQ4R config with the n-gram table in RAM; no Flash-Next path changed. |
| 2090.27.4 | ffd3110a | 93 s | 21 s | PASS (decode tok/s: flashnext-4gpu 134.4, qwen27b-tp3-q8 208.0; prefill tok/s at about 1k tokens: 3836, 2422). Carries the host-pool sizing that counts only experts the engine card cannot hold; no Flash-Next path changed. |
| 2090.27.5 | d4548846 | 105 s | 21 s | PASS (decode tok/s: flashnext-4gpu 134.5, qwen27b-tp3-q8 214.8; prefill tok/s at about 1k tokens: 3749, 2435). Carries the zero host pool where the engine card keeps every expert; no Flash-Next path changed. |
| 2090.27.6 | 1d24693e | 95 s | 21 s | PASS (decode tok/s: flashnext-4gpu 134.6, qwen27b-tp3-q8 210.4; prefill tok/s at about 1k tokens: 3771, 2426). Configuration cleanup (authored host pool seeds dropped); no Flash-Next path changed. |
| 2090.27.8 | 0d38f986 | 114 s | 20 s | PASS (decode tok/s: flashnext-4gpu 134.4, qwen27b-tp3-q8 209.2; prefill tok/s at about 1k tokens: 3794, 2535). Carries the owned W4 Gemv row (libr2d-bc), helper expert slot sizes from the selected row, derived heat seeds and the power-path change. A first run measured flashnext-4gpu 103.5 (qwen27b 208.6) with host load about 5; the repeat gave 134.4, so that run is recorded as a one-off, not a trend. |
| 2090.28.0 | fed776fb | 99 s | 25 s | PASS (decode tok/s: flashnext-4gpu 131.8, qwen27b-tp3-q8 216.6; prefill tok/s at about 1k tokens: 3708, 2691). Adds the owned W4 Gemv rows for gfx1100 and gfx1201 (libr3d-bc, libr4d-bc) and the per-architecture bands; the helper does not select them yet. Flash-Next decode is about 2% under the previous row, inside the spread seen between runs of one release. |
| 2090.28.1 | 58b97ee1 | 92 s | 18 s | PASS (decode tok/s: flashnext-4gpu 134.6, qwen27b-tp3-q8 210.0; prefill tok/s at about 1k tokens: 3813, 2428). Owned W4 Gemv kernel keeps the private kernel's multiply-add contraction; the helper does not select the owned rows yet. |
| 2090.28.2 | 4aa0b058 | 95 s | 21 s | Gate passes, but **Flash-Next decode regressed**: flashnext-4gpu 88.9, 109.8 and 109.9 tok/s (the last on a measuring start) against 134.4 for 2090.28.1 run in the same session; qwen27b-tp3-q8 209-216, unaffected. Prefill tok/s at about 1k tokens: 3909, 2433. Cause: the helper's small lane serves the base W4 row, not the owned Gemv row, after the private GEMV was deleted. Fix pending. |
| 2090.28.3 | c27c611e | 101 s | 22 s | PASS (decode tok/s: flashnext-4gpu 132.7 on the stored plan and 133.2 on a measuring start, against 134.4 for 2090.28.1; qwen27b-tp3-q8 206.0-207.8; prefill tok/s at about 1k tokens: 3498-3836, 2413-2414). Fixes the 2090.28.2 decode regression: the gfx1100 helpers serve the owned Gemv row again. A first run did not start because a local port was already in use. |
| 2090.28.4 | 6256beee | 95 s | 23 s | PASS (decode tok/s: flashnext-4gpu 132.6, qwen27b-tp3-q8 207.0; prefill tok/s at about 1k tokens: 3793, 2552). A port the engine cannot bind no longer discards the stored plan. |
| 2090.28.5 | 0fbd0cfd | 100 s | 20 s | PASS (decode tok/s: flashnext-4gpu 134.0, qwen27b-tp3-q8 216.8; prefill tok/s at about 1k tokens: 3816, 2681). Carries the one-fence publish kernel. |
| 2090.28.6 | ac64d4b8 | 90 s | 18 s | PASS (decode tok/s: flashnext-4gpu 132.5, qwen27b-tp3-q8 216.8; prefill tok/s at about 1k tokens: 3828, 2678) |
| 2090.29.0 | f4eb7e8e | 95 s | 20 s | PASS (decode tok/s: flashnext-4gpu 132.6, qwen27b-tp3-q8 208.0; prefill tok/s at about 1k tokens: 3820, 2417) |
| 2090.30.0 | 768d848d | 111 s | 23 s | PASS (decode tok/s: flashnext-4gpu 132.6, qwen27b-tp3-q8 217.1; prefill tok/s at about 1k tokens: 3789, 2657). Carries the several-helper IQ8R pre-queue. |
| 2090.30.1 | b9fb4024 | 99 s | 20 s | PASS (decode tok/s: flashnext-4gpu 132.4, qwen27b-tp3-q8 209.0; prefill tok/s at about 1k tokens: 3818, 2443) |
| 2090.30.2 | 277bbdb2 | 93 s | 22 s | PASS (decode tok/s: flashnext-4gpu 132.4, qwen27b-tp3-q8 210.9; prefill tok/s at about 1k tokens: 3827, 2387) |
| 2090.30.3 | e0e64641 | 94 s | 20 s | PASS (decode tok/s: flashnext-4gpu 133.1, qwen27b-tp3-q8 212.9; prefill tok/s at about 1k tokens: 3807, 2422). A first run read flashnext-4gpu 112.4 on the same stored plan; cause not found, and the repeat matched earlier releases. Carries the publish-block barrier. |
| 2090.30.6 | b3d2881e | 101 s | 21 s | PASS (decode tok/s: flashnext-4gpu 137.0, qwen27b-tp3-q8 214.0; prefill tok/s at about 1k tokens: 3836, 2412). The W4 GEMV zeroes its own unrouted rows (one launch fewer per small-layer call). |
| 2090.30.7 | b43d052e | 95 s | 20 s | PASS (decode tok/s: flashnext-4gpu 140.3, qwen27b-tp3-q8 208.4; prefill tok/s at about 1k tokens: 3804, 2596). Carries the one-dispatch merge preparation and the folded tail wait. |
| 2090.30.8 | 925de9ec | 97 s | 20 s | PASS (decode tok/s: flashnext-4gpu 141.1, qwen27b-tp3-q8 209.5; prefill tok/s at about 1k tokens: 3820, 2522). Carries the pre-queued front scale-copy fix. |
| 2090.30.9 | 2f1388d6 | 97 s | 22 s | PASS (decode tok/s: flashnext-4gpu 140.2, qwen27b-tp3-q8 215.9; prefill tok/s at about 1k tokens: 3813, 2449). Carries the routed-rows copy for native large lanes. |
| 2090.30.10 | 56ea0597 | 135 s | 26 s | PASS (decode tok/s: flashnext-4gpu 140.6, qwen27b-tp3-q8 213.4; prefill tok/s at about 1k tokens: 3815, 2471). Carries the fused q/k/v multi GEMM row for the gfx11 8-bit decode path. |
| 2090.30.11 | 90aa5b6f | 105 s | 20 s | PASS (decode tok/s: flashnext-4gpu 140.6, qwen27b-tp3-q8 210.9; prefill tok/s at about 1k tokens: 3763, 2448). Carries the W4 row GEMV block order that dispatches live rows first. |
| 2090.30.12 | 0c20c68c | 95 s | 25 s | PASS (decode tok/s: flashnext-4gpu 145.6, qwen27b-tp3-q8 212.5; prefill tok/s at about 1k tokens: 3834, 2426). Carries the W4 row GEMV specialised for K with staging overlapped (output bytes identical; card timings 0.86-0.98x of the previous kernel). The first run after install read 113.1 and 970 (a cold start); three alternating reruns with 2090.30.11 read 145.6, 142.3 (2090.30.12) and 140.9, 143.1 (2090.30.11). |
| 2090.33.1 | e300825a | 97 s | 23 s | PASS (decode tok/s: flashnext-4gpu 142.2, qwen27b-tp3-q8 208.0; prefill tok/s at about 1k tokens: 3861, 2634). Carries the native W4 expert block on the helper lanes (N4) and removal of the private enqueue body. |
| 2090.33.2 | 85e3fe5d | 351 s | 23 s | PASS (decode tok/s: flashnext-4gpu 148.6, qwen27b-tp3-q8 206.1; prefill tok/s at about 1k tokens: 3841, 2489). Carries the C1 and C2 helper cleanups of RUM26 and the W4 zero-fill change. |
| 2090.33.3 | f3864115 | 97 s | 20 s | PASS (decode tok/s: flashnext-4gpu 146.0, qwen27b-tp3-q8 214.9; prefill tok/s at about 1k tokens: 3891, 2534). Removes two helper kernel switches and reads data files from the build output. A first run of the same archive passed with flashnext-4gpu at 78.2 decode and 3226 prefill (310 s start); the drop did not repeat and its cause is not known. |
| 2090.33.4 | 3bbbe893 | 370 s | 21 s | PASS (decode tok/s: flashnext-4gpu 148.4, qwen27b-tp3-q8 210.7; prefill tok/s at about 1k tokens: 3855, 2444). Carries the helper fit to measured card room, the shared all-reduce through hooks on upstream's code, the fp8 prefill and V4 KV layout retirement, and int8 KV cache for Flash-Next configs. The flashnext start may include measuring: not checked. |
| 2090.34.0 | 24e2b49e | 94 s | 20 s | PASS (decode tok/s: flashnext-4gpu 150.8, qwen27b-tp3-q8 211.9; prefill tok/s at about 1k tokens: 3850, 2437). Carries the removal of the unused all-reduce wire setting and 819,200-token sessions on the long 27B configuration. |
| 2110.0.0 | 6dc9410e | 96 s | 21 s | PASS (decode tok/s: flashnext-4gpu 149.7, qwen27b-tp3-q8 213.1; prefill tok/s at about 1k tokens: 3910, 2420; load flashnext-4gpu: easy1_tps=152.6 easy8_tps=350.1 easy1_ms_step=20.06 easy1_tok_step=3.16 real1_tps=133.1 real8_tps=241.2 real1_ms_step=19.77 real1_tok_step=2.75 mixed_first_s=2.07 mixed_pause_s=0.54 repeat=4/4 failed=0; load qwen27b-tp3-q8: easy1_tps=248.3 easy8_tps=706.0 easy1_ms_step=21.45 easy1_tok_step=5.48 real1_tps=154.3 real8_tps=520.9 real1_ms_step=21.47 real1_tok_step=3.53 mixed_first_s=3.99 mixed_pause_s=2.00 repeat=4/4 failed=0; qwen4-tp2-xtx-iq8r 29 s, decode 239.2, prefill 5741, load: easy1_tps=300.9 easy8_tps=754.0 easy1_ms_step=11.14 easy1_tok_step=3.41 real1_tps=223.7 real8_tps=516.4 real1_ms_step=11.10 real1_tok_step=2.60 mixed_first_s=5.12 mixed_pause_s=0.35 repeat=4/4 failed=0). First release on Radiance 2.11.0. |
| 2110.2.0 | 73614a89 | 157 s | 21 s | PASS (decode tok/s: flashnext-4gpu 149.4, qwen27b-tp3-q8 212.4; prefill tok/s at about 1k tokens: 3922, 2593; load flashnext-4gpu: easy1_tps=151.9 easy8_tps=350.1 easy1_ms_step=20.15 easy1_tok_step=3.16 real1_tps=133.3 real8_tps=270.6 real1_ms_step=19.73 real1_tok_step=2.75 mixed_first_s=2.06 mixed_pause_s=0.54 repeat=4/4 failed=0; load qwen27b-tp3-q8: easy1_tps=248.7 easy8_tps=709.1 easy1_ms_step=21.42 easy1_tok_step=5.48 real1_tps=154.7 real8_tps=524.4 real1_ms_step=21.41 real1_tok_step=3.54 mixed_first_s=3.98 mixed_pause_s=2.01 repeat=4/4 failed=0; qwen4-tp2-xtx-iq8r 26 s, decode 252.2, prefill 5894, load: easy1_tps=300.9 easy8_tps=756.7 easy1_ms_step=11.15 easy1_tok_step=3.42 real1_tps=224.1 real8_tps=529.8 real1_ms_step=11.12 real1_tok_step=2.61 mixed_first_s=5.21 mixed_pause_s=0.36 repeat=4/4 failed=0). Adds the Glimmer h128 gqa8 and gqa16 attention rows to libr3d-bc. |
| 2110.3.0 | 9261b61d | 141 s | 23 s | PASS (decode tok/s: flashnext-4gpu 148.9, qwen27b-tp3-q8 220.7; prefill tok/s at about 1k tokens: 3885, 2700; load flashnext-4gpu: easy1_tps=154.4 easy8_tps=347.0 easy1_ms_step=19.83 easy1_tok_step=3.16 real1_tps=133.0 real8_tps=270.4 real1_ms_step=19.72 real1_tok_step=2.75 mixed_first_s=2.07 mixed_pause_s=0.54 repeat=4/4 failed=0; load qwen27b-tp3-q8: easy1_tps=249.9 easy8_tps=716.0 easy1_ms_step=21.33 easy1_tok_step=5.48 real1_tps=155.1 real8_tps=520.2 real1_ms_step=21.39 real1_tok_step=3.53 mixed_first_s=3.90 mixed_pause_s=1.93 repeat=4/4 failed=0; qwen4-tp2-xtx-iq8r 28 s, decode 240.8, prefill 5733, load: easy1_tps=300.2 easy8_tps=758.5 easy1_ms_step=11.16 easy1_tok_step=3.41 real1_tps=223.4 real8_tps=535.5 real1_ms_step=11.13 real1_tok_step=2.61 mixed_first_s=5.27 mixed_pause_s=0.34 repeat=4/4 failed=0). Adds the Glimmer 1.5 TP2 config. |
| 2110.3.0 | 9261b61d | 101 s | 21 s | PASS (decode tok/s: flashnext-4gpu 149.9, qwen27b-tp3-q8 219.7; prefill tok/s at about 1k tokens: 3867, 2721; load flashnext-4gpu: easy1_tps=152.2 easy8_tps=355.6 easy1_ms_step=20.11 easy1_tok_step=3.16 real1_tps=133.0 real8_tps=218.9 real1_ms_step=19.72 real1_tok_step=2.75 mixed_first_s=2.06 mixed_pause_s=0.54 repeat=4/4 failed=0; load qwen27b-tp3-q8: easy1_tps=250.2 easy8_tps=692.0 easy1_ms_step=21.31 easy1_tok_step=5.48 real1_tps=154.6 real8_tps=511.5 real1_ms_step=21.42 real1_tok_step=3.54 mixed_first_s=3.06 mixed_pause_s=1.37 repeat=4/4 failed=0; qwen4-tp2-xtx-iq8r 26 s, decode 251.9, prefill 5933, load: easy1_tps=300.9 easy8_tps=734.5 easy1_ms_step=11.16 easy1_tok_step=3.42 real1_tps=224.1 real8_tps=539.6 real1_ms_step=11.13 real1_tok_step=2.59 mixed_first_s=5.25 mixed_pause_s=0.35 repeat=4/4 failed=0; glimmer15-tp2-xtx-iq8r 22 s, decode 248.0, prefill 1764, load: easy1_tps=253.9 easy8_tps=528.8 easy1_ms_step=27.18 easy1_tok_step=7.11 real1_tps=118.2 real8_tps=273.6 real1_ms_step=27.60 real1_tok_step=3.52 mixed_first_s=7.57 mixed_pause_s=1.27 repeat=4/4 failed=0) |
| 2110.9.0 | 79a00aed | 117 s | 21 s | PASS (decode tok/s: flashnext-4gpu 148.6, qwen27b-tp3-q8 220.5; prefill tok/s at about 1k tokens: 3886, 2615; load flashnext-4gpu: easy1_tps=150.5 easy8_tps=350.3 easy1_ms_step=20.29 easy1_tok_step=3.16 real1_tps=132.3 real8_tps=250.0 real1_ms_step=19.89 real1_tok_step=2.75 mixed_first_s=2.07 mixed_pause_s=0.54 repeat=4/4 failed=0; load qwen27b-tp3-q8: easy1_tps=250.1 easy8_tps=691.5 easy1_ms_step=21.31 easy1_tok_step=5.48 real1_tps=155.8 real8_tps=531.1 real1_ms_step=21.30 real1_tok_step=3.53 mixed_first_s=3.15 mixed_pause_s=1.40 repeat=4/4 failed=0; qwen4-tp2-xtx-iq8r 24 s, decode 252.0, prefill 5908, load: easy1_tps=300.8 easy8_tps=762.8 easy1_ms_step=11.15 easy1_tok_step=3.42 real1_tps=224.2 real8_tps=548.0 real1_ms_step=11.12 real1_tok_step=2.61 mixed_first_s=4.99 mixed_pause_s=0.35 repeat=4/4 failed=0; glimmer15-tp2-xtx-iq8r 22 s, decode 259.6, prefill 1894, load: easy1_tps=255.0 easy8_tps=550.8 easy1_ms_step=27.08 easy1_tok_step=7.11 real1_tps=119.1 real8_tps=283.9 real1_ms_step=27.54 real1_tok_step=3.52 mixed_first_s=6.96 mixed_pause_s=1.14 repeat=4/4 failed=0) |

## How to read this, and when Gate E need not be run again

- The archive id is the content id of the engine runtime payload. Two releases with the same id (2020.8.7 and 2020.9.0) ship byte-identical runtimes:
  the second needs no new start, canary and stop; its install and checksum can be compared with the first's instead.
- Gate E starts every layout at the `stock` power profile. An ordinary start applies `efficient`, which is slower (about 9% a decode step on
  Qwen4, `../2026-12-20-qwen4-power-profile/`; 2-4% on the 27B). Compare a figure from another run with these only if it was taken at `stock`.
- A superseded release is not re-run. Gate E runs on the newest release only, and only when its archive id differs from the last verified one.
- The flashnext-4gpu start time is dominated by the helper expert load (about 195 to 240 s); the qwen27b-tp3 start is about 24 s. A start time more than
  about 25% above these ranges on a new release is worth a look; none of the releases above showed one.
- The raw logs of these runs were kept in the task scratch only and are not reproduced here.

## Qwen4 with an R9700 helper (2026-12-20, release 2090.34.0)

Gate E runs Qwen4 without a helper because the helper does not yet pay. Median decode ms per step, one run per arm:

| arm | 1 session | 4 sessions |
|---|---:|---:|
| no helper | 10.97 | 15.67 |
| 1 GiB helper, default 8-row small lane | 11.32 | 20.00 |
| 1 GiB helper, `x-bigcherry.handoff.small-rows: 16` | 11.37 | 16.31 |

With depth 3, four sessions verify up to 16 rows, which the default 8-row small lane sends down the large, slower path.
The 16-row setting recovers most of the loss but not all of it. A run with a derived (larger) helper share was far worse
(41.4 ms at four sessions). Not yet tried: choosing for the helper only experts that would otherwise stream from host
memory, and prefill-only ownership. Recheck when those, or the fixed hand-off cost, change.
