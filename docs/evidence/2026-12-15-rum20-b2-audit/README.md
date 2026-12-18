# RUM20 B2: serving-consumer and patch audit matrix

Read-only audit. No code, patch, default or capability changed. Paths use `<work-root>`, `<dev-root>`, `<models-root>`.
Basis: this repository at the commit that carries this file; upstream radiance tag v2.9.0 (the pin) read from the
bare mirror under `<work-root>/upstream`. No card run backs any row: every "native successor" below was read in source,
not measured. A row marked **verified** names the source line class read; **not verified** says so.

Verdict words: **retain** (keep as is), **contract** (shrink to a smaller surface, only where exact parity is proved),
**delete**, **defer** (nothing to do until a named condition). No row is `delete` today: no native successor has proved
exact parity, which is the plan's own condition.

## A. Patches

| Patch | Does | Native successor in v2.9.0 | Verdict | Missing capability | Test | Rollback |
|---|---|---|---|---|---|---|
| rad0011 plan_memory | `--plan-memory FILE` writes the engine's own plan as v1 JSON, rank-demand record, start-up host cost; `plan check` before any pool is configured | None: no plan dump or plan check in v2.9.0 (verified: no `plan_memory`/`MemoryPlan` symbol in core). `VramFacts`, `claimable` exist inside the engine but are not exported | retain | An exported, versioned plan and an expected-plan check at start. Both are what B1 notes call "native per-rank weight/resident/transient/shared-KV facts" | `bc_plan_check` tests, `bc_native_managed_test`, component-tests; card check of fresh/restart/one-byte drift still **untested** (patch SUMMARY) | Dropping it removes owner measurement; there is no fallback by design. Rollback = previous release |
| rad0070 managed_native_entry | Binds owner-derived sizes and rank devices onto the parsed YAML, refuses reload/admin/restart-of-stopped engine, hands one sealed document by fd | Upstream has the `--config` entry (verified `core/main.cpp`); no sealed admission document, no managed mode | retain | A sealed admission input and a managed (no-reload) mode | `bc_native_managed_test` (card-free); acceptance evidence 2026-11-26 rsc02-b | Release rollback; no flag-off path (state is process-global, set once) |
| rad0073 growth_error_status | A running request's KV growth keeps its error unless `RAD_E_FULL` | v2.9.0 running loop treats any negative `ensure_from` as pressure (verified: `while (kv_->ensure_from(...) < 0)` loop) | retain; **defer** upstream offer | Upstream carrying the status split | card-free scheduler case + flashnext-4gpu pairs (evidence 2026-11-29 rsc18) | Release rollback; behaviour on the full-pool path unchanged |
| rad0074 session_beyond_pool | `kv capacity:` lines at start-up: per rank the smallest paged-group token capacity (`n_blocks*block_size`, windows without runtime window skipped) and live carved bytes, then the pool-wide one-session figure and a below-`--max-model-len` warning | v2.9.0 prints a per-card "cache can grow to" line (verified) but no pool-wide one-session figure | retain; **no safe contraction** (reviewed) | The successor must reproduce per-rank, per-KV-group token capacity from the carved plans and the pool-wide one-session figure and warning. rad0011's `kv_resolved`/`kv_one_session` (`bc_plan_check.cpp`) are planned **bytes**, not group-limited tokens, so they are not that successor | `tools/tests/patch/test_radiance_rad0074.py`; **untested** on cards. A successor would need mixed-KV-geometry and constrained-pool cases | Release rollback; `session.cpp report_kv_capacity` keeps scraping until a proven replacement |
| rad0076 tier_kernels_per_rank | Passes the rank into the tier copy-kernel lookup so mixed-arch rigs keep host/disk KV tiers | None: upstream v2.9.0 tierexec has no rank argument (per review); the patch adds the rank argument to `TierExec::configure`  | retain; **defer** | Upstream taking a per-rank lookup. Only matters on a mixed-arch rig | `bc_rank_devices_test` (new case), `mem_test`; **untested** on cards | Release rollback; single-arch path unchanged by construction |
| rad0078 sessions_fresh | `Age`/`X-Radiance-Age-Ms` on a reused `/sessions` answer, `?fresh=1` | v2.9.0 keeps a 5 s copy with no marker (verified `kSessionsKeepNs`) | retain | Upstream marking the copy | `front_test` (reuse, expiry, clock backwards, fresh=0/1). Consumer: no component reader, but `docs/evidence/2026-11-30-rsc26-tier-verify-gpu/resume.py.txt` reads `/sessions?fresh=1` (per review, read there) | Release rollback |
| rad0079 tier_rebind_lost | Restore answers `Cut` when the prefix cache cannot rebind; `rebind_lost` counter | v2.9.0 rebind failure branch in `engine.cpp` (verified present: `pc.rebind`) | retain | Upstream fixing the `Whole` answer | `mem_test` counter case. Consumer: `components/recorder/providers.cpp` reads `rebind_lost` (verified) | Release rollback; the recorder row would then read nothing: remove that row in the same change |
| rad0082 kv_cache_method | Swappable host KV tier policy (`copy-all`, `overlap`), engine checks every decision | None | retain | A policy seam upstream | `bc_kv_cache_trace_test` (held `copy-all` behaviour), seam start check on cards 2026-12-01; `overlap` has cost runs and retention evidence on an earlier composition and scaled geometry (rsc30-ram-cache-fullsize: 6 restores, 436,352 tokens; rsc30-scaled-soak: 600 returns, 434 restores, 5,186,624 tokens, 1,209,471 checks, 0 failures); current-composition and comparative coverage incomplete | `--kv-cache-method copy-all` is the default and the prior behaviour; release rollback otherwise |
| rad0083 prefix_early_publish | Early prefix publication, off by default in the engine | None | retain; **enabled in production** by owner decision (`qwen27b-tp3-q8.yaml`, `qwen27b-2xtx.yaml`; evidence 2026-12-02-rsc30-production-enable, "without an on-card A/B"); further qualification deferred | Evidence that it is wanted beyond the owner's decision | patch tests; counters `radiance:prefix_cache_early_*` | Not just "do not set the option": the shipped configs set it, so rollback is a config change plus release, and any retained published entries follow the owner's call |

Dependency note: rad0011 requires rad0070; rad0082 requires rad0070, rad0079, rad0080, rad0081; rad0076 requires rad0016.
No row can be deleted ahead of its requirer.

## B. Serving consumers

| Consumer | What it holds | Verdict | Native successor / missing capability | Test | Rollback |
|---|---|---|---|---|---|
| `rank_demand` (`decode_engine_rank_demand`) | Strict decode of rad0011's per-rank wire: `required_bytes`, `fixed_bytes`, `claimable_bytes`, `expert_plane_bytes`, `expert_unit_bytes`, `evidence`, `resident_other_bytes`, `ngram_placement` | retain | The wire is the native-plan successor already. `claimable_bytes` is raw free, not KV after reserves (RUM20 text): no consumer may read it as available KV | `rank_demand` tests; engine-first derivation tests (RUM36) | n/a (decode only) |
| Engine-first remeasure (`derive_engine_first`) | Reasons `derived`/`no_room`/`facts_missing`/`measure_refused`/`room_shrank`, no constants | retain | native already | existing | falls back to the single-pass plan by its own reasons |
| Plan cache v5 (`plan_cache.cpp`) | key from native YAML digest, resolution root, ordered rank devices (BDF, ordinal, arch, VRAM); entry holds plan, rank demand, resident, owner measurement record | retain; **contract one field class** (see C) | Cache keyed on measured plan identity stays: it is the owner's own measurement | `plan_cache_test` | A v5 entry that fails any check is refused; no reader of older versions exists (removed, #2757) |
| Stored-manifest cache | static-input key for restart | retain (kept on purpose, B1) | n/a | existing | n/a |
| Calibrated host reserve (`calibration.host_reserve.*`, 4096 MiB floor, 50000 ppm; tests `serving_test.cpp` host-reserve cases) | what start-up leaves free after every planned consumer | retain; **defer** | B1 names it an owner-rule concern to replace with a measured limit. Missing: a measured per-host pinned/free figure that is not itself a heuristic. The rule is seeded from one run on one host (91 GiB) | `live_policy_test` calibration rows | change the calibration value; no code |
| Pin cap formula in `serving.cpp` (`cap = total - total/64`, minus `3<<29`) | the amdgpu global pinned-memory model when `no_system_mem_limit` is not set | retain | A model of the driver's rule, not a guessed constant (review); only a driver-exposed figure would replace it | `serving_test.cpp` (pin cap cases) | n/a |
| `archs.yaml reserve-mib` | VRAM left unused per card for a layout budget (`serving.cpp` card budget) | retain; **defer** | Successor needs a measured helper non-expert VRAM requirement plus an admission guard, not only engine rank facts | layout tests | edit the table |
| Live-room rechecks (`recheck_native_host_room`, before helpers with `native_helper_resident_mib`, after helpers with 0) | `measure_live_room` MemAvailable, cgroup headroom, AMD pinned room, then `require_measured_host_room` | retain | Plan says real-engine admission before and after helper startup stays. No native equivalent: the engine does not know helper residency | `v2/p1_live_room` tests, session replay live-room check | Both calls are required by the pre-exec path; no flag |

## C. Plan cache: integrity evidence versus build provenance

Required integrity evidence (stays, must verify on every read): `attempt_id`, `measuring_manifest_sha256`, `plan_sha256`
(= hash of the stored plan), `rank_demand_sha256` (= hash of the stored rank demand), `helpers_resident_mib` and
`engine_resident_mib` (must equal the entry's `resident`), `native_config_sha256` (must equal the key's), and the entry's own
`measurement_sha256` over those. These prove the entry is the owner's measurement and was not edited.

`resolution_root` (location): checked equal to the key input, and also inside the owner digest. Read again for the owner
decision "delete the redundant check only": neither is redundant. The digest covers the stored copy so an edit is caught;
the equality check binds that stored copy to this lookup's key. Dropping either leaves the stored `resolution_root`
unconstrained or unprotected. **Finding withdrawn**: no check is provably redundant, so nothing changes and the entry shape
stays.

**Engine build and the plan key (corrected after review).** The plan key does not carry the engine build, on purpose:
`session.cpp` (named cache) documents that the key names the inputs that decide the plan, never the engine, helper or
bc-serve build, and RUM20 B2 says build provenance must not decide compatibility. Measurement compatibility (the key plus
the owner record) is separate from execution admission, which re-checks the engine identity around admission
(`session.cpp` `matched_engine_identity` / `build_at_admission`). The earlier statement here that the plan cache must keep
the engine build in its key is withdrawn. Verdict: retain; no contraction proved.

The owner-measurement sha256 detects inconsistent edits of the entry and binds the receipt to the stored-manifest index; it is not
tamper-proof. No check is removed.

## D. Candidates in priority order (none started)

1. rad0074: no safe contraction recorded. A replacement must reproduce per-rank, per-group token capacity, the pool-wide one-session figure and the warning, with mixed-KV-geometry and constrained-pool tests; the planned-bytes fields do not.
2. (withdrawn) `resolution_root`: no provably redundant check; entry shape unchanged by owner decision.
3. Host reserve and pin cap: replace literals only when a measured per-host figure exists. Today none is proved.

Hand-picked values (a defect under the no-hand-picked-constants rule; the measured-figure work owns them). The pin cap formula is a driver model, not in this list:
- `calibration.host_reserve.floor_mib` = 4096 and `total_fraction_ppm` = 50000 (`calibration.yaml`): seeded from one run on one 91 GiB host, then scaled by a rounded percentage.
- `reserve-mib` 2048 / 1024 / 1024 per architecture (`archs.yaml`): a hand-written table.

## E. What this audit did not exercise

No engine start, card, build or test run. Patch statuses are quoted from the patch SUMMARY files. Upstream behaviour is the
v2.9.0 source, read, not run.
