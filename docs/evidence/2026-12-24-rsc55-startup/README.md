# Which starts should stop?

[RSC55 step 5](../../planning/completed/run-serving-configuration/RSC55.md) review list against 9fd46fbec.
This is a proposed disposition, not a change in startup behaviour. It covers
ordinary named starts with valid YAML, including a previously working config on a
changed host. The unit here is a user-visible cause. Several paths (measurement,
reuse and final launch) can report the same cause. Source names below are under
`engines/radiance/components/serving` unless indicated.

Keep the original request and record each adjustment with the limiting resource,
requested value and effective value. Never rewrite YAML. Strict production checks
stop on each new warning. A re-measure means one fresh attempt after retiring all
children and transport from a rejected saved plan. It does not mean retrying an
arbitrary child failure or repeatedly measuring until it works.

## Resolve the request and reserve the host

| User-visible cause | Class | Boundary and code to inspect |
|---|---|---|
| Config, model root, container, adapter, draft assets or selected layout missing or unreadable | Keep | Name the missing input. Never substitute a different model. `main.cpp` native config admission, `session.cpp` inspector, `plan_cache.cpp` |
| Installed release verification fails, engine or helper absent, runtime home or ABI differs, native inspector rejects the options | Keep | Use the matching bundle. Never run a different executable. `main.cpp`, `session.cpp` plan and replay |
| Card missing, changed visibility, duplicate device, wrong architecture, invalid rank split, helper overlaps engine | Keep | Preserve explicit device and ownership choices. `session.cpp` native admission and helper selection, `owner_map.cpp` |
| Unsupported model, weight encoding, KV representation, position scaling, draft semantics or missing required GPU operation | Keep | Point to the unsupported option or row. A different format or CPU route is not equivalent. Native inspector and engine bring-up |
| Unknown setting, non-loopback managed listener, malformed auth or unreadable API key | Keep | Do not change listener or access policy. `session.cpp` native admission |
| Automatic speculative depth or model-defined RoPE | Keep | These cannot round-trip through the executed manifest. Ask for explicit num-speculative-tokens or rope-scaling until that limitation is removed. `session.cpp` native admission |
| Stated max-model-len exceeds kv-cache-tokens, originally or after fitting | Lower + warn | Serve the length the shared pool holds, as for a derived length. `context_limit.h::refuse_stated_length` |
| detached-start-s or stop-wait-s below the required phase sum | Fall back | Raise the effective timeout to that sum and warn, including the detached caller. `session.cpp::begin_phase` |
| Required power profile missing, unsafe device state, busy card, pending restore, wrong power root or failed apply | Keep | No start around power admission, locks or recovery. `main.cpp` power hook, `power_transaction.cpp`, `session.cpp` |
| Run directory or control socket busy, transport name held, surviving child, port in use | Keep | Report the owner or conflicting resource. Never unlink someone else's segment. `session.cpp` owner lock, transport selection, health gate |
| Cannot retain inputs, seal handoff, write launch journal, create logs, spawn a process or track its PID | Keep | Cannot prove what ran or clean up safely. `session.cpp` retained root, spawn and track |
| Cannot archive or save optional feature evidence, diagnostics unavailable, history absent or unwritable | Fall back | Report evidence unavailable. Never present a previous run as current. Distinguish a failed owner journal, which stays fatal. `session.cpp` feature snapshots and report_effective |

## Fit a measured plan

| User-visible cause | Class | Boundary and code to inspect |
|---|---|---|
| Named plan no longer matches model, build, helper selection, card facts or static inputs | Re-measure | Treat as a cache miss only after authenticating the new inputs. Never reinterpret a supplied manifest. `stored_manifest_cache.cpp`, `session.cpp` named reuse |
| Stored plan exceeds current per-rank free VRAM, helper VRAM, host available RAM, cgroup limit or locked-memory budget | Re-measure | Recompute under live limits. No retry for absent devices or unreadable mandatory facts. `stored_manifest.cpp` replay.live, `v2/admission.cpp` |
| Zero host pool measured, experts spill at actual load, or the engine rejects the saved pool before loading | Re-measure | NCK27. Include room for displaced experts, then warn. Only a recognised memory refusal qualifies. `session.cpp` health gate, stored-plan retry |
| Heat input missing, wrong size or missing its form | Fall back | Select default expert order and warn before computing the plan key, then use the same order in the worker. `session.cpp` static inputs and `experts.cpp` |
| N-gram table too large for VRAM or host table cannot be pinned | Fall back | Try the next supported placement and warn. Keep table contents unchanged. Stop if none fits. Engine `engine_bringup.cpp` table placement |
| Fresh host pool exceeds per-rank RAM or pin room | Lower + warn | Fit the largest pool within both limits across all ranks, only if every displaced expert still has backing. `resources.cpp` host-pool preflight, `ledger.cpp` |
| Optional host KV consumes RAM, pinned memory or transfer staging needed for the minimum plan | Lower + warn | Fit whole pages, including zero. The writer already retries with the tier off. `ledger.cpp`, `session.cpp` host_kv_off |
| Checkpoint request exceeds available slots | Lower + warn | Keep the model's floor and account for the tier already reserved. `ledger.cpp` already reduces the requested slot count |
| Requested shared KV exceeds measured pool, or concurrency, context or prefill batch makes the plan too large | Lower + warn | Respect page alignment, model limits, coupled draft rows and one usable session. Show any reduction in the served length explicitly. `context_limit.h::refuse_pool`, `v2/admission.cpp`, engine admission |
| Expert residency target exceeds available VRAM | Lower + warn | Reduce only discretionary residency with verified backing and mover space. Ordinary planned spill is reported separately under step 2. `owner_map.cpp`, `v2/admission.cpp` |
| Fixed weights and required staging do not fit, helper has no working space, no backing for all experts, or even the minimum cache or checkpoint floor cannot fit | Keep | Name the failing rank and shortfall after optional allocations are removed. `resources.cpp`, `ledger.cpp`, `v2/admission.cpp` |
| Missing mandatory memory facts, helper measurement dies, receipt and measured bytes disagree, inputs changed during measurement, pool does not converge or transport survives retry | Keep | No safe plan to publish. `session.cpp` native measurement rounds and receipt checks |

## Bring up and check the selected engine

| User-visible cause | Class | Boundary and code to inspect |
|---|---|---|
| Optional prequeue preparation refused on some lanes, optional combine or pipelined prefill unavailable | Fall back | Use stock execution only before any irreversible claim, or after a clean restart. A failure after a table claim remains fatal. `moe-remote/moe_remote_gpu.h`, `r3_moe_worker.cpp`, engine startup |
| RAM cache transfer setup or host pinning fails after planning | Fall back | Disable the optional tier, preserve device KV and report the request. Distinct from losing required expert backing. Engine KV tier setup |
| Calibration missing or unusable, live placement disabled, optional heat stream unavailable or stale | Fall back | Use validated static ownership with moves disabled before admission. Never continue with ambiguous ownership. `runtime_guards.cpp` startup and histogram checks |
| Live handoff identity changed, transport unsafe, placement fault after binding, helper dead or missing ready signal | Keep | Lost expert coverage or unsafe state. `runtime_guards.cpp` inspect_policy, `session.cpp` helper gate |
| Missing nonzero MTP replay after the startup retry | Fall back | Retire children and restart once with drafts off. Warn on success. Stop if the plain-decode start fails. `runtime_guards.cpp` startup |
| Engine dies, health deadline expires or correctness canary fails | Keep | Cannot assume optional work was the cause. `runtime_guards.cpp`, `session.cpp` health and canary gates |
| Deliberately strict feature refusal | Keep | CI and release checks must detect a reduced layout. `session.cpp` strict_production_features |

Excluded from the ordinary start list are init, explain, migration, explicit replay
of damaged records, quality scoring, forced lab schedules, malformed internal wire
data and post-start failures. Their integrity checks stay in place. Before changing
a disposition, exercise the same case with strict mode, verify unchanged authored
inputs and check the owner can stop every child. For a capacity change test both
sides of the minimum fit. For a retry inject the same refusal twice and verify the
second refusal stops.
