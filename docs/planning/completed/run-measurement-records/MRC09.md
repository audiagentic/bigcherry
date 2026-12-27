---
id: MRC09
order: 0
plan: run-measurement-records
state: completed
created-at: '2026-12-01T00:49:38.700193+00:00'
breadth: ''
skill: ''
created-by: agent
work: L
priority: P1
---

# Provider-registered recorder: features supply their own record data

## Description

Owner direction 2026-12-01: the recorder uses inversion of control. A feature, component or extension registers with the recorder and supplies its own data when it needs to; the recorder is never edited to add a feature. Benchmark runs are recorded by default, with a switch to turn recording off. Design is being fleshed out with a deep review that also maps the refactoring; this item is revised from that review before implementation starts.

## Steps

S0 (tools only): versioned recorder contract and fixtures; generic Python validator (typed scalars only, missing is not zero, per-provider isolation, version and unit identity, computed worst-case size); measurement_producers.publish gains an extensions argument; tests. S1 (engine release): small owned recorder component with an immutable registry fixed before ready and a pull snapshot endpoint; providers: host KV tier (reads IdleTiers::stats and published scheduler metrics, present when the tier is off) and an unrelated scheduler-steps provider; no per-feature edits to the dashboard bridges; card-free tests (fake providers, collisions, throw and oversize, concurrent snapshot and step); GPU: no decode or prefill regression with the endpoint unused and used. S2 (serving + tools): bc-serve captures a final snapshot before stopping the engine and writes it as one bounded run-folder file referenced from session.json; failed start and early exit recorded as unavailable, never synthesised; generic ingestion into run records (extension plus SHA-bound raw blob), numeric projection without per-namespace code; delete feature-specific extraction as coverage is proved. S3 (tools): benchmarks record by default with --no-record, window deltas from start and end snapshots, comparison checks unit, version and aggregation identity; counters default neutral and ungated. S4 (later, separate): event rings for traffic recording and replay (RSC30 follow-on).

## Detailed Solution & Technical Design

Design review: GPT 2026-12-01 (lead scratch, recorder-ioc-design.md). Pull-only typed totals first; one provider per owner, registered once at start; namespace collision is an error; values are int, uint, finite double or bool, no strings (bounded enums only as declared values); status and reason are static enums; a failing or oversize provider invalidates only itself. Snapshots are engine-process cumulative totals with capture times and process identity; no cross-provider atomicity claim; rank-0 aggregates are never summed across ranks; helpers are separate providers later. Reuse: scheduler published metrics, IdleTiers::stats, bc-serve atomic writer, MRC01 store (extensions + blobs), results.py comparison. Leave: Prometheus /metrics, /stats, /history, /sessions operational views, feature states, calibration and placement records. Retired patches rad0078-rad0082 stay archived unchanged; export-only fields they added move to providers once consumers migrate. Lead decisions: production has no snapshot polling (pull endpoint only); benchmarks record by default only against a server they own, and a benchmark against an unowned server publishes no sealed record and says so; no periodic snapshots in v1 (a crash loses end totals, recorded as incomplete); storage is a bounded run-folder file referenced from session.json, not inline. Host-tier default-on is not decided by this item.

## Code Samples & Guidance

### Optional: rad0090 read-out through the recorder (only if the recorder becomes the lab read-out)

```cpp
// engines/radiance/components/recorder/providers.h
class StepProbeProvider final : public Provider {
public:
    // `latest` returns a copy of the patch's per-rank ring (core/step_probe_spec.h StepProbeRecord), taken under its lock.
    explicit StepProbeProvider(std::function<std::vector<rad::StepProbeRecord>()> latest) : latest_(std::move(latest)) {}
    ProviderDecl declaration() const override { return {"step_probe", /*version=*/1}; }
    Outcome snapshot(SnapshotWriter& w) override {
        for (const auto& r : latest_()) {
            w.begin_object();
            w.field("step", r.step); w.field("rank", r.rank); w.field("buffer", r.buffer);
            w.field("hash", r.hash); w.field("bytes", r.bytes);
            w.end_object();
        }
        return Outcome::ok();
    }
private:
    std::function<std::vector<rad::StepProbeRecord>()> latest_;
};
// rad0086's Session registers it when cfg.step_probe is set: registry.add(std::make_unique<StepProbeProvider>(...)).
```

The patch side changes `step_probe_logic.inc.src` from writing a log line to pushing into a ring of fixed capacity `ranks * buffers * steps_kept`, where `steps_kept` is derived from the probe spec (`steps=log` keeps the last step only), not a literal.

## Files



## Validation

Card-free tests for registration, snapshot, provider failure and oversize, missing data, end-of-session persistence on normal stop and on engine exit, and a test provider added with no recorder or platform change. GPU: no measurable change in decode step time or prefill throughput against the same build without the recorder, by recorded runs with separate decode and prefill figures.

## Effort & Risk



## Standards



## Acceptance Criteria

A new feature records its data by registering only, with no recorder or platform edit, shown by two unrelated providers. The session record holds end-of-session data from all registered providers or says which are unavailable and why. Benchmark run records link it. Replaced per-feature paths are deleted. No measurable performance cost.

## Notes

Related: RSC30 (host KV tier; first provider), MRC08 (portable benchmark summaries), the registered cache-reuse workload being built separately.

Related: RSC30 (first provider), MRC08 (portable summaries; reconcile default recording there), cache-reuse workload (#2005, reads before/after snapshots whole so it can move to providers). Owner questions deferred to S4: retention of event data, event ring and disk budget.

2026-12-02: S2 merged (#2028; bc-radiance 2041.3.0, Gate E passed with archive c6f243cf): bc-serve reads the engine recorder snapshot once before it stops the engine and writes one bounded run-folder file referenced from session.json; failed start, early exit, timeout, missing endpoint and write failure are recorded as unavailable with a reason. No feature-specific extractor was deleted because none was proved redundant. Not tested on cards beyond Gate E starts and stops. Open for S3: start snapshot and per-run deltas (reset-safe counters), recording by default with --no-record against an owned server, comparison identity checks, the cost check with the endpoint unused and used, a keyed-engine retrieval path (a keyed engine rejects the owner's request today and the record says unavailable), snapshot finality (taken just before SIGINT). The B D D B attribution design (split step histogram by copy or restore in flight, copy_ms_max, paced, host bytes, store_full, drops) is a provider and runner change for S3 and later; the workload runner still reads the old monitoring views.

2026-12-04 recorder vertical slice (RV9814): pinned fe12b49 has no joint server-route/provider registration extension. Move serving lifecycle, identity, provider registration and HTTP policy into components/recorder; retain narrow managed call sites and adjust only rad0086's directly affected anchor. Preserve experiment-only recipes, rad0090 and exact snapshot/receipt semantics. Validate standalone component, focused patches, exact-pin offline composition and composed host server/provider path (ROCR_VISIBLE_DEVICES=99 HIP_VISIBLE_DEVICES=99), full masked core/lab suites and touched/catalog guards. Coordinator owns exact-head serial gates, publication and any later GPU qualification; overall MRC09 remains pending.

2026-12-19 owner decision: move the reusable diagnostics into the recorder component, so they are not standalone patches: rad0090 (per-rank step-end buffer hashes) and rad0044 (expert route record and replay). First check for each whether the recorder's hooks can support it; where they cannot, record why and keep the patch. rad0044 is selected only by the radiance-vtp44-evidence diagnostic source, but the serving settings schema still lists its two flags, so carry or remove them with the move. Follow-on after the current recorder work; it does not hold the bump.

2026-12-19: rad0090's per-step hook and rad0044's replay cannot live in a snapshot-only recorder; both stay patches. Only rad0090's read-out could move (optional M2).

2026-12-19 owner-approved: check whether rad0106 (route observer) covers rad0044's record half; if it does, shrink rad0044 to replay only. rad0090 (step probe, never tested) is archived, so its optional recorder read-out slice no longer applies.

2026-12-22 (AEDT) from closed review RV9814: the first vertical slice (serving policy moved from rad0085 into the recorder component) passed composition, standalone recorder, composed source and provider checks. Still open from it: the full composed front test was not run.

2026-12-22 (AEDT) checked; open. S0 to S2 are done (two providers, snapshot written at stop). Missing: S3, that is a start snapshot with reset-safe per-run deltas, recording on by default with a --no-record switch, and a measurement that it costs no step time or prefill throughput.

2026-12-27, closed. Done: the contract, the engine part with two unrelated providers, and the snapshot that bc-serve writes at the stop. Dropped, because nobody needs them now: recording by default in benchmarks, the difference between a start and a stop snapshot, event rings. So two lines of the acceptance are not met: benchmark records do not link the recording, and its cost was not measured beyond Gate E starts. The full composed front test was not run.

## Slices (2026-12-19)

1. **M1, record the finding** (basic): this note; rad0090 and rad0044 remain patches; rad0044's flags move with RUM56 R4. Accept: RUM53 A and RUM55 reference it; no code.
2. **M2, optional StepProbeProvider** (intermediate), only if the lab adopts the recorder as its read-out: provider + ring in rad0090 + recorder test with a fake ring. Accept: recorder tests and test_rad0090_step_probe.py pass; snapshot JSON carries the records.

## rad0090 and rad0044 into the recorder: finding, 2026-12-19

The recorder's contract (components/recorder/recorder.h) is a startup-only provider registry and snapshot-on-request: `Provider::snapshot(SnapshotWriter&)`, "no timers, polling, background threads or scheduler-step hooks". Both patches need exactly what that contract excludes.

- **rad0090 (step probe)** places an async D2H copy and host-wait event on each rank's compute stream after the trunk pass and before the draw, every step (core/engine.cpp, engine_bringup.cpp, engine_priv.h, config.cpp). That is a per-step hook inside core's step loop; the recorder cannot host it, and a snapshot cannot reconstruct per-step hashes after the fact. **The hook must stay a patch.** What can move is the *output*: the patch keeps a fixed ring of the last step records per rank in core and the recorder exposes it through a `StepProbeProvider` (code below), replacing the probe's own log line. That removes the log format from the patch but keeps 7 of its 8 FilePatches; the gain is small. It is lab-only (experiment.tier-offload, never in a production set). Recommendation: keep rad0090 as is; do the provider only if the recorder becomes the lab's single read-out.
- **rad0044 (expert route record/replay)** records routes inside libgeneric's router kernel and, on replay, *changes the computation* (the router reads recorded routes instead of computing them: gen_router.hip, gen_rows.cpp, rad_block_moe_q.h, core runtime ctx/issue). The recorder is observation-only and cannot alter kernels; replay cannot move. Record alone also lives in the device router. **rad0044 cannot move into the recorder.** Its two serving schema flags (`--expert-route-record`, `--expert-route-replay`) stay with it; under RUM56 R4 they become the package's `[[declares.serving-option]]` entries so the serving contract stops naming the patch by hand.

Neither result needs a card. MRC09's P1 (provider-registered recorder) is unaffected.

## Change Log

- 2026-12-01T00:49:38.700193+00:00 (created-by): Created by agent
- 2026-12-01T00:49:53.278862+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:validation, section:acceptance_criteria, section:notes
- 2026-12-01T01:17:16.322810+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:notes
- 2026-12-02T02:13:20.849433+00:00 (updated-by): Updated: section:notes

## Reviews

- RV9868
- 2026-12-04T07:15:57.244639+00:00 (updated-by): Updated: section:notes
- 2026-12-19T10:42:47.569423+00:00 (updated-by): Updated: section:notes
- 2026-12-19T11:26:06.098474+00:00 (updated-by): Updated: section:steps, section:detailed_solution, section:code_samples, section:notes
- 2026-12-19T11:46:17.967193+00:00 (updated-by): Updated: section:notes
- 2026-12-21T23:27:55.448457+00:00 (updated-by): Updated: section:notes
- 2026-12-22T05:35:23.964686+00:00 (updated-by): Updated: section:notes
- 2026-12-27T12:20:41.490393+00:00 (state-transition): State: pending → completed
