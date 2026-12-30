# Qwen4 feature coverage

The [receipt table](qwen-receipts.tsv) contains front-end state only.
This checklist distinguishes what ran from what remains before qualifying
a new execution path. The [baseline](../2026-12-30-integrated-qwen/README.md)
has the original placement and drafting controls.

| Stage | Evidence now | Remaining gate |
|---|---|---|
| ENG30 | Released TP3 startup, short writing, code, 31,292-token cold and cached retrieval, model digest, feature assignment | Refresh the inventory for any new model, recipe or layout and retain the resolved controls. |
| ENG31 | Two dedicated-helper topologies, flat seed, full-router training histogram, CPU selection oracle, prequeue ablation | Replay native IDs, scales, coefficients and tensors including ties. Check full-row versus sparse transfer, route masks, lane boundaries and byte counts. |
| ENG32 | Engine with two embedded XTX workers, prequeue and retained mailbox, 14 end-to-end matches. Protocol tests cover cancellation and ownership. | Compare intermediate tensors, recovery and shutdown under live faults. Account for worker arenas, activation copies and lifetime under load. |
| ENG33 | Native whole experts and dense work share both XTXs. Single-stream, second-stream and early shared FFN, device timing, exact undrafted text and draft concurrency controls | Prove intermediate combine parity and event ordering on empty and skewed routes. Keep trained reorder disabled. |
| ENG34 | TP3 production control, zero attention heads on R9700 with nonzero recurrent state, drafted requests at 1, 4 and 8 clients | Verify independent ownership splits, physical checkpoint mapping after restart, and last-arrival costs. |
| ENG35 | Four-card Hy4.1 capacity probe only | Qwen4 6900 XT kernel parity, forced misses, staging, dynamic moves, heat publication, replication and pressure. |
| ENG36 | Fixed depth 3, checkpoint draft window, concurrent bursts and prompt reuse tested separately | Staggered traffic, draft depth and fallback, mixed and pipelined prompts, host KV, switching, rollback, drain, park, restart, framing and negative tests. |
| ENG37 | Early Hy4.1 trunk diagnostic at 32K. Prior dedicated layout already tested at full length. | Demonstrate benefit first, then validate the shared trunk with its own drafter, full-length retrieval, restart and mixed concurrency. |

## Interpretation

- Dedicated helpers use prequeue. The embedded TP1 prototype retains the
  same helper kernel and queue protocol. The TP2 and TP3 shared paths
  reuse the engine's native replay instead. No feature equivalence is
  claimed for helper prequeue, combine, sparse copies or live moves there.
- Host KV is off and power is stock throughout. A memory reservation and a
  successful short prompt do not prove a full cache or durable restore.
- Text-only requests do not exercise vision, video or patch limits.
  Qwen4 does not use the Hy4.1 sparse attention indexer. Provider parity,
  model-specific fallback and multimodal limits need separate gates when
  their providers are selected.
- Keep the production Qwen4 layout and the earlier dedicated Hy4.1 lab
  launcher. The private plugins are selected by an isolated runtime path.
  Starting the unmodified runtime removes them from the execution path.
