---
id: RSC67
order: 8
plan: run-serving-configuration
state: pending
created-at: '2026-12-28T10:33:31.579051+00:00'
breadth: ''
skill: ''
created-by: bigcherry-2
work: M
priority: P1
---

# Record KV cache traffic and replay it through any cache method

## Description

Which cache rule is best can only be answered from real traffic (owner approved recording on 1 December: no prompt text or token ids, no production performance cost). Build an off-by-default recorder of request chains, lengths and times, and a card-free replay that runs any cache method over a trace.

## Steps

1. Recorder component and hooks, options kv-trace and kv-trace-max-mib (own PR).
2. Replay binary, after node/rsc44-prefill merges; first proof on the recorded Q27B sequence.
3. Turn on in production with the owner's word.

## Detailed Solution & Technical Design

Design (reviewed by bigcherry-3, GO): one text file per engine start, numbers only (blocks are numbered; a chain is 'continues block P, then N new'). Lines for arrival, admission, snapshot demand, release, drops and stop. Hooks in add_locked, beside note_adopted, before reserve_checkpoint, at the first token and in release_locked; nothing hashed under the lock; a writer thread hashes and writes from a ring bounded in events and bytes; the size limit covers file and map. Replay: the carousel harness fed by a trace, including the snapshot store with its slot count as a parameter; usable only within 5 % of recorded reuse.

## Code Samples & Guidance



## Files

engines/radiance/components/kv-cache/trace_record.{h,cpp}, a new radiance patch, docs guide.

## Validation

Card-free tests of the trace writer and hooks; timing of the copy under the lock for a 200K-token prompt; one 27B card pair with recording off and on.

## Effort & Risk



## Standards



## Acceptance Criteria

Off by default with no file and no thread; a trace holds numbers only; no measurable cost; the replay reproduces recorded reuse within 5 %.

## Notes



## Change Log

- 2026-12-28T10:33:31.579051+00:00 (created-by): Created by bigcherry-2
- 2026-12-28T10:33:39.913505+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:acceptance_criteria
- 2026-12-28T23:40:35.823571+00:00 (updated-by): Updated: order=4
- 2026-12-29T10:24:21.275982+00:00 (updated-by): Updated: order=8
