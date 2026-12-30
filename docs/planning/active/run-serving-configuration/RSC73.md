---
id: RSC73
order: 25
plan: run-serving-configuration
state: pending
created-at: '2026-12-30T03:47:57.133187+00:00'
breadth: ''
skill: advanced
created-by: bigcherry-3
work: M
priority: P3
---

# Keep the n-gram table in RAM between starts and give it back when another model needs the room

## Description

**Parked, 30 December 2026.** The owner decided not to keep this table in RAM for now. Trigger: the owner asks for it, or model switches become frequent. It takes over step 3 of RSC71.

The n-gram table of Flash-Next is read from the drive at every start: 51.2 GB in about 20 s, 42 % of all data read. A start that finds the table in memory needs 0.5 s for it. Holding it costs about 48 GiB of RAM while another model runs.

Both halves belong together: the table stays in RAM between starts, and it goes by itself when another model needs the memory. The first without the second is not to be built.

## Steps

1. [ ] **Count it once.** The memory plan of `bc-serve` sees a kept table as reusable memory for the model that uses it, and as memory that can be given back for every other model. No cards.
2. [ ] **Keep it.** `bc-serve front` stays a reader of the shared file after the engine stops, as it does for the RAM cache over a switch. One option, off by default.
3. [ ] **Give it back.** Before the next model is planned, drop the table unless that model uses it or its full RAM need fits beside it. The same before a start that would otherwise be refused or get a smaller cache.
4. [ ] **One switch on cards**: Flash-Next, another model, and back.

## Detailed Solution & Technical Design

Radiance can hold the table as a shared file (`ngram-placement: ram=DIR`). It subtracts a ready file from what it must allocate, and the last engine to leave deletes it. A reader that stays prevents that.

Missing on our side, from the check in RSC71: the launcher counts the table against free memory even when it is already there; its credit for kept conversation files does not cover it; and the placement setting has no form with a directory.

The directory must be a memory file system with room for 48 GiB. The container's `/dev/shm` holds 32 GiB. State the directory in the option and refuse one that is too small or not in memory.

Rule for giving back: the next model's needs come first, including its full RAM cache. No fixed number of GiB and no model name. The start line says whether the table was reused, kept or dropped, and why.

## Code Samples & Guidance



## Files

- `engines/radiance/components/serving`: memory plan, `front`, start line
- the settings reference

## Validation

Card-free: plans with the table absent, present and used, present and not used with room, present and not used without room. After a killed `front` nothing stays in memory, or the next start removes it. Cards: the switch in step 4, with known answers after each start and free RAM read before and after.

## Effort & Risk

Medium. The risk is a second model that starts with a smaller cache, or not at all, because the table was not given back. For that reason steps 2 and 3 go in one pull request.

## Standards



## Acceptance Criteria

- [ ] A return to Flash-Next is about 20 s shorter, and its answers are the same.
- [ ] Every other model gets the same RAM cache as without the option.
- [ ] No RAM stays used after `front` stops.

## Notes



## Change Log

- 2026-12-30T03:47:57.133187+00:00 (created-by): Created by bigcherry-3
- 2026-12-30T03:50:39.745028+00:00 (updated-by): Updated: section:description, section:steps, section:detailed_solution, section:files, section:validation, section:effort_risk, section:acceptance_criteria
