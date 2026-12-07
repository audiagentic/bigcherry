# Stored-plan key: native YAML options (PR #2410), card check on the 27B config

Config: `qwen27b-tp3-long-q8` shape (tp 3, cards 0-2, `max-model-len 262144`, kv `bf16_i8`), the vision tower on (default) or off (`mm-max-patches 0`); one work root for the whole sequence.
Candidate: a local lane build of the #2410 branch (`radiance:stock:linux-radiance`, build plan 527e7b99, branch head ce684b8ab at the build; later commits touch only tests and component.toml, not the engine inspector). Its inspector reports protocol v4 with `engine.options` (read from the candidate's engine: `--mm-max-patches ["0"]` present for the off config).
Control: the same sequence on a lane build of the #2409 branch (main's serving code, no #2410: build plan d6cad9ea), run first by mistake and kept as the control.
Each start under its own gpu0,gpu1,gpu2 lease (15 min), stopped with `bc-serve stop` before the next. Times in the logs are UTC; run 2026-12-08 AEDT.

| start | config | control (without #2410) | candidate (with #2410) |
|---|---|---|---|
| s1 | tower on | no stored entry; measures | no stored entry; measures |
| s2 | tower on, unchanged | stored plan not replayable (live room, see below), measurement sealed again; starts | same |
| s3 | `mm-max-patches 0` | **stored plan carried ("changed: file:native_yaml") -> engine refuses it -> start FAILS (rc 1), entry deleted** | **no stored entry for this key; measures; starts first try** (KV 982,768 tokens against 940,672 with the tower) |
| s4 | off, unchanged | control: measures (entry had been deleted) | stored plan found (live-room refusal as in s2), sealed again; no new measurement |
| s5 | tower on again | **carried -> engine refuses -> start FAILS (rc 1)** | stored plan of the tower key found, sealed again; starts; no measurement |
| s6 | tower on + `temp 0.5` (a sampling default) | measures (entry had been deleted by s5) | stored plan found ("carried: changed file:native_yaml"), no measurement; starts |

Result: with #2410 every start succeeds on the first try, the toggle gets its own plan (measured once), re-enabling finds the first plan again (both entries kept: two index files in the store), and a plan-neutral sampling edit reuses. Without it the toggle and the re-enable each fail once with the plan mismatch and delete the entry.
Keys: tower = `5bf67aeb...`, off = `3f9f9c89...` (the index names are their SHA-256: `921905c7...` and `2836f79a...`); the s6 config keys to the tower entry.

## Separate finding (not fixed here)

Every reuse start on this config (s2, s4, s5) reports "stored plan not replayable (live admission refused: replay.live.vram: rank 1 has less claimable VRAM than measured); sealing its measurement again", on clean cards (no KFD process, no lease, VRAM idle ~28 MiB before s1). The measurement is still carried and the engine starts on it, so nothing is measured twice; but the byte-for-byte replay path never applies to this config on this machine (rank 1 claimable VRAM at start is below what the measuring run saw). Left for the plan owner.
