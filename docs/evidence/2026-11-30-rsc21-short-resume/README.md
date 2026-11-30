# RSC21: resuming a paused or pushed-out conversation (short simulation)

2026-11-30, 10:46-11:17 AEDT. Three-card Qwen3.8-27B q8 (`qwen27b-tp3-long-q8`, 7900 XTX pair and R9700), native copies
of the shipped config at stock power, `gpu` lease. One request at a time; no decode ran beside another request. No hang.

This replaces the earlier requirement for a real overnight pause, **as the owner's direction** (relayed by the team
lead): simulate resuming with short timers and a small context, within minutes. No overnight pause was run.

Every timer and size comes from the arm YAML (`arm-*.diff.txt`, against the 2030.12.4 shipped file) or the client's
arguments (`resume.sh.txt`, `resume.py.txt`, `summary.json`).

## A. Expiry (installed bc-radiance-2030.12.4, tier off) - passed

| `prefix-cache-ttl` | Pause before the turn | Prompt | Reused tokens | Turn time |
|---|---|---|---|---|
| 30 s | none | 18,660 | 16,384 | 1.5 s |
| 30 s | 10 s | 21,153 | 18,624 | 1.8 s |
| 30 s | 60 s | 23,484 | 0 | 10.3 s |
| 0 (off) | none | 18,660 | 16,384 | 1.6 s |
| 0 (off) | 90 s | 21,153 | 18,624 | 1.8 s |

`max-model-len` was 32768. A pause longer than the lifetime costs a full recompute; 0 keeps the conversation over the
same kind of pause. This shows the timer, not what an hours-long pause does.

## B. Pushed out of VRAM, then resumed

VRAM pool about 114,464 tokens (`gpu-headroom-mib: 10240`, `max-model-len: 114688`), host tier requested at 24,576 MiB.
A first conversation of 56,719 prompt tokens is resumed once from VRAM, replayed from an empty cache, followed by two
other prompts of 95,614 and 93,117 tokens, then resumed again.

| Build | Reused on return | Turn time | Reply ids equal the VRAM-resumed ones | Tier |
|---|---|---|---|---|
| installed bc-radiance-2030.12.4 | 0 of 58,952 | 24.8 s (1.8 s from VRAM) | no (a cold reply) | off |
| rad0076 lane build (four runs) | 56,704, as from VRAM | 2.3-2.4 s | yes | on, 1 restore (3,544 blocks) |

- **Installed (production behaviour).** The engine turns the tier off on this mixed-card config: `no device
  gather/scatter for group 1 at a 12544-byte fragment, so a finished conversation cannot leave VRAM. The tiers are off.`
  The message names no card. A conversation pushed out by others is recomputed in full.
- **Lane build: a counted restore, shown later.** Read right after the reply, the server's session list showed the first
  conversation in host memory only and `stall.restores` and `moved.promoted` at 0, although it had returned with the full
  cached count and identical reply ids. A rerun that kept reading found the restore: five seconds after the reply the
  list showed `restores` 1, `moved.promoted` 3,544 blocks (the whole 56.7K-token conversation) and the conversation back
  in VRAM. The reads right after the reply were identical to the one before it, down to the idle time, so the session list
  lags the engine by up to several seconds (where was not found in the source). Counters must not be read straight after a
  request. The lane build is an experiment build; nothing here accepts rad0076, and no byte check of the restored data
  was run (reply ids equal the VRAM-resumed ones, a first reply only).

### Attempts that did not push the conversation out (lane build)

| First conversation | Other prompts | `max-model-len` / host MiB | Result |
|---|---|---|---|
| 16,427 | 6 of about 24K | 32768 / 16384 | reused, no counter moved |
| 16,427 | 8 of about 24K | 32768 / 24576 | reused, no counter moved |
| 16,427 | 10 of about 24K | 32768 / 24576 | host tier filled (2,096 host drops); returned with 0 reused although `restores` 1, `promoted` 498 |
| 16,427 | 12 (about 24K, one 50K) | 65536 / 24576 | reused, no counter moved |
| 16,427 | 2 of about 98K | 114688 / 24576 | reused, no counter moved |

One further run stopped with HTTP 400: prompts sized by character count exceeded the context limit (characters per token
vary about twofold across the corpus). The script now sizes the other prompts with the server's tokenizer.

The 10-prompt row is a case to keep for RSC26: a counted restore that still reused nothing.

## C. A real Claude Code client against the installed release (tier off, stock power)

Claude Code 2.1.332 (`cc.sh.txt`, `cc-client.sh.txt`): isolated home and configuration directory, dummy local key,
base URL set to a native copy of the shipped `qwen27b-tp3-long-q8` (`arm-cc.diff.txt`: port and stock power only, so
262,144 tokens a session, `prefix-cache-ttl` as shipped), tools limited to Read, Grep and Glob, one `claude -p`
call at a time continued with `--continue`, 11:19-11:24 AEDT. The client's default reasoning effort `high` is refused by
this model's chat template (HTTP 400: it takes low, medium and xhigh), so the session ran with `--effort medium`. That 400 is a server defect, not a setting to avoid (owner direction, relayed by the
lead): the template accepts only xhigh, medium and low, and the engine's `reasoning-effort-map` key maps the client's `high`; the
shipped configs now carry the map. This session was also run at the default context, not 256K, so it is to be redone (RSC21 note). Prompt
and cached tokens are the server's prefix-cache counters before and after each call (`cc-summary.json`); one call may
make several model requests.

| Turn | Pause before | Model requests | Prompt tokens | Cached | Wall time |
|---|---|---|---|---|---|
| 1 read a file and explain | - | 3 | 15,381 | 0 | 11.6 s |
| 2 follow-up question | 0 | 1 | 8,513 | 48% | 7.5 s |
| 3 read 300 lines | 0 | 3 | 33,949 | 68% | 18.1 s |
| 4 grep and summarize | 0 | 7 | 54,101 | 81% | 20.4 s |
| 5 follow-up | 90 s | 3 | 47,682 | 80% | 46.3 s |
| 6 read 250 lines | 0 | 3 | 89,014 | 90% | 27.3 s |
| 7 recall the first request | 0 | 1 | 34,800 | 93% | 2.5 s |

All seven calls finished without an API error and the server stopped cleanly. After the 90 s pause the history was still
reused (80%). The last turn answered what was asked first, so the earlier context was intact. Turn 5 took longer than its size suggests; no cause was examined. Cached counts are in whole
blocks and include requests inside a turn, so they do not separate a resumed turn from the turn's own tool loop. One
short session; no claim about long sessions, the tier, or any other client.

## Overlapping builds

The lead ran incremental serving builds and tests about 10:56-10:58 and 11:13-11:15 AEDT while this lease was held. The
results above rest on cached-token counts and reply ids, not timing; no arm was rerun for it. Treat turn times in those
windows (the 8-prompt row and the end of the installed run) as approximate.
