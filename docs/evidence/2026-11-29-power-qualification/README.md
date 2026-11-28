# Efficient power: qualifying start on bc-radiance 2030.6.0, and the detached-start restore failure

2026-11-29. `qwen27b-tp3-q8` on two XTX (gfx1100) and one R9700 (gfx1201), under a gpu lease, with
`--allow-power-apply --qualify-power`, `--work-root` equal to `BC_WORK_ROOT`. The owner approved the power writes. Card
controls were read from sysfs before, while serving and after each attempt; a fourth card (gfx1030, not in the config)
read the same throughout.

## Controls

| Card | before and after | while serving |
|---|---|---|
| XTX 1 | sclk max 2935 MHz, vddgfx 0 mV | 2700 MHz, -125 mV |
| XTX 2 | sclk max 3010 MHz, vddgfx 0 mV | 2700 MHz, -125 mV |
| R9700 | cap 300 W, sclk offset 0 MHz, vddgfx 0 mV | 210 W, -300 MHz, -125 mV |

## Detached `start` (failed)

`bc-serve start` reached running with the settings applied. `bc-serve stop` failed with `power_hook restore callback
failed; keep journal: owner no longer holds GPU lease`: the detached owner is no longer a descendant of the lease's
process once `start` returns. The cards stayed tuned; `bc-serve power-recover` under a new lease restored them, and the
reading afterwards equalled the one before.

Since then: an owner that `start` detached refuses a plan that applies, before any journal or write, and names the
foreground form. An observing or stock plan serves detached as before.

## Foreground `serve` as the lease's command (qualified)

`agent-lease acquire gpu ... -- bc-serve serve ...` reached running and `bc-serve stop` returned 0. The receipt records
the transaction as restored, with the three cards applied and restored, and all four cards read as before the start.
Only the start canary ran; no chat request was served.

Receipts belong to a work root. A start with another work root holds none, so an applying config is refused there. Gate E
and the profiling script therefore serve an arm copy of the config at stock power.

## Stored-plan replay (fixed)

The start after an applying run reported `stored plan not replayable ... power profile efficient is not in
engines/radiance/power-profiles.yaml` and measured again from the stored measurement. Live S8 requalification passed
the stored profile's name without its rules. It sizes memory only, so it now asks for no profile; the stored-replay test
replays a plan of a non-stock profile, and fails with that message without the change.

## The qualifying runs' config copy was not read

Both attempts passed a copy of the config under its shipped name with `--configs`. The release's own `NAME.yaml` was
served: the first attempt's owner reported port 36080 while its script called the copy's port. The code searched the
release before `--configs`, and never read `BIGCHERRY_CONFIGS` inside a release, against `docs/reference/build/RELEASES.md`
(explicit arguments and environment keep precedence). Fixed: `--configs`, else `BIGCHERRY_CONFIGS`, override the
release's file of the same name, with a unit test. The power values above are therefore the shipped config's.

Scripts and surviving run folders were checked for the same trap on an installed release. Gate E, fn-profile, the
Flash-Next parity and power baseline scripts, and the CLI's native arms pass `--native-config`; the other copies found
either did too or had a name the release does not ship. Run folders already deleted could not be checked.

