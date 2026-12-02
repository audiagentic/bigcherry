# RSC30 reply stability and full-size RAM cache drivers

Plan item: RSC30
Status: concluded (drivers kept because the evidence cites them)
Owner: RSC30 team
Question state: answered (reply stability); open (soak, attribution)

## Question

Do identical temperature-0 requests give identical replies on the mixed-card TP3 config with the host KV tier off, which card
setting changes that, and does a restore at full size give the same replies as the uncached path? Evidence:
`docs/evidence/2026-12-02-rsc30-reply-stability/README.md` and `docs/evidence/2026-12-02-rsc30-ram-cache-fullsize/README.md`.

## Inputs

Nothing here has built-in sizes or settings: every value is an argument or an environment variable.

| Variable | Meaning |
|---|---|
| `BUILD` | the build folder (holds `bin/radiance` and `radiance_home/bin/bc-serve`) |
| `RUNS` | the folder run output goes to (outside the repository; `artifacts/lab/rsc30-reply-stability/`) |
| `CONFIGS` | a folder with the named config `qwen27b-tp3-long-q8.yaml` (a copy of the shipped one) |
| `ARMS` | where the arm YAMLs are (see `make-arms.py`; default: this folder) |
| `MODEL_ROOT`, `BC_WORK_ROOT` | the model store and the work root (as for `bc-serve`) |
| `REPO_ROOT` | the repository root (the drivers import `bigcherry.bench`, run with `PYTHONPATH=tools`) |
| `FREE_GATE_MIB` | MemFree (MiB) `guard.py` requires before a start: the plan's pinned memory, host KV and the headroom to be kept |
| `CORPUS` | the text the recall and restore drivers cut their prompts from (a frozen documentation blob; the evidence run used one with sha256 prefix c939d4a8) |
| `PROD`, `RELEASE` | the production-release run only: its config folder with `release.sha256`, and the installed release folder |

Runs take the `gpu` lease (`agent-lease acquire gpu ...`) and the scripts check power before every start (`powercheck.sh`).

## Drivers

| File | Purpose | Command line used |
|---|---|---|
| `repeat.py` | six conversations of 40,000 tokens, six turns each, one request at a time, two identical passes after `/reset_prefix_cache`; every turn compared between passes and with a reference run; `REPEAT_PASSES=A` runs pass A only | `python3 repeat.py $BUILD ARM.yaml $RUNS/NAME 40 [$RUNS/REFERENCE]` |
| `run-one.sh` | one `repeat.py` run under its own lease and the swap guard | `run-one.sh $BUILD NAME ARM.yaml off [REFERENCE]` |
| `run-series5.sh` | five starts of one arm, stopping unless the engine log shows the intended per-card power and the serve log the apply line | `run-series5.sh NAME ARM.yaml XTX_MV "cap 210 W voltage offset -100 mV" "vddgfx_offset_mv=-100"` |
| `sstart.sh`, `series.sh` | one full-driver start against the stock reference (`analyze_start.py` adds a row); a series interleaves stock (S), known-bad controls (K) and candidates (C) so the controls show whether the screen detected | `series.sh TAG CAND_ARM.yaml "cap 210 W voltage offset -85 mV" "vddgfx_offset_mv=-85" 10` |
| `slim.py`, `run-slim.sh` | a subset of the first pass's requests (`ORDER`, `--base` tokens, `+` for concurrent conversations), each reply compared as it arrives; `REF=none` records a reference | `run-slim.sh NAME ARM.yaml 5 "t1:0,1,2,3,4,5;t2:0,2,5" 0 "cap 210 W voltage offset -100 mV" "vddgfx_offset_mv=-100"` |
| `analyze_repeat.py`, `variants.py`, `analyze_start.py` | offline comparison of replies (`replies.jsonl`) against a reference: differing turns, first differing token, the alternatives a turn takes | `python3 analyze_repeat.py RUN...` (reads the folder in its first line) |
| `exact2.py`, `run-exact2.sh` | restore correctness: six conversations, push-out by long competitors, a precondition that each latest session is off the card, returns compared with a tier-off reference at equal cached counts | `run-exact2.sh NAME ARM.yaml notier\|tier KV_MIB` |
| `recall/` | planted-fact recall (a date, a setting, an identifier at 5%, 50% and 95% of each conversation) in raw and chat modes, scored right / near / wrong / invalid; `run-prod.sh` runs the installed release with its own config | `recall/run-prod.sh NAME raw,chat TTL [REFERENCE] [CONVERSATIONS]` |
| `guard.py` | runs a command while sampling host memory; stops the server with `bc-serve stop` if the host swaps out more than 64 MiB; refuses to start below `FREE_GATE_MIB` | `python3 guard.py LOG "RUNDIR_GLOB" BC_SERVE -- COMMAND` |
| `sampler.py`, `slim-wrap.sh` | read-only board watts, gfx clock and temperatures per card (amd-smi) beside a command; summary mean/peak | `slim-wrap.sh PREFIX COMMAND...` |
| `powercheck.sh` | read-only: each card's power cap against its default and the voltage offset; exit 1 unless all are stock | `bash powercheck.sh` |
| `make-arms.py` | the full-pool arms (tier off, overlap, overlap with verify all) from the shipped config | `python3 make-arms.py HOST_KV_MIB` |

The reuse-pressure workload the B D D B comparison used is the `reuse-pressure-72` entry of `tools/bigcherry/bench/workloads.toml`
(run with `bigcherry workload measure reuse-pressure-72 ...`).

## Outputs

Per run: `replies.jsonl` (prompt hash, cached count, reply tokens per request), `snapshots.jsonl`, `compare*.jsonl`, the server folder
(engine log, `serve.log`), `*.mem` (host memory samples) and `*.power` (the power check). Nothing is written to the repository.

## Runtime

GPU required: yes (leased). Real compilation required: no. Mutates canonical BigCherry state: the managed start applies the config's
power profile and restores it at stop; the drivers never write power settings.

## Safety

- Never imported by `bigcherry`, tests or maintained analysis.
- Power is written only by `bc-serve` at start and restored by its stop; `sampler.py` and `powercheck.sh` only read.
- A series stops at the first start whose engine log does not show the intended power; no retry before reporting.

## Disposition

Concluded lab: the reply-stability question is answered in the evidence page (the R9700 efficient undervolt); what would reopen it is
a kernel- or step-level probe that names the failing operation (not built). Keep until the soak and attribution runs of RSC30 have
used the drivers, then delete or graduate the repeat/restore drivers into maintained workload code.
