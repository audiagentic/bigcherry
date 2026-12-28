# rad0074_session_beyond_pool

## Summary

BigCherry no longer refuses a start whose KV pool is smaller than one `--max-model-len` session (admission change in
`components/serving`, rad0011). The engine already refuses a prompt the pool cannot hold, with a context-length error
that names the figure, and fails a reply that outgrows it with `kv_exhausted`. This patch adds the figure to size
`max-model-len` from: after the carve, one `kv capacity:` line per rank with the tokens and bytes of its KV cache, and
one line for the pool as a whole: the most one session can hold when that is below `--max-model-len`, else how many
such sessions it holds. `bc-serve` repeats these lines when the session reaches `running`.

## Outcome

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: Qwen3.8 27B iq8r fp8 DFlash2 (qwen27b-tp3 long settings: two gfx1100 and one gfx1201)
Mechanics: engines/radiance/patches/rad0074_session_beyond_pool/tests/test_radiance_rad0074.py; patch-lint adds nothing; managed lane build with experiment session-beyond-pool and component-tests PASS.
Activation: docs/evidence/2026-11-29-rsc17-large-sessions/README.md: the candidate printed one kv capacity line per rank and the pool line at max-model-len 1048576, 1400000 and 2097152, and bc-serve repeated them at running.
Identity: start-up log lines only: no step, kernel, allocation or sampling code changes.
A/B: not run for this patch: it adds start-up log lines and no per-step work.

RSC55 adds a startup snapshot to hardware.run. Expert counts and bytes come
from each rank's placement units before serving begins. The host pool is the
rank's actual pinned allocation, and KV bytes are summed over carved groups.
The most any rank streams remains a separate engine figure.

rad0130 supplies two KV prices after resolving the session length. Each uses
that rank's paged planner with fixed groups included. A missing price cannot
prove a fit. The weights cost includes mover spares and rounds up to whole
MiB. Only a spill that can be eliminated on every rank while preserving the
requested pool raises the experts-from-host warning. A larger stated shared
cache that prevents this is reported separately.
