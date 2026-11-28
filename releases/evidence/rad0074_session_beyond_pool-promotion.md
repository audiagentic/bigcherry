# rad0074_session_beyond_pool promotion evidence

Model: Qwen3.8 27B iq8r fp8 DFlash2 (qwen27b-tp3 long settings: two gfx1100 and one gfx1201)
Mechanics: tools/tests/patch/test_radiance_rad0074.py; patch-lint adds nothing; managed lane build with experiment session-beyond-pool and component-tests PASS.
Activation: docs/evidence/2026-11-29-rsc17-large-sessions/README.md: the candidate printed one kv capacity line per rank and the pool line at max-model-len 1048576, 1400000 and 2097152, and bc-serve repeated them at running.
Identity: start-up log lines only: no step, kernel, allocation or sampling code changes.
A/B: not run for this patch: it adds start-up log lines and no per-step work.
