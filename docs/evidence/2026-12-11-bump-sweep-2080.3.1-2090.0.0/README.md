# bump-sweep bc-radiance-2080.3.1 -> bc-radiance-2090.0.0

| workload | metric | bc-radiance-2080.3.1 | bc-radiance-2090.0.0 | delta | noise band | verdict |
|---|---|---:|---:|---:|---|---|
| `decode-1stream` | decode_engine_tps (tok/s) | 201.0 | 200.717 | -0.284 (-0.14%) | 2.2 tok/s | inside noise |
| `cold-8k-ttft` | ttft_ms (ms) | 3006.56 | 3016.22 | +9.66 (+0.32%) | 5% | inside noise |
| `decode-multiprompt-1stream` | decode_ms_per_step (ms/step) | 13.506 | 13.416 | -0.09 (-0.67%) | 0.5% | better |

Verdicts are plain readings against the stated noise band, never a gate. Slots ran A B B A (old new new old); a group whose first pair was inside the band skipped its second pair.

Setup: OLD bc-radiance-2080.3.1 (archive c32d78a7), NEW bc-radiance-2090.0.0 (archive 4a073fd3), both bc-release installed; stock power; `<work-root>` plan store shared; Qwen4 arm with the derived heat of the work-root store. 27b = qwen27b-tp3-q8. Qwen4 per-slot ms/step (old new new old): 13.514, 13.424, 13.407, 13.497. The 27B second pair was skipped (first pair inside both bands). Qwen4 improvement 0.67% is just outside the 0.5% build-to-build band; read it as flat-to-slightly-faster, not a claimed gain.
