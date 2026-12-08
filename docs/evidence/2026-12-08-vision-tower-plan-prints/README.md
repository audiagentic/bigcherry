# Vision tower in the plan: 27B tp3 long configs (2026-12-08)

Runtime: installed bc-radiance 2060.0.4. Cards 0, 1, 2 (leased `gpu0,gpu1,gpu2`, 15 minutes at most per arm). Each arm started the shipped config
with `bc-serve start`, read the engine's plan lines and stopped; no request was served. "no tower" adds `mm-max-patches: 0` to the model block.

| config | arm | KV capacity (tokens, all ranks) | sessions of max-model-len 262144 | tower a rank |
|---|---|---|---|---|
| qwen27b-tp3-long-q8 | default | 940,672 (11.89 / 11.89 / 22.64 GiB) | 3.59 | 879.19 MiB vram |
| qwen27b-tp3-long-q8 | mm-max-patches 0 | 982,768 | 3.75 | none |
| qwen27b-tp3-long-q6bc | default | 991,920 (12.49 / 12.49 / 23.84 GiB) | 3.78 | 879.19 MiB vram |
| qwen27b-tp3-long-q6bc | mm-max-patches 0 | 1,033,968 | 3.94 | none |
| qwen27b-tp3-long-q4bc | default | 1,045,040 (13.11 / 13.11 / 25.08 GiB) | 3.99 | 879.19 MiB vram |
| qwen27b-tp3-long-q4bc | mm-max-patches 0 | 1,087,040 | 4.15 | none |

Media staging with the tower: 20 MiB a rank for a step plus 48.27 MiB for an encoder pass of up to 16384 patches.

Result: every long config fits max-model-len (262,144) with the tower resident, and the tower costs about 4.5% of KV (42 to 42.1 k tokens).
No layout needs `vision-tower-placement: ram` or `mm-max-patches: 0` to fit. Dropping the tower buys a fraction of a session.

Finding (not fixed): the first start of a no-tower arm after a default arm of the same model failed closed: "stored plan carried (changed since it was stored:
effective_values, file:native_yaml; measurement reused ...)", then the engine refused with `BC_CFG_PLAN_MISMATCH ... VRAM statics: live 10435420160 bytes
differ from the planned 11357315072 bytes` (the 879.19 MiB tower). The failed start removed the stored entry and the next start measured again and served the plan.
So changing `mm-max-patches` is not part of what invalidates a stored plan: an operator flipping it meets one failed start.
