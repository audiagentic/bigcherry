# rad0142_draft_window_default promotion evidence

# rad0142_draft_window_default promotion evidence

Model: qwen4-tp2-xtx-iq8r-r9700-helper (the layout leaves checkpoint-draft-window out): one start with a prefix hit.
Model: flashnext-4gpu-bf16i8 (no block drafter window that only this option keeps): one start.
Mechanics: lane build of main 271a2af2c with the experiment rsc59-draft-window; component tests pass. The setting is decided before the first memory probe, and a stated value is left alone.
Activation: qwen4: --checkpoint-draft-window on [auto], the drafter window is 5.12 MiB of 36.73 MiB a slot on rank 0, the second turn had 15296 of 15362 prompt tokens cached with no draft refill. flashnext: off [auto].
Identity: known answers right (1 of 1 long, 1 of 1 short) and no faults on both starts. The patch changes a setting's default; no kernel changes.
A/B: no speed was compared. The hit shows the slot restores, not what a refill would have cost. Every production layout with such a drafter already states the setting, so none changes.
