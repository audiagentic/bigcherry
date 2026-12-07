# rad0100_dflash2_fold_kv_rows promotion evidence

Model: Qwen3.8-27B IQ8R with the DFlash2 drafter (.rad), qwen27b-tp3-q8 over two RX 7900 XTX and an R9700; the drafter's E4M3 KV cache at head_dim 128 is the refused band.
Mechanics: patch tests (apply, replay, atomic refusal of missing, duplicated and drifted anchors) and the card-free bump guard that evaluates the composed fold_shape against the pinned qkv_norm_rope_kv_store row constraint tables (unpatched 2.6.0 reproduces the refusal at head_dim 128 with fp8_e4m3; patched has no fold without a row), plus patch-lint.
Activation: for a bf16 or int8 cache at head_dim 128 and for head_dim 256-512 the fold is asked exactly as in 2.6.0; for any other cache dtype at head_dim 128 the unfused chain serves it, as in Radiance 2.5.0. NOT demonstrated on a card yet; the Gate E qwen27b-tp3-q8 start on the release carrying it is the check.
Identity: unchanged behaviour wherever the fold is still asked (same expression); where it is dropped the chain is the 2.5.0 path. No identity run exists.
A/B: none. Promoted at the owner's direction (2026-12-07, rad0083 precedent) with the release gate (Gate E qwen27b-tp3-q8 must start) in place of an on-card A/B; the owner accepts the risk.
