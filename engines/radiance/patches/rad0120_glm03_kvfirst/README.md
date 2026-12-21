# rad0120_glm03_kvfirst

## Summary

`--tp-ownership` takes `kvfirst=`, each rank's first KV head, so two ranks can hold the same head and split its query group. Needed for Muse Glimmer (two KV heads) over three cards.

## Outcome

Validated on the promotion evidence below.

## Detail

See SUMMARY.md and the module docstring of patch.py. Design: docs/design/glimmer15-tp3-copied-kv-head.md section 3.

### Promotion record

Tier: profile-evidence

Model: Muse Glimmer 1.5 30B IQ8R TP3 (two XTX plus R9700), uneven ownership kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120
Mechanics: Applies to a clean v2.11.0 tree on the serving chain with the GLM03 kvfirst package; patch-lint clean; built (lane radiance:stock:linux-radiance with the glm04-museglimmer experiment) and served on gfx1100 x2 plus gfx1201; bc-serve native admission passes.
Activation: The plugin takes --tp-ownership only when a config sets it (opt-in): the TP3 config starts in 30 s and declares 8.06 sessions of 262144 tokens, per-rank weights 10.60 GiB on the XTX ranks; a config without tp-ownership is not affected.
Identity: Greedy 8-stream check against single-stream texts diverges only at near-ties (margins 0.0002-0.106, tokens 6-37), as the TP2 control does (5/8 vs 5/8 at margins 0.002-0.048); 3 of 8 single-stream texts byte-identical to TP2, the rest coherent; 6/6 tool-call cases with no leak; needle found at 32K, 128K and in a 260,116-token session; image and video prompts answered; 0 GPU faults. No KLD against the TP2 control yet (owner's reference pending).
A/B: TP3 against TP2 on the same chain, stock power: decode one stream 206 vs 193 tok/s (no drafter 53.8 vs 47); prefill 32K 1672 vs 1530 tok/s, 128K 1739 vs 1363; a 260K-token session in 221.6 s vs 299 s.
No-regression: Not run on a card for TP2 Glimmer or the Qwen 27B TP3 with this build; both set no kvfirst, and the 27B TP3 ownership path is shared code, so Gate E on the release must include them.
