# rad0120_glm03_kvfirst

**Status:** validated
**Plan item:** GLM03

## Summary

`--tp-ownership` takes `kvfirst=`, each rank's first KV head, so two ranks can hold the same head and split its query group. Needed for Muse Glimmer (two KV heads) over three cards.

## Outcome

Card-free: every malformed spec is refused with its reason and specs without `kvfirst` split as before. No engine run yet; no plugin uses a copied head until GLM04.

## Detail

- Requires rad0018 and rad0019. With `kvfirst`, `q` is required and the `kv` shares may sum to more than the model's KV heads.
- A DFlash2 drafter under a copied head is refused until GLM04 scales it from the query split.
- The design's `emb` key (GLM08) is not included.
