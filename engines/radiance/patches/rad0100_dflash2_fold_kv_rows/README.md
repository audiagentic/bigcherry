# rad0100_dflash2_fold_kv_rows

**Status:** untested
**Plan item:** RUM38

## Summary

The DFlash2 block folds norm, rotary and cache store at head_dim 128 only for a bf16 or int8 cache, the dtypes that have a fused row there. Other caches keep the chain (Radiance 2.5.0 behaviour).

## Outcome

Experimental until promoted; host-tested with a card-free bump guard. Gate E on the release carrying it is the qualification.

## Detail

`test_rad0100_dflash2_fold_kv_rows.py`: applies, replays, refuses missing, duplicated and drifted anchors; and the guard parses the pinned `qkv_norm_rope_kv_store` row constraints (libgeneric) and the composed `fold_shape` expression, and requires every (head_dim, KV dtype) that folds to have a row. A new upstream fold shape without a row fails the bump here instead of at an engine start.
