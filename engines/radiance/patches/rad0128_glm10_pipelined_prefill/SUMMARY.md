# rad0128_glm10_pipelined_prefill

**Status:** validated
**Plan item:** GLM10

## Summary

Adds the full two-piece Muse Glimmer prefill schedule, including the embedding, attention and FFN collectives.
Preserves per-group KV coordinates, combined mixed attention launches and the serial block-boundary arithmetic.

## Outcome

The serving recipe includes the pipeline. GLM15 added packed KV support on the two GQA8 ranks of the uneven three-card split. The scheduling fixture checks all three ranks with both packed and int8 KV. The [original GLM10 results](../../../../docs/evidence/2026-12-22-glm10-pipelined-prefill/) predate this extension.

## Detail

- Wide prefill steps run as two pieces: each attention, feed-forward and embedding all-reduce runs at overlap 1 on the second lane beside the other piece's compute; post-norm, residual add and the next pre-norm keep the serial order.
- A single prefill splits inside the sequence; several prefills split between whole sequences; a mixed step keeps its decode rows in the first piece.
- Sliding-window layers read their context end from kv_len_trim per KV group, because a window group's seqused is table-relative.
- Steps with drafter rows, a checkpoint cut, media, a piece under 64 rows or a lossy wire stay serial.
