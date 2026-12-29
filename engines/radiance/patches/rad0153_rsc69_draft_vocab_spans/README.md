# Unequal draft vocabulary spans

The packed two-bit draft head uses 16-row tiles. The sharding decision now checks that the entire vocabulary split consists of nonempty whole tiles and that each rank's local width and offset match the canonical vocabulary partition. Codes and scales use the same explicit span wherever the split has unequal widths. The candidate gather and merge carry global token IDs, including when the final rank owns fewer rows.

The DFlash1 F32-logit head gathers the fixed-size candidate pairs for unequal spans. Its full-logit gather still serves even spans.

The rule also serves Mistral MTP. An uneven world whose vocabulary fits whole tiles can keep its Q2 head in auto mode and rerank the merged candidates against the exact head. Other worlds use the existing eligibility checks. DFlash2 reports a coarse head without exact candidate rescoring on rank zero.

The initial experiment is `rsc69-draft-vocab`. RSC69 checks the declared spans, the exact rerank and merged shortlist, and graph equivalence on the current production layouts before a served comparison.
