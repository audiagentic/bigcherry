# rad0098_explicit_rank_arch

**Status:** untested
**Plan item:** RUM38

## Summary

Radiance 2.6.0's fleet requires every tensor-parallel group to share one GPU architecture, at four sites: the choice of cards, the card count a parked model may return to, reload validation and startup validation. A model that names its ranks (`--rank-devices`, admitted by rad0016) is exempt: its cards are one group, as before 2.6.0. A model without an explicit rank list keeps the rule and its messages.

## Outcome

Host-tested only (patch mechanics and a syntax check of the composed fleet source). Needs rad0016. The mixed worlds (two RX 7900 XTX with an R9700, `qwen27b-tp3-q8` and the production layouts) start again; Gate E on a card is the qualification.
