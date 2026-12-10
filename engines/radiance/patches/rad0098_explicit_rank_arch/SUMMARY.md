# rad0098_explicit_rank_arch

**Status:** validated
**Plan item:** RUM38

## Summary

Radiance 2.6.0's fleet requires every tensor-parallel group to share one GPU architecture, at five sites: the choice of cards, the card count a parked model may return to, the room plan, reload validation and startup validation. A model whose own config names its cards (`models.NAME.cards`, used in the listed order) or its ranks (`--rank-devices`, admitted by rad0016) is exempt, as before 2.6.0. Only a model that names neither, so the planner must choose, keeps the one-architecture rule.

## Outcome

Host-tested only: patch mechanics, a syntax check of the composed fleet source, and a harness that runs the patch's own grouping code on the three config shapes. Needs rad0016. The mixed worlds (two RX 7900 XTX with an R9700) start again; Gate E on a card is the qualification.

## Detail

Cards of different architectures chosen from a `cards:` list reach the engine through rad0016's explicit rank path (the fleet fills `rank_devices` from the chosen cards), so each rank loads its own architecture's code. Nothing keys on a model name, an architecture name or a card type. A config field that allows mixed architectures when the planner chooses is a follow-up (it needs the serving contract).
