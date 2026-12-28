# rad0017_vtp14_n3_shared_rendezvous

**Status:** validated
**Plan item:** VTP14

Scope: the engine's part of the rendezvous that the ranks of a group with two GPU architectures need. Without it, such a
group hangs in declare; that was reproduced on cards for TP2.

## Summary

One named slot per tensor-parallel group in the engine, so ranks that run different exchange libraries meet at one barrier. A
failed share or a timeout poisons the rendezvous and fails fast with the reason. The libraries' part is in
`components/kernel-shared/exchange`.

## Outcome

In production in every layout with ranks of two GPU architectures.

## Detail

See README.md and docs/planning/completed/run-dense-27b-virtual-tp/VTP14.md.
