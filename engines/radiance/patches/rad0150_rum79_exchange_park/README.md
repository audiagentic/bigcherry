# rad0150_rum79_exchange_park

## Summary

Park and restore exchange scratch across every provider used by an engine. On a failed restore, return earlier providers to the parked state before retrying.

## Outcome

Validated on the promotion evidence below.

## Detail

### Promotion record

Tier: profile-evidence

Model: qwen27b-tp3-long-q8
Mechanics: Host tests exercise the park, count and restore hooks of two exchange libraries and the rollback when one cannot restore.
Activation: Parking the three-card 27B in a two-model engine logged 36.53 MiB of exchange scratch freed with the patch and 24.35 MiB with release 2140.0.0, and the R9700 held 12.18 MiB less while parked.
Identity: Greedy answers were identical before a park and after the resume, on both builds. A switch away and back with the second model running was not shown (it never loaded); that path is argued from the source, not measured.
A/B: R9700 memory in use, MiB, 27B loaded to parked: release 24050 to 24050 and 24056 to 24056; with the patch 24050 to 24038 and 24056 to 24044 in three further runs. No speed or quality run: host code outside the decode and prefill steps.
