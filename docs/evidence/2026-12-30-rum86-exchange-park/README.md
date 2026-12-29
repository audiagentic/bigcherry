# RUM86: exchange memory of a parked model (rad0150), 30 December 2026

One engine with two models in one `exclusive` group: the production 27B (`qwen27b-tp3-long-q8`, XTX, XTX, R9700) and
Qwen4-35B. Release 2140.0.0 against the same source with rad0150 (the former `exchange-park` experiment).

## Exchange memory while the 27B is parked

| | release 2140.0.0 | with rad0150 |
|---|---:|---:|
| engine log, "parked all-reduce scratch" freed | 24.35 MiB | 36.53 MiB |
| R9700 still counted to the 27B, bytes | 467505520 | 454738288 |
| each XTX still counted to the 27B, bytes | 1191800840 | 1191800840 |

R9700 memory in use from the driver, MiB, 27B loaded -> parked by hand:

| Build | Run | Before | Parked |
|---|---|---:|---:|
| release 2140.0.0 | first | 24050 | 24050 |
| release 2140.0.0 | second | 24056 | 24056 |
| rad0150 | first | 24050 | 24038 |
| rad0150 | second, third, fourth | 24056 | 24044 |

Greedy answers were identical before a park and after the resume on both builds. No GPU fault in any run.

## Not shown

A switch away and back with the second model running. It never loaded: two small test models are refused by these
kernels, and Qwen4 found no room after the 27B had been loaded. For that path rad0150 is promoted on a reading of the
2.14.0 source, not on a measurement.

## The 27B does not resume after Qwen4 is refused (both builds)

After Qwen4's load was refused, the parked 27B could not resume ("needs 17831 MiB on card 0, and at most 5838 MiB can be
made free there"); the engine unloaded it and loaded it fresh. Release 2140.0.0 and the rad0150 build printed the same
figures, so rad0150 is not the cause. Production layouts hold one model each.

No speed or quality run: rad0150 is host code outside the decode and prefill steps.
