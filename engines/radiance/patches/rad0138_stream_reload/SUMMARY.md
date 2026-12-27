# rad0138_stream_reload

**Status:** validated
**Plan item:** RSC57

## Summary

On a card the driver runs without MES, a program can have a stream queue reloaded, and a host wait that sees no queue advance reloads once before it reports.

## Outcome

With four small lanes the build without the reload stalled in every 4 and 8 client decode run and its engine exited; with it, none did, and 12 of 12 starts answered. With the shipped one small lane, decode at 1, 4 and 8 clients is within 1 % of stock and no net reload occurred. Record: `docs/planning/completed/run-serving-configuration/RSC57.md`.

## Detail

A compute queue of an RX 6900 XT that had been empty for a while did not start its next packets; a new packet did not wake it and a reload did. Why is not known, nor what ends an untreated stall after about 30 s. The reload relies on ROCr calling UpdateQueue for an unchanged priority.
