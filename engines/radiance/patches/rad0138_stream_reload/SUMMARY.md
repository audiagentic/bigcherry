# rad0138_stream_reload

**Status:** untested
**Plan item:** RSC57

## Summary

On a card the driver runs without MES, a program can have a stream queue reloaded, and a host wait that sees no queue advance reloads once before it reports.

## Outcome

With the reload at each park of a small helper lane, 100 parks left no request unstarted; without it, every odd park did (50 of 100).

## Detail

A compute queue of an RX 6900 XT that had been empty for a while did not start its next packets; a new packet did not wake it and a reload did. Why is not known, nor what ends an untreated stall after about 30 s. The reload relies on ROCr calling UpdateQueue for an unchanged priority.
