# rad0136_prefill_loan_return

**Status:** validated
**Plan item:** RUM76

## Summary

A lone long prompt takes lent KV memory back as it grows, not all at once when it is admitted.

## Outcome

Measured on 2.13.0: a 256K prompt on `qwen4-tp2-xtx-iq8r` reads in 50.9 s against 63.0-63.5 s, and a 128K prompt on `flashnext-r9700` in 710 s against 788 s. 8-client decode after long prompts is not slower than 2.12.1, and between 5 % lower than and level with stock 2.13.0 (two 10-wave pairs). Not yet promoted. Records: `docs/evidence/2026-12-25-rum76-prefill-loan-return/README.md`.

## Detail

Radiance 2.13.0 takes the KV memory lent to experts back for the whole prompt at admission, to avoid draining the pipeline once per chunk. The call takes back about twice the prompt's need, and the loan may not grow again while a prompt runs, so the lent experts stay off the card for the whole prefill. On `qwen4-tp2-xtx-iq8r` a 64,399-token prompt staged 29.7 GiB a rank against 7.1 GiB on 2.12.1. The patch removes the admission call.
