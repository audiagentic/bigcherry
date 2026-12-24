# rad0136_prefill_loan_return

**Status:** untested
**Plan item:** RUM76

## Summary

A lone long prompt takes lent KV memory back as it grows, not all at once when it is admitted.

## Outcome

Card evidence is being collected.

## Detail

Radiance 2.13.0 takes the KV memory lent to experts back for the whole prompt at admission, to avoid draining the pipeline once per chunk. The call takes back about twice the prompt's need, and the loan may not grow again while a prompt runs, so the lent experts stay off the card for the whole prefill. On `qwen4-tp2-xtx-iq8r` a 64,399-token prompt staged 29.7 GiB a rank against 7.1 GiB on 2.12.1. The patch removes the admission call.
