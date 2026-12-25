# rad0136_prefill_loan_return

## Summary

A lone long prompt takes lent KV memory back as it grows, not all at once when it is admitted.

## Outcome

Validated on the promotion evidence below.

## Detail

See [the summary](SUMMARY.md).

### Promotion record

Tier: profile-evidence

Model: qwen4-tp2-xtx-iq8r, flashnext-r9700 and qwen4-r9700-iq4r; stock 2.13.0 against the patched build, and 2.12.1 for the 8-client runs.
Mechanics: the scheduler test a_lone_long_prompt_takes_no_reclaim_for_the_whole_prompt_at_admission passes with the patch and fails with upstream's call put back.
Activation: 64K prompt on qwen4-tp2-xtx-iq8r stages 7.07 GiB per card against 29.7 GiB on stock 2.13.0.
Identity: not applicable; the patch changes when lent KV memory is returned, not what a kernel computes. No faults or NaN in any run. Reply quality not measured.
A/B: 256K prompt on qwen4-tp2-xtx-iq8r 50.91/50.95 s against 62.99/63.46 s; 128K prompt on flashnext-r9700 710 s against 788 s; 8 clients on flashnext-r9700 waves 6-10 91.0 tok/s against 90.6 stock and 74.9/74.5 on 2.12.1, with an earlier pair at 88.0 against 92.4 (a loss of up to 5 % against stock is not excluded); qwen4-r9700-iq4r 8 clients level with 2.12.1. docs/evidence/2026-12-25-rum76-prefill-loan-return/README.md
