# rad0141_qsa_score_windows

## Summary

The sparse-attention score table of Qwen4 and Flash-Next is 256 rows tall instead of a whole step.

## Outcome

Not promoted. The card checks of RSC48 (memory, same output, speed, maximum length) come first.

## Detail

See [the summary](SUMMARY.md). The host tests are in the patch: `qsa_windows_select_what_one_launch_selects` and
`qsa_history_pass_wider_than_the_plane_is_not_recorded` in `tests/arch_test.cpp`. The first runs every score and select
launch through `libref.so` under `RADIANCE_HOME` and fails as a missing artifact without it.
