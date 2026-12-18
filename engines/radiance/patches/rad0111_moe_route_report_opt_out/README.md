# rad0111_moe_route_report_opt_out

## Summary

A flag on the MoeQ block config that turns the end-of-step routing report off. Default on, so every existing caller is unchanged.

## Outcome

Untested. The remote-MoE helper executor clears it behind an environment switch for an A/B; no result yet.

## Detail

Why: `rad_route_report` ends every MoeQ step and the core flushes the reported rows to a pinned host bank with a copy and an event on the compute stream. A caller that keeps its own counts and has no heat engine reading that bank pays the copy every step, and the copy into host memory waits for in-flight link writes. The opt-out removes both for such a caller.

Upstream shape: one config field (default on) and one early return; nothing consumer-specific.

### Promotion record

Tier: profile-evidence

# RUM26 rad0111 qualification, 18 Dec 2026
Model: Qwen4-35B-A3B IQ8R, TP2 XTX plus R9700 native helper (1 GiB).
Model: Qwen3.8-Flash-Next W4NL64, R9700 plus XTX pair and 6900 XT helpers.
Mechanics: pinned 2.9.0; PR 3160 all checks passed, merged bae58a933; PR 3104 full CI passed at 2abc6343c.
Activation: same-binary 1029dce018b8 (608d438ad) with rad0111 compiled, helper PID environment observed N4NOREPORT absent in A and 1 in B, native expert marker both. Flag only changes route_report early return.
Identity: IQ8R three replies exact in same-binary and isolated 3160 build comparisons; integrated N4 IQ8R and IQR exact. Flash-Next N4 differs by gather rounding; owner-approved KLD floor identical mean 0.05627 over 8240 positions, not token identity.
A/B: same binary IQ8R 11.32/11.35 ms/step, TTFT 5.275/5.275s. Isolated PR3160 vs 2090.30.12 11.35/11.33 ms, 5.274/5.283s. Prior N4 W4 flag A/B median 21.86/21.63 ms (PR3160).
No-regression: N4 integrated W4 21.293/21.290 ms; IQ8R 11.36/11.37; IQR 20.72/20.36. Single pair on each Qwen4 format; no A/A floor, IQ2 fit or production release qualification. Main callers retain default reporting.
Raw runs: node/rad0111-samebinary-iq8r-20261218, rad0111-resume-iq8r-20261218, n4-resume-iq8r-20261218, n4-resume-iqr2-20261218, n4final/ab2, n4kld/out. PRs 3104 and 3160 contain details.
