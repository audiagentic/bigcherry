# rad0137_helper_code_preload

## Summary

A program can load the code of its own kernels before the first launch; the Radiance helper does so before its lanes wait.

## Outcome

In `serving-core` (#3767). Figures: [SUMMARY.md](SUMMARY.md).

## Detail

See [the summary](SUMMARY.md).

### Promotion record

Tier: profile-evidence

Model: flashnext-4gpu (RX 6900 XT tail helper, two RX 7900 XTX helpers, R9700 engine): the shipped helper profile (one small lane) and a four-small-lane profile.
Mechanics: component tests 62/62 and 54/54, including r3_lane_reload_test; rad0137 and rad0138 patch tests (each edit lands once).
Activation: the helper logs its queue reloads per lane and reason; shipped profile: lane 2 (start, first, park) and the large lane 14 (start, idle, sleep), no net reload (build 36a7f65a).
Identity: not applicable; the patches load code earlier and reload a queue, no kernel computes differently. Reply quality not measured.
A/B: shipped profile, head a51f8c270 against stock main, A B B A, 6 rounds a load: 1 client 19.26 against 19.25 ms/step, 4 clients 49.79 against 50.28, 8 clients 65.33 against 64.86. Four small lanes: the build without the reload stalled in every 4/8 client run and its engine exited; with it 12 of 12 starts answered and no run stalled. docs/planning/completed/run-serving-configuration/RSC57.md
