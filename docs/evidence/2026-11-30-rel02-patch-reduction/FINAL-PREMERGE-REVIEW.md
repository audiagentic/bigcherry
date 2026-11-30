# REL02 pre-merge review (2026-11-30)

RV4903; main 4bc41ec5a (2031.7.0), reconciled at d6779f1a0. No GPU, power changes, release publication or new build during this review.

## Verified earlier candidate

e8da9db38, main 40949b6a2; upstream fe12b49a610b6b7f57f747a84369441a258fabe3, ABI47, plan 598044ad0234b4d759d2fbb556ff44d9. Canonical build, 73 ABI checks, 94 linked component tests, 21 matched YAML explain, CPU smoke and payload verification passed. Composition gate: 520 host/device syntax passes, gfx1100/1201, zero skips or drift. Prior host-only engine build 6/6 tests, not a new device proof.

Engine SHA256 bb39088f5270e624cb5ead8b5831541d53925da49cdfd07ee0237c3e631a4fa6.
Build-side payload SHA256 60965d1678f4dc586b14d310a2d2f3632f3122c4fa8f0842f8d11a5fec042daa.
Actual local candidate archive SHA256 4333c54035f5f007bbbe93f179c860483ead34fd80726bdbd0ad52542252d0c4. 108 members; pack/restore passed; native bc-release installed published 2031.5.0 then local 2041.0.0 in isolated root, verified both, rolled back to 2031.5.0 and verified. Retired ngram-helper absent, three data YAMLs present. No installed GPU canary.

Raw receipts in work/rel02-main-409: outcome.json, component-gates.log/json, compose-syntax.json, final-host.log, explain/summary.json, cpu-smoke/cpu-smoke.json, package-receipt.json, installer.log. Do not publish this local archive as final.

## Latest changes and invalidation

#1970 data overrides changes serving build inputs. main.cpp sets host data directory to absolute work root; data_files.cpp reads a regular override <work-root>/<name> before shipped data. Build-side payload seal excludes those overrides. MEN17 must bind effective native config/data/power and model identity, actual runtime provider selection and clean terminal owner receipts. Existing native _session_context and workload records are the reuse point. Required execution evidence still refused in benchmark.py:975/1073/1083; no flag-only fix. Refresh affected owner tests, explain, CPU, archive/inventory and installer proof after new canonical identity. Stock engine sources unchanged by these main changes.

#1973 rad0081 added to experimental tier-offload only; actual rebase 51/52 catalog, 34/34 stock, 38/39 tier; sole failure docs/GUIDE.md tier-verify-GUIDE-1. Reports work/rel02-main-4bc-review. Reconcile narrow anchor before experiment testing. Host-slot checksum is not exact post-restore equality; no safety promotion.

## Scope and sequence

#1974 is explicit owner carry: REL01 retains RSC24 A (owner records implementation done #1970) and RSC26 steps 2-3 on 2.3. RSC21/PWR15/PWR18 closed #1969. RSC24 B/C, RSC27, RSC26 step 4 and RSC28 carried to REL02, not waived. Establish working baseline tier off, implement carried scope and qualify final exact candidate; combine equivalent native hardware gates per model load. Tier default requires independent integrity/benefit and owner decision. RCS29/RSC29 and further RUM16 work after baseline. RCS30 actual archive/rollback proven; refresh final inventory and resolve documented historical missing raw evidence. No closure by inference.

## Follow-up: experimental guide and native quality completion

Reconciled main f68091143. rad0081 GUIDE prose no longer exists on v2.4.1; documented the verify mode and limitations at the native prefix-cache-mib table row instead. Runtime patch edits unchanged. Rebase reports work/rel02-rad0081-rebase-final: all 52/52, stock 34/34, tier-offload 39/39 passed.

QualityCommand now names the native owner run directory. Existing quality capture requires a durable stopped session without errors, verified child exits, exactly one matching quality completion event and correct reference/output path; score also checks position count and row sidecar length. Record digest and path retained in run.json. Missing receipt despite zero process exit fails. 94/94 acceptance/quality/server-capture tests pass, no skips (work/rel02-native-quality-receipt.log). Actual native execution admission, effective inputs, independent quality and performance gates remain separate; no relaxation of legacy refusal. No GPU or heavy build during RSC26 measurement lease.
