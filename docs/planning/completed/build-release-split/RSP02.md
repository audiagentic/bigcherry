---
id: RSP02
order: 0
plan: build-release-split
state: completed
created-at: '2026-12-30T09:09:05.086996+00:00'
breadth: ''
skill: advanced
created-by: agent
work: L
priority: P1
---

# Cover release changes in CI and document release automation boundaries

## Description

Treat configuration gaps separately from conditional impacts. Confirm project policy with maintainers before changing automation. BU10 owns validation reuse and BU11 owns test discovery.

## Steps

1. [x] R-CI-1 and R-CI-5. Map catalogue JSON, evidence inputs, release configuration and relevant workflows to actual validators. Check both global and area filters. Keep prose-only changes cheap. Validate the required aggregate result for each scope.
2. [x] R-CI-2, R-CI-4, R-CI-6, R-CI-9 and Glimmer m2. Document supported contribution paths, permission needs, how authenticated operations are isolated, and existing hygiene checks. Decide whether a second scanner adds value. Use explicit least privilege and narrowly scoped credentials. Record unsupported scenarios as such.
3. [x] R-CI-7, R-CI-10 and R-REL-6. Agree reproducibility requirements, identify the resolved build image and covered inputs, and use the existing verified bundle contract for layout validation. Compare reuse decisions when the image changes.
4. [x] R-CI-8 and R-REL-4. Specify the tooling revision for each release operation. Keep the synchronous and asynchronous unpin paths idempotent with expected revision checks. Prove concurrency behavior with local fixtures.
5. [x] R-CI-11. Check the platform version-file declaration in `release-please-config.json` against the selected release strategy. Verify a platform fixture with the current manifest before correcting a stale path or documenting the intended absence.
6. [x] Compare file selection, Python restoration and native installation against one inventory fixture. Specify immediate children and intentionally recursive runtime library groups separately. Preserve supported historical bundles.
7. [x] Trace the fresh, reused and direct pack paths from validated build metadata to the receipt. Document which stage establishes plan, source, toolchain and component identities before stripping. Reuse existing validation wherever sufficient and add checks for demonstrated gaps only.

## Detailed Solution & Technical Design



## Code Samples & Guidance



## Files

`.github/scripts/changed_paths.py`, `.github/workflows/{pr-ci,radiance-build,radiance-build-image,radiance-release-bundle,layout-check,release-please}.yml`, `tools/bigcherry/release/{ci_bundle,pin_release,manifest_reconcile}.py`, `tools/tests/test_bu01_path_gate_integration.py`.

`release/{ci_bundle,runtime_assets}.py`, `serving/release_archive.cpp` and bundle fixtures.

## Validation

Use synthetic changed-path fixtures, offline receipts, mock release APIs and temporary repositories. Check ordinary PRs, documentation-only edits, release-only edits, tooling changes, mismatched inputs and concurrent updates. Use no live publication, removal or secrets.

Compare supported flat and nested file groups in both implementations. Exercise mismatched metadata and staged components alongside an ordinary pack and restore. Retain tag, edition and digest checks.

3 January 2027: release automation tests (config, workflows, token and secret rules, lease push against a local repository), rewrite guard test, shared inventory in Python and native, the layout check's extraction run on the latest published bundle, core and release suites; the PR's hosted run is the workflow check. No publication, removal or secret use.

## Effort & Risk



## Standards



## Acceptance Criteria

Every release-sensitive input has a named validation job. Unsupported scenarios have explicit policy. Repeat operations are safe. Record a decision and supporting evidence for every conditional claim before any workflow change.

Supported bundles round-trip unchanged. Both readers agree on membership and every pack path has a tested source of build identity.

## Notes

R-CI-3 dismissed. The PR caller and reusable workflow do not establish the claimed independent trigger. Keep ordinary maintenance behavior. Distinct branch names alone are not a defect. Source revision 6203e30c6.

R-CI-3 dismissed. The PR caller and reusable workflow do not establish the claimed independent trigger. Keep ordinary maintenance behavior. Distinct branch names alone are not a defect. Source revision 6203e30c6.

Dispositions, 3 January 2027 (AEDT); policy and evidence in docs/reference/build/RELEASE_AUTOMATION.md.
- R-CI-1: the selector running from the pull request is not changed: its author can already edit the workflow, and forks cannot merge. Documentation under docs/ stays build-free (owner rule); its JSON catalogue is checked by the advisory docs checks.
- R-CI-5: fixed; release configuration, workflows and scripts are in the core area with tests.
- R-CI-2, R-CI-6, R-CI-9: fixed (narrow secrets and permissions, no persisted credentials, no token in URLs, lease push, rewrite limited to release branches). R-CI-4: fork pull requests recorded as unsupported. No second scanner. Glimmer m2: the Glimmer review text is not in the repository; covered only as far as the step's topics.
- R-CI-7: the release action is pinned to a commit; base image, apt versions and actions/* stay unpinned, recorded as not bit-reproducible. R-CI-10: fixed. R-REL-6: the image workflow is a build input, so a change to it ends reuse.
- R-CI-8, R-REL-4: fixed. R-CI-11: the file does not exist and the simple strategy only updates a version file that exists; the key is removed.
- Steps 6 and 7: Python and native readers accepted nested files the packer never selected; both now follow the shared inventory. No identity gap shown on the three pack paths.

## Change Log

- 2026-12-30T09:09:05.086996+00:00 (created-by): Created by agent
- 2026-12-30T09:10:20.269778+00:00 (updated-by): Updated: section:steps

## Reviews

- RV9910
- 2026-12-30T11:47:05.626932+00:00 (updated-by): Updated: section:steps, section:files, section:validation, section:acceptance_criteria
- 2027-01-02T14:29:42.019714+00:00 (updated-by): Updated: section:steps, section:notes
- 2027-01-02T14:29:42.104603+00:00 (updated-by): Updated: section:validation
- 2027-01-02T14:29:42.242904+00:00 (state-transition): State: pending → completed
