# Release automation: what is checked, who it trusts, what identifies a build

## What validates a release change

| Input | Check | Where |
| --- | --- | --- |
| `release-please-config.json`, `.release-please-manifest.json`, workflows, `.github/scripts/` | `tools/tests/core/test_release_automation.py` and the script tests | core area of PR CI (required) |
| Build inputs of the runtime bundle (`ci_bundle.BUILD_INPUTS`) | radiance and release tests | radiance and patch areas (required) |
| Layouts | layout check against the latest published bundle, extracted by `runtime_assets.checked_extract` | layouts area (required) |
| Documentation, evidence prose, planning and release events | `.github/scripts/docs_checks.py` | advisory; never blocks a merge |

## Contribution paths and permissions

- Supported: branches of this repository. Pull requests from forks are **not supported**: they receive no
  `FORBIDDEN_TERMS`, so `conventional-title` and the scan fail and they cannot merge.
- A branch author is trusted as much as the workflow files they can edit. The path selector
  (`changed_paths.py`) runs from the pull request, and the scan runs the pull request's own scanner with the secret.
- Only the secret a called workflow needs is passed to it. Checkouts that run pull request code do not persist
  credentials, and the jobs that run it with a token in reach have read permissions.
- One hygiene scanner (`bigcherry.forbidden_terms`, with its suite under `tools/tests/hygiene`). A second scanner
  would cover the same names and patterns; none is added.
- `RELEASE_PLEASE_TOKEN` is used by `release-please.yml` and `release-hold.yml` only, both on main's code. git reads
  it through `gh auth git-credential`; no remote URL carries it. The one third-party action that receives it is pinned
  to a commit.

## Which tooling each release operation runs

| Operation | Tooling |
| --- | --- |
| Build of a release bundle | the release tag's source |
| Bundle plan, attach (built or reused), prune | `main` |
| Release-note rewrite, unpin, manifest reconcile, queue and hold | `main` |
| Layout check | the pull request |

Two paths clear `release-as`: the workflow (`chore/release-as-clear`) and `pin-release`
(`chore/release-as-clear-<version>`). The workflow opens nothing while either is open, and its push
(`.github/scripts/push_release_as_clear.sh`) replaces only the branch head it just read.

## Reproducibility

A release is identified, not bit-reproducible. The receipt records the engine and config trees, the build-input
digest (which includes the build image workflow), the runtime digest, the payload contract and the ROCm version;
reuse needs the last four to match. Not pinned: `actions/*` by commit, the `ubuntu:24.04` base image, apt package
versions. The image tag is the Dockerfile's hash, so a rebuilt image can differ under the same tag.

## Bundle inventory and pack paths

`RUN_MANIFEST` (Python) and `runtime_member` (`release_archive.cpp`) are held to
`engines/radiance/components/serving/release_testdata/inventory.txt`: kernel, architecture, quantizer, helper and
vector groups are immediate children; SDK library groups under `runtime-prefix` are recursive. The native reader also
accepts the layout and heat members of releases made before RSC52.

| Path | Plan and binary | Source | Toolchain | Components |
| --- | --- | --- | --- | --- |
| Fresh (`pack_and_verify`) | the one lane build under the work root; its `bin/radiance` digest | git trees of the checkout | selected SDK | `built_from` declarations, all on the pin |
| Direct (`pack` from a release record) | the record's plan id and binary digest (`select_build`) | same | same | same |
| Reused (`find_reusable`) | the earlier receipt, archive re-verified | same runtime members | receipt's ROCm version | receipt |

Both packing paths also require the staged `bc-serve` to be the verified native owner build
(`verify_serving_build`), and the receipt is checked against the tag before upload (`verify_publish_candidate`).
Source and toolchain are taken from the checkout and the selected SDK, which CI holds to the build by running build and
pack in one job on one checkout; no mismatch has been shown, so no further check is added.
