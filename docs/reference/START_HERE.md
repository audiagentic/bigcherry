# Start here

Read this, then [the shared project rules](agents/WORKFLOW.md) for worktrees, plans, the ledger and cleanup.

## What the project is

BigCherry builds **BC Radiance**: the pinned upstream Radiance engine plus our patches and components, for AMD cards,
released as tested bundles. Radiance is the active work. [llama.cpp](engines/llamacpp/README.md) is deprecated.

| Where | What |
|---|---|
| [`engines/radiance/`](../../engines/radiance/README.md) | source pin and patch sets (`recipes.toml`), patches, components, calibration |
| [`layouts/radiance/`](../../layouts/radiance/README.md) | one YAML file for each way of serving a model: `production/` and `test/` |
| `tools/bigcherry/` | build, release, analysis and serving tooling ([rules](tooling/TOOLING.md)) |
| `docs/planning/` | plans; `docs/evidence/` holds what was measured |
| [`docs/reference/engines/radiance/`](engines/radiance/README.md) | architecture, features, models and layouts |

## The owner decides

Ask before you change any of these: production layouts, a model download, deleting models, sources or evidence, and
anything sent to another project.

## How to work

- Test what you changed. A kernel or library change is proved with the unit harness
  (`tools/lab/radiance/unit_harness.py`), not with a serving comparison for each change.
- Small changes merge on a focused test and the required checks; fix forward if something shows later.
- Keep any measured improvement, however small. Reject a regression.
- No legacy readers, shims or aliases: move the callers and delete the old path.
- A patch that is no longer used moves unchanged to `engines/radiance/patches/archive/`.
- Budgets and limits come from the running system and the layout, not from numbers typed into code.
- Record provenance; do not add version or content fingerprints that force a calibration or plan to be measured again.
- Update the documentation in the same change as the behaviour.
- Report results briefly and in plain words, and say what was not tested.

## This repository is public

No personal or machine names, addresses or host paths in code, docs, commits or evidence (CI scans for forbidden
terms). No attribution lines in commits or pull requests. Never put `!` or `BREAKING CHANGE` in a title or body: it
raises the release version.

## Checks and generated pages

A change confined to documentation skips the build and tests, so run the generators and documentation tests yourself.
Pages that are generated are never edited by hand:

```sh
export PYTHONPATH=tools
python3 tools/docs/generate_config_pages.py                        # layout settings tables
python3 tools/docs/generate_engine_enhancement_summaries.py        # patch and component catalogue
python3 -m bigcherry --engine radiance feature-report --public-pages   # public pages and diagrams
python3 -m pytest -q tools/tests/release tools/tests/test_docs_catalog.py
```

Run them after a layout change too. [What CI runs, and where](agents/CI_VALIDATION.md).

## Releasing and serving

- Releases come from the release-please pull request; nobody tags by hand ([stages](build/RELEASES.md)). Squash it with
  an empty body.
- Install with the `bc-release` from the new archive, then `verify`; the previous release stays for rollback
  ([runbook](engines/radiance/RUNBOOK.md)).
- A new release gets the release test (`tools/lab/radiance/gate-e.sh`) unless the owner says to skip it.
- Layouts are not part of a release. A host takes them separately, so a layout that needs a new engine patch names the
  release in `min-release` once that release is published.
- The model name a client sends is the key under `models:` in the layout.
- Serve with `bc-serve` (`explain` checks a layout without cards). A host may wrap it in its own launcher.

## Cards

Lease a card before using it. Radiance tools choose cards themselves and ignore the device-visibility variables, so a
Radiance run needs the lease on all cards. Do not start a heavy build during a measurement.
