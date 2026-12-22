# Patch validation policy

This is the sole canonical policy for proving what a BigCherry patch does or
does not establish. It covers package requirements, Experiment Contract
binding, campaign capability, evidence identity, lifecycle decisions, and
promotion/demotion. Use [TEST.md](TEST.md) for commands and host procedures;
use [../patches/PATCH_AUTHORING.md](../patches/PATCH_AUTHORING.md) for creating
the package.

## Gate sequence at a glance

The gate sequence is operation-driven. A patch kind, tag, or origin can change
which authority is consulted inside a gate (especially G3 and G4), but does
not change the top-level `gate_applies()` matrix. The public `patch-gates`
intents are exactly `validate`, `promote`, `build`, and `rebase`; `AUTHOR` and
`LINT` are internal intents used by package authoring and repository lint.
Each result is `PASS`, `FAIL`, `BLOCKED`, or `NA`; an inapplicable gate is not
silently treated as a pass.

| Gate | Applies to | Requirement | Authoritative implementation |
| --- | --- | --- | --- |
| G0 Exact composition | author, validate, promote, rebase, build | Supplied ordered composition re-resolves exactly, including patch IDs and content hashes; rejected, conflicting, or unresolvable composition fails closed | `patch.gates.evaluate_composition_gate()` -> `patch.patchset.resolve_exact()` |
| G1 Documentation | author, lint, validate, promote, rebase, build | Focal `SUMMARY.md` exists and its Status/Plan item header agrees with the canonical descriptor; repository LINT applies the same summary authority per descriptor | focal: `patch.gates.evaluate_summary_gate()` -> `patch.docs.check_summary_for_patch()`; LINT: `patch.gates.evaluate_repository_lint_gates()` -> `patch.gates._evaluate_lint_summary()` |
| G2 Revision/apply | validate, promote, rebase, build | Rebase report is fresh against live source/BigCherry/overlay/selection/patch identities and the focal patch is known-good | `patch.gates.evaluate_rebase_gate()` -> `patch.rebase.require_fresh_report()` |
| G3 Validation definition | lint, validate, promote | Static package/ValidationPlan policy passes; focal operational paths reach execution-package and optimization checks according to the live evaluator; a not-required focal package returns NA before those checks; repository LINT still performs its per-descriptor performance check | focal: `patch.gates.evaluate_package_gate()` -> `patch.validation_policy.check_validation_packages()`, `patch.validation_policy.require_execution_package()`, `patch.validation_policy.check_performance_evidence_for_patch()`; LINT: `patch.gates.evaluate_repository_lint_gates()` -> `patch.gates._evaluate_lint_package()` |
| G4 Evidence qualification | promote, build | An intact focal record that says the patch passed satisfies identity, contract-id, architecture and status obligations; recorded digests and pin are provenance notes, never failures; tampered, ineligible or missing evidence fails promotion and is a named warning everywhere else | `patch.gates.evaluate_evidence_gate()` -> `patch.catalog.validation_evidence_statuses()` |
| G5 Lifecycle promotion | promote | Validated promotion requires G0-G4 qualification; diagnostic promotion requires mechanics, lint and an emitted activation marker, not performance or identity claims. The gate never edits metadata | `patch.gates.evaluate_lifecycle_gate()` |
| G6 Disposition coverage | rebase, build | Fresh all-patches report plus exact revision/digest dispositions cover every non-retired patch; recipe-selected failures cannot be waived | `patch.gates.evaluate_disposition_gate()` -> `patch.disposition.compute_coverage()` and `patch.rebase.require_fresh_report()` |
| G7 Production admission | build | Complete ordered production composition passes production admission; inactive/not-ready is BLOCKED at the PA21 gate evaluator, active rejection is FAIL, and malformed/unknown output is BLOCKED | `patch.gates.evaluate_admission_gate()` -> `patch_admission.admit()` |

## Before G0: authorities and non-gate prerequisites

Keep these authorities separate:

| Authority | Owns |
| --- | --- |
| `patch.toml` | Package identity, lifecycle state, order, dependencies, conflicts, bindings, and other machine metadata |
| `SUMMARY.md` | Human-facing mirror checked by G1 for Status and Plan item; it is not the composition authority |
| `config/recipes.toml` | Named source and patch-set composition |
| `engines/llamacpp/external-sources.toml` | External-source tracking status and porting history |
| Experiment Contract in `config/experiment-contracts.toml` | Scientific hypothesis, scope, required checks, thresholds, and acceptance policy |
| `validation.toml` and patch-local `validation/` | How a contract's declared evidence is produced |
| `evidence/validation.json` plus bound artifacts | What actually ran and was proven, with identity-bound results |

Every production patch is a package:

```text
engines/llamacpp/patches/<patch-id>/
    patch.py
    patch.toml
    SUMMARY.md
    README.md                 # required when entering validation
    validation.toml           # required when entering validation
    validation/               # optional custom checks/fixtures
    evidence/validation.json  # compact tracked evidence
```

Raw logs and generated measurement dumps belong under
`artifacts/patch-validation/<patch-id>/<campaign-identity>/`, not in the
package. Patch-specific fixtures, validators, and evidence stay under the
package so its validation identity remains self-contained.

### QFP18 lightweight promotion tier

The full campaign path above is the default when a patch makes a scientific performance claim, changes correctness
semantics, needs contract-specific qualification, or otherwise requires structured validation artifacts. QFP18 also
defines an accepted **lightweight promotion tier** for small already-benchmarked patches and neutral diagnostics where
the owner explicitly chooses evidence reuse instead of a validation campaign.

For this tier, promotion to `state = "validated"` and
`[patch-set.validated-enhancements]` is supported by all of the following on the **current llama.cpp pin**:

- the patch's mechanics test passes and repository `patch-lint` passes;
- an activation marker proves the intended path ran (for a diagnostic, the diagnostic's own emitted marker/count is
  sufficient);
- an adoption ABBA uses one binary and shows complete arm separation at the required depths/workloads;
- target greedy output is identical between subject and control;
- the PR description, patch README `Promotion record`, and `releases/evidence/` record the hardware/build identity,
  measurements, activation evidence, and any stated limits.

`validation.toml`, patch-local `evidence/validation.json`, and a full contract campaign are **not required** for a
QFP18 lightweight promotion. This is an alternative accepted promotion path, not a claim that diagnostic/partial
campaign evidence satisfies the full G3-G5 contract path.

The gates model this tier through a **profile-evidence record**, `<patch package>/evidence/promotion.json`
(`tools/bigcherry/patch/profile_evidence.py`), written by `patch-promote` from the evidence file:

- it carries no pin or patch digest: a later pin or an edited patch leaves the record qualifying;
- it carries one line each for `mechanics`, `activation`, `identity` and `ab`, and at least one named model;
- a patch whose runtime flag is on by default also needs a `no-regression` line and a second named model.

G4 passes on a qualifying record (`tier: profile-evidence` in its detail), and G5 then accepts G3 = NA, since the
record stands in for the validation package. A record taken at another pin, or for an implementation that has since
changed, still qualifies; G4 adds a `note:` detail line for each difference. Nothing else about G0-G5 changes: a failed package check,
a stale rebase report or a failed lint still stops the promotion.

Use the lightweight tier only when the PR states it explicitly and the evidence is sufficient to establish activation,
separation, target identity, and the claimed adoption decision. If any of those are missing, or the patch carries a
broader unqualified mechanism, use the full campaign path or split/remove the unqualified mechanism before promotion.

Do not write one lifecycle axis' values into another. Validation produces
evidence; metadata promotion or demotion remains a separate deliberate
change.

| Axis | Authority | Valid values | Meaning |
| --- | --- | --- | --- |
| Package state | `patch.toml` | `untested`, `evaluated`, `diagnostic`, `validated`, `rejected`, `superseded` | Whether the package is accepted for composition |
| Source status | `engines/llamacpp/external-sources.toml` | `planned`, `ported-untested`, `ported-benched`, `ported-validated`, `deferred-hardware`, `superseded`, `excluded`, `evidence-only` | Progress and proof level of a tracked external change |
| Run result | `evidence/validation.json` | `PASS`, `FAIL`, `BLOCKED`, `ERROR` plus named results | What this run established; it is not a metadata edit |

### State-based source admission

| Patch state | Production source | Diagnostic/evidence source | Experiment |
| --- | --- | --- | --- |
| validated | yes | yes | yes |
| diagnostic | no | yes, with mechanics and emitted activation-marker evidence | yes |
| untested / evaluated | no | no | yes |
| rejected / superseded | no | no | no |

The state says where a patch may build: production sources accept only validated patches, diagnostic sources accept validated or diagnostic patches, and untested/evaluated patches remain experiments only. Source classes are explicit in the engine recipe, never inferred from patch kind, tag, macro or source name. A diagnostic is retired as superseded when its question is answered; it is not a validated scientific result.

PRQ05 migration is complete for Radiance: rad0004 and rad0010 are `diagnostic` with package-owned activation records, and rad0006 is `superseded` by the RAD14 root-cause finding and removed from all recipes. Repository patch-lint calls the strict per-source policy directly, with no untested-in-production exceptions, no naming convention or `diagnostic-build` metadata gate. The `BC_MOE_REMOTE_DIAG` build macro still determines whether rad0004's diagnostic code is compiled, independent of lifecycle admission. The rad0004 activation record cites historical 1.3-era output (not activation of the v1.17 port); the rad0010 record cites the v1.16.0 RHP01 counters (not a v1.17 reproduction). Neither record is performance or production qualification.

### Diagnostic promotion record

Use patch-promote --diagnostic --evidence @file with Mechanics: and Activation: lines that identify the passing offline patch tests/lint and the patch's own emitted counter/marker. It writes a diagnostic-tier evidence/promotion.json and matching README promotion record and SUMMARY/patch.toml state, but does not append to a validated production patch set or claim A/B performance and output identity. Diagnostic G5 accepts G3 = NA only when G0, G1, G2 and G4 pass and G4 verifies this two-check diagnostic tier. The full QFP18 profile-evidence tier for validated promotion still requires its existing identity/A-B checks and models.

Validation readiness is determined by the evidence and contract, not by a
status string alone:

- `ported-benched` requires a package, qualifying evidence covering every bound
  contract, and real hardware.
- `ported-validated` additionally requires every named contract check to pass.
- `deferred-hardware` records a structured `BLOCKED` result and does not
  claim hardware validation.
- `eligible_for_validated_state` can support the package state `validated`;
  it does not mean `ported-validated` is a package state.

Evidence is not invalidated by code or digest changes, nor by pin bumps. A
record that is intact and says the patch passed keeps qualifying when the pin
moves, the patch is edited, or its validation package or a contract's content
hash changes; each difference is reported as a provenance note. We judge when a
rerun is needed: a rerun is requested deliberately by demoting the patch, never
triggered by a note. A contract the patch newly binds, with no verdict in the
record, is a requirement change and does disqualify. Missing hardware or a
harness error leaves a patch unqualified but is not by itself a rejection.

Do not collapse these layers:

| Layer | Values/meaning | Effect |
| --- | --- | --- |
| Package lifecycle | `untested`, `evaluated`, `diagnostic`, `validated`, `rejected`, `superseded` | `patch.toml` state; controls composition |
| Source tracking | `planned`, `ported-untested`, `ported-benched`, `ported-validated`, `deferred-hardware`, etc. | `external-sources.toml` status; tracks porting/proof progress |
| Individual check | `pass`, `fail`, `blocked`, `error`, `not_applicable` | Result of that named check only |
| Contract gate | Contract-specific gate results and promotion verdict | Whether scientific obligations passed |
| Persisted eligibility | `eligible_for_validated_state` | Whether evidence supports a deliberate package-state `validated` transition |

Diagnostic PASS, adapter PASS, partial campaign, or single-contract evidence
does not authorize a lifecycle transition. `BLOCKED` means an external
prerequisite is unavailable; `ERROR` means the harness/identity/configuration
failed; `FAIL` means the required requirement was disproved.

Keep repository hygiene separate from G0-G7 results. The usual non-gate,
hardware-free checks are:

```bash
PYTHONPATH=tools python -m bigcherry check --quick
PYTHONPATH=tools python -m unittest discover -s tools/tests
PYTHONPATH=tools python -m bigcherry patch-lint --json
PYTHONPATH=tools python -m bigcherry patch-validate <patch-id>
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-explain <patch-id>
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-graph --roots <patch-id>
```

`patch-lint` is the internal LINT consumer of G1 and G3 only. It has no focal
composition, upstream checkout, evidence, disposition target, or
production-admission decision.

## G0 — Exact composition identity

G0 verifies identity, not scientific causality. A focal validate or promote
operation resolves its dependency closure; a source build or rebase resolves
the canonical named source and its exact ordered composition. The supplied
ordered list must re-resolve to the same patch IDs and content hashes. No
selected patch may be silently dropped or substituted, and rejected,
conflicting, or unresolvable composition fails closed.

See [PATCH_SYSTEM.md](../patches/PATCH_SYSTEM.md) for the detailed source
selection and composition mechanics. This page records the gate contract and
does not copy that entire authority.

## G1 — SUMMARY/documentation consistency

For a focal operation, `evaluate_summary_gate()` uses
`check_summary_for_patch()` to require `SUMMARY.md` and to check that its
canonical `Status` and `Plan item` header agree with `patch.toml`. `Group` is
not part of this live G1 comparison. The complete SUMMARY template remains in
[PATCH_AUTHORING.md](../patches/PATCH_AUTHORING.md).

Repository LINT evaluates the same rule per descriptor through
`evaluate_repository_lint_gates()` and `_evaluate_lint_summary()`. This is a
static projection of G1, not a fabricated focal `GateContext`; it does not
run G2-G7. The public `patch-gates` CLI intentionally does not expose the
internal `lint` intent.

## G2 — Revision freshness and apply readiness

G2 is observational and uses isolated worktrees. A passing gate requires a
fresh report bound to the live upstream revision, BigCherry revision, overlay
digest, selector/source identity, exact patch set, implementation digests,
dependency/conflict metadata, and a focal ID in `known_good_patch_ids`.
Report generation does not mutate lifecycle state or the shared vendor
checkout.

## Exact selector identity (PA34)

Every rebase report and gate context is bound to one immutable
`SelectorIdentity` value object owned by `campaign.resolution`. It is the
single authority for the serializable selection: `selector_kind`, a
deterministic `selector_name`, `source_name`/`source_ref` where applicable,
`patch_set_id` where applicable, and the exact ordered `patch_ids` with their
ordered `module_hashes`. `CanonicalSelection` carries this object and exposes
source/ref/patch-set/IDs only as read-only projections of it. There is exactly
one serializer/validator (`SelectorIdentity.to_payload()` / `from_payload()`) and
one comparison path; a mismatch in kind, name, ref, **order**, or hash is
rejected by that shared path. No rebase/gates/validation consumer assembles its
own selector dictionary -- a structural test enforces this.

Three selector kinds share one payload shape, with non-applicable fields
explicitly null rather than ad-hoc variants:

- **source** -- `--source <name>`; the plain source selection.
- **named experiment** -- `--source <name> --experiment <name>`; layers a named
  `[experiment.<name>]` over the source. Selector name is `experiment:<name>`.
- **focal overlay** -- the focal patch's own `REQUIRES` closure layered over the
  source. The base is resolved first, the closure is expanded, IDs already in the
  base are removed, and only the remaining dependency-complete overlay is applied.
  Selector name is `focal:<patch-id>`. It is never an arbitrary user patch list.
- **all-patches** -- `--all`; the coverage report. This is coverage identity, not
  a claim that mutually conflicting patches form one production composition.

Rebase reports are **schema 2**: the report carries the canonical `selector`
payload (the `to_payload()` dict) rather than a hand-built `selection` dict.
Older reports fail freshness.

Use the canonical configured source name, not a filesystem placeholder:

```bash
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-rebase-check \
  --source <source-name> --json <fresh-report.json>
# Named experiment selector (mutually exclusive with --focal-overlay):
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-rebase-check \
  --source <source-name> --experiment <experiment-name> --json <fresh-report.json>
# Deterministic focal-overlay selector (takes the overlay PATCH_ID):
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-rebase-check \
  --source <source-name> --focal-overlay <patch-id> --json <fresh-report.json>
PYTHONPATH=tools python -m bigcherry apply --source <source-name> --dry-run
```

Do not use an unscoped apply as a generic test, and do not run a non-dry apply
as an offline gate. Never hand-build inside an identity-bound campaign build
directory.

The public gate examples are:

```bash
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-gates <patch-id> --intent validate --rebase-report <fresh-report>
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-gates <patch-id> --intent promote --rebase-report <fresh-report>
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-gates <patch-id> --intent build --source <source-name> \
  --rebase-report <fresh-report> --all-report <fresh-all-patches-report>
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-gates <patch-id> --intent rebase --source <source-name> \
  --rebase-report <fresh-report> --all-report <fresh-all-patches-report>
# Named experiment (mutually exclusive with --focal-overlay): layer [experiment.<name>] over --source.
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-gates <patch-id> --intent build --source <source-name> \
  --experiment <experiment-name> --rebase-report <fresh-report> --all-report <fresh-all-patches-report>
# Focal overlay: the <patch-id> is the overlay patch (a boolean flag, not a PATCH_ID arg).
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-gates <patch-id> --intent build --source <source-name> \
  --focal-overlay --rebase-report <fresh-report> --all-report <fresh-all-patches-report>
```

Build and rebase need the canonical `--source` selection and the fresh
all-patches report because they also evaluate G6. A stale or identity-mismatched
report is not made current by applying it.

G2 (`evaluate_rebase_gate`) delegates exact matching and freshness to
`patch.rebase.require_fresh_report(...)`, which takes exactly one binding:

- **Named selection** (`expected_selector=...`): the report's `selector`
  payload must equal the context's expected `SelectorIdentity`, not merely be
  fresh for the same checkout. Used by every `--source`/`--experiment`/
  `--focal-overlay` evaluation.
- **No-source** (`required_module_hashes=...`): the no-source validate/promote
  path evaluates the focal's own dependency closure and has no named selector
  to bind an exact identity against. Rather than invent a 5th selector kind, it
  binds by the composition's exact ordered `(patch_id, content_hash)` pairs:
  the report's resolved modules must contain them as an **order-preserving
  subsequence** (the report may have resolved a larger selection), and an
  all-patches report is rejected outright -- it is evidence for the whole
  registry, not for a focal's closure. The two bindings are mutually exclusive
  (passing both is an error).

The gate JSON embeds the canonical `SelectorIdentity.to_payload()` for a named
selection (never duplicate selector fields beside it); on the no-source path it
embeds the rebase report's `selector` payload, the only selector in evidence.

`patch-gates` reports a top-level `selection_status`:

- **`"EVALUATED"`** -- the focal was in the resolved selection (or the no-source
  closure) and the gate matrix ran.
- **`"NOT_EVALUATED"`** -- the focal patch is **not** in a successfully resolved
  selector; `patch-gates` returns this **before** any gate runs (exit code 1).
  This does not synthesize a G7 `NA` or overload `GateStatus` -- the gate matrix
  is simply not evaluated for an unselected focal.

## G3 — Validation definition and package

`patch.toml` must resolve every bound Experiment Contract before a
validation-ready patch is executed. Local, non-RD framework packages with no
external-source binding may execute a complete package-local adapter without
inventing an Experiment Contract. This exception does not waive qualifying or
architecture evidence, qualify a performance claim, or apply to experimental
enhancements. Both canonical `plan-ids` and the legacy `plan-item` identify RD
scope. `apply` and `build` are universal capabilities; all other obligations
come from the bound contract. `validation.toml` may add producers, but cannot
remove, replace, or change contract obligations or thresholds.

The canonical descriptor field is `experiment_contracts` (zero, one, or many
IDs). The singular `.experiment_contract` property is a compatibility helper
for zero/one-contract callers and fails closed for multiple IDs. A final claim
must have complete applicable evidence for every bound contract; validating
only one contract is incomplete.

Required named correctness checks are individually authoritative. One generic
`correctness` PASS cannot stand in for multiple named checks such as
`backend_reference` and `ppl_equality`.

For focal operational evaluation, `evaluate_package_gate()` first applies the
static package policy. A `not-required` result is `NA` before it reaches
`require_execution_package()` or performance-documentation checking. For a
real new validation campaign, lint grandfathering is not an execution waiver:
the campaign still calls `require_execution_package()` and must satisfy the
declared contract. Repository LINT uses `_evaluate_lint_package()` and calls
`check_performance_evidence_for_patch()` per descriptor, including the
structural optimization check.

An `optimization` tag carries a real validation obligation. Before tagging a
patch `optimization` and setting `state = "validated"`, its README must
document a real three-arm comparison: native (unmodified) llama.cpp, the
BigCherry baseline with the patch excluded, and BigCherry plus this patch.
The structural requirement and the reviewer/evidence distinction are detailed
in [PATCH_AUTHORING.md](../patches/PATCH_AUTHORING.md).

## Evidence production between G3 and G4 (not a gate)

The following is the methodology for producing qualification evidence, not an
additional PA21 gate. The live implementation is authoritative when this page
and code disagree:

- `tools/bigcherry/patch/validation_campaign.py` builds isolated
  control/validation-subject trees, runs campaign lanes, and writes evidence.
- **Four arms (PVPS03).** Control is *validated BC*: the baseline source plus
  every patch in `[patch-set.validated-enhancements]` (the set the production
  `[source.bigcherry]` ships), excluding the focal patch. Subject is control +
  the focal patch, so every verdict answers "does this patch help on top of
  what ships". The scaffold also builds *stock* llama.cpp and *base BC* (the
  baseline source alone; the same binary as control while the promoted set is
  empty). After the verdict, a reference ladder
  (`tools/bigcherry/patch/campaign/ladder.py`) measures llama-bench
  tg128/pp512 on all four arms in rotated order and writes
  `campaign/reference-ladder.json`. The ladder is reference evidence only and
  never changes the verdict.
- **Re-examining a retired patch (`--allow-rejected`).** `validation_campaign`
  and `bigcherry.patch.campaign.profile` accept `--allow-rejected` to build and
  measure a rejected/superseded patch that is named explicitly (the focal
  `--patch` or a `--common-patches` entry), e.g. to profile why it failed or to
  test a reworked variant. Any retired patch reaching the composition another way
  still fails closed. The run is exploratory evidence: the patch's lifecycle
  state stays `rejected` until a deliberate lifecycle decision changes it.
- **Production dual-GPU lane (PVPS05, `--production-lane`).** Runs validated
  BC vs validated BC + patch on the production serving shape (two gfx1100,
  `-sm tensor`, MTP draft decode, fresh llama-server per request, paired and
  interleaved; `tools/bigcherry/patch/campaign/production_lane.py`). Model and
  devices come from `${BIGCHERRY_PRODUCTION_MODEL}` /
  `${BIGCHERRY_PRODUCTION_DEVICES}`. Passes when the 95% interval of the
  wall-clock tokens/s effect stays above -1%; mean draft acceptance per arm is
  recorded so arms that did different work are visible. Result:
  `campaign/production-lane.json`.
- `tools/bigcherry/experiment/` provides paired execution, contract
  aggregation, correctness/resource/trigger gates, and promotion evaluation.
- `tools/bigcherry/patch/validation.py` validates adapter packages and
  persisted evidence.
- `config/experiment-contracts.toml` provides the contract definitions.

Current campaign flags are module options for
`python -m bigcherry.patch.validation_campaign`, not top-level `bigcherry`
commands:

`--baseline-source NAME` selects the explicit named CONTROL composition from
`config/recipes.toml` (default `bigcherry`). SUBJECT adds the focal patch to
that same composition. Both resolve against the configured pin; the evidence
records the baseline name and exact patch/digest list. This does not subtract
a patch from a production source or relax dependencies: a focal already in
the selected baseline still blocks the comparison. Core-patch qualification
therefore needs a deliberately declared, reviewed baseline and its applicable
contract producers; merely selecting another source is not qualification.

| Flag | Role | Final promotion evidence? |
| --- | --- | --- |
| `--run-rd08-contract` | RD08 full contract path: paired lanes, correctness, trigger proof, promotion gate | Yes, RD08 |
| `--run-rd73-contract` | RD73 full path: activation, resource, correctness, control, paired performance, promotion gate | Yes, RD73 |
| `--run-rd08-lanes` | RD08 paired diagnostic lanes | No |
| `--run-rd04-benchmark` | RD04 paired benchmark diagnostic | No |
| `--run-rd58-state-restore` | RD58 state-restore correctness/activation diagnostic | No |

The final RD08/RD73 paths populate contract promotion evidence. The diagnostic
paths cannot make `eligible_for_validated_state` true. A generic or
contract-bound campaign without a contract-specific final producer is not
automatically a `ported-validated` proof.

### Local framework configuration (no runtime claim)

For packaged local framework patches without RD or Experiment Contract
bindings, use the explicit configuration mode. It builds the exact named
`bigcherry-qualification-tuning` composition once per role (this specific
"framework configuration" evidence mode is scoped to `kind="framework"`
patches; PA31 migrated it from the deleted `bigcherry-native` identity to
`bigcherry-qualification-tuning`, the canonical semantic replacement for
the old framework+upstream-fixes composition -- see
`verify_framework_configuration_patch` in `tools/bigcherry/patch/
evidence.py`); it does not pretend the focal framework patch can be removed
to form a causal CONTROL.

```bash
source tools/env/bigcherry-env.sh
PYTHONPATH=tools python3 -m bigcherry.patch.validation_campaign \
  --patch <framework-patch-id> --framework-configuration \
  --hip-path "$BC_ROCM_ROOT" --amdgpu-targets <gfx-target> \
  --workdir <new-run-directory> --build-root <new-build-directory> \
  --worktree-root <isolated-source-directory>
```

This mode does not require a model or input tuning manifest and never runs
`llama-bench`. It compiles production and diagnostic `llama-server` targets,
verifies the actual generated-input copies at each build boundary, captures
completed-build identities, then runs every package adapter. Each attempt
requires fresh build directories; previous evidence is preserved.

Schema-5 `framework-configuration-v1` records cover **compiled targets**, not
observed GPU execution. They cannot qualify runtime performance, external
ported-benched status, or deferred-hardware evidence. Production end-to-end
testing remains a separate campaign/server-bench operation. Failed adapters,
a tampered or internally inconsistent record, or a required check missing from
the record block configuration admission; recorded implementation,
validation, pin and composition identities that differ from today's are
provenance notes.

For focal patch `X`, define and record:

1. **Apply/build identity:** anchors, match counts, already-applied behavior,
   source-tree identity, effective configuration, compiler/toolchain, runtime
   bundle, architecture, and produced binaries.
2. **Control/subject causality:** subject contains `X`; control has the same
   intended prerequisites without `X`; stock/tune/replay are separate campaign
   roles and are not aliases for validation control/subject.
3. **Correctness:** every named required check passes using the stated method.
   If the originating fault was not reproduced, record that limitation; lack
   of a crash is not proof of a fix.
4. **Activation:** the subject exercised the claimed path and the specific
   negative control did not. A generic disabled-fusion control is not a valid
   negative control for unrelated mechanisms.
5. **Performance/controls:** use the contract workload, metric, repetitions,
   and threshold; pair and alternate control/subject where the method calls
   for it. A 1/1 smoke run cannot establish a low-single-digit effect.
6. **Environment:** record model digest, target architectures, GPU/toolchain,
   visibility/topology, active processes, VRAM headroom, source pin, and exact
   commands/environment.

## Pin bumps: hard mechanical validity, evidence carries across

After a pin bump:

- **Hard:** every selected patch applies without conflict (anchor/rebase
  failures stop the bump), and no patch has been absorbed upstream.
  `patch-rebase-check` compares each already-applied guard against the
  pristine pin source: all edits present upstream is `UPSTREAM_ABSORBED`
  (retire the patch via lifecycle); some edits present is
  `FAILED_NEEDS_RECONCILIATION` (drop the absorbed edits). No `known_broken`
  disposition can excuse either.
- **Evidence carries across:** qualification/performance evidence is not
  invalidated by the pin moving, the surrounding composition changing, or the
  patch being edited (e.g. a conflict fix). Build, promotion and the pin-bump
  evidence phase use the same rule; the recorded pin and digests are reported
  as notes. Re-benching is an explicit request (demote the patch). No eligible
  record at all remains a hard failure.

The post-bump real-hardware build + smoke remains mandatory.

## G4 — Evidence qualification

G4 consumes persisted evidence, not a README claim. The evidence authority is
`validation_evidence_statuses()`, one rule for build and promotion: a record
qualifies when it is for this patch, intact (`record_digest` matches its
payload) and complete in shape, eligible, activation-verified,
correctness-passing, covers every contract the patch binds today (by id, with
a passing verdict for validated state), and covers the required
architectures. Withdrawn records never qualify. Missing or ineligible evidence
is a failure; malformed or unknown authority output is `BLOCKED`.

The recorded pin, resolved SHA, patch subject digest, validation digest and
contract hashes are provenance. Where they differ from the current ones, G4
passes and lists a `note:` detail line per difference (also shown by
`patch-verify-evidence`, the build evidence report and the pin-bump evidence
phase).

| Result | Meaning | Action |
| --- | --- | --- |
| `PASS` | Requirement ran and passed with bound evidence | May contribute to qualification |
| `FAIL` | Requirement ran and was disproved | Do not promote; investigate or reject |
| `BLOCKED` | Required external prerequisite is unavailable, or authority output is incomplete/unknown | Preserve the blocker; do not call it a patch failure |
| `ERROR` | Harness, identity, or infrastructure malfunction | Fix and rerun; no claim established |
| Missing/invalid required result | Incomplete evidence | Fail closed; not qualified |

Build may treat `not-required` as `NA`. PROMOTE requires an evidence
obligation; `not-required` cannot qualify promotion. A local
framework-configuration PROMOTE is currently `BLOCKED` before evidence
resolution until the prospective canonical-composition seam exists.

The campaign normally writes:

```text
engines/llamacpp/patches/<patch-id>/evidence/validation.json
artifacts/patch-validation/<patch-id>/<campaign-identity>/
```

The tracked record must bind the active pin tag and resolved SHA, patch and
validation identities, contract ID/hash, source compositions, build and
hardware identities, named check results, artifact hashes, blockers, and the
final supported claim. Evidence is append-only; a new run creates a new
campaign identity and never rewrites an old result.

The verifier commands are read-only observations:

```bash
PYTHONPATH=tools python -m bigcherry --engine llamacpp patch-verify-evidence <patch-id>
PYTHONPATH=tools python -m bigcherry patch-validate <patch-id>
```

That read-only CLI behavior does not mean evidence is absent from operational
admission. G4 and G7 consume the evidence authority as gates; the verifier
does not promote or demote metadata.

### Records never stop a build or a pin bump

Records are provenance. A campaign build, `apply` and `pin-bump` print each patch without a qualifying record and what
is missing, keep the list in the build summary and the release record (`evidence_gate.warnings`), and go on. This
covers G4 records and diagnostic activation records. What stops them is what would make the build wrong, and it is
checked before anything is compiled, so before a build slot is worth taking: a patch set that cannot be resolved, a
patch whose state or kind its source does not allow, or a patch that does not apply (`patch-lint`,
`patch-rebase-check`). An ABI mismatch is found by the compile itself and by the engine at load. Promotion (G5) still
needs qualifying evidence.

## G5 — Lifecycle promotion

G5 is PROMOTE-only. It applies to untested or evaluated focal packages. For validated
promotion, G0-G4 must qualify; for diagnostic promotion, G0/G1/G2/G4 must pass,
G3 may be NA, and G4 must verify the diagnostic mechanics and activation tier. A focal package in another
lifecycle state is `NA` for G5. G5 never edits `patch.toml`, `SUMMARY.md`,
external source status, or the release ledger.

Patch promotion is an explicit patch-promote operation, never an automatic gate mutation. Before changing
`patch.toml`, `SUMMARY.md`, or an external tracked status:

1. Confirm the evidence verifier passes (read its provenance notes).
2. Confirm contract set, source composition, workload, hardware, correctness,
   activation, and named results match the requested claim.
3. Check the plan/review and record the decision through planning and ledger
   processes.
4. Update synchronized lifecycle metadata and rerun the relevant static and
   evidence checks.

Promotion requires qualifying evidence for every bound contract and
`eligible_for_validated_state = true`; the evidence it writes records the
current pin and digests as provenance. Demotion/rejection retains prior
evidence and records the owner, old/new state, reason, evidence identity, pin,
dependency impact, and re-promotion conditions. Demoting a patch is also how a
rerun is requested when a change is judged to need one; a pin bump or digest
change alone never demotes. Missing hardware or a harness error calls for
deferment, not silent rejection. Re-promotion after a requested rerun requires
the rerun's evidence and a reviewed transition record.

## G6 — Revision-bound disposition coverage

G6 applies to REBASE and BUILD. It requires a fresh
`patch-rebase-check --all` report and exact revision/digest dispositions for
every non-retired patch. Rejected and superseded patches are excluded. Clean
coverage uses `CLEAN`, `CLEAN_NOOP`, or `NOT_APPLICABLE_BY_DESIGN`.

A recipe-selected patch must be clean; its failure cannot be excused by a
disposition. Only a non-selected failing patch may use a `known_broken`
disposition, and that record must bind exactly to the patch ID, target
revision, and implementation digest. Missing coverage is `FAIL`; incomplete
or malformed authority inputs are `BLOCKED`. Use
[PATCH_REFACTOR_RUNBOOK.md](../patches/PATCH_REFACTOR_RUNBOOK.md) for the
disposition and rebase commands rather than duplicating that procedure here.

## G7 — Complete production-composition admission

G7 applies to BUILD only. Admission receives every ID in the complete resolved
ordered production composition, not only the focal patch. Post-selection
rejection never removes or substitutes a patch, and admission reuses the same
evidence verification. At the PA21 evaluator, inactive or not-ready is
explicitly `BLOCKED`, an active rejection is `FAIL`, and malformed or unknown
results are `BLOCKED`. An apply-only missing-evidence escape is not valid for
production G7.

The gate evaluator calls `patch_admission.admit(..., mode="production")` and
deliberately maps an inactive/not-ready result to `BLOCKED`. This is distinct
from the current production integration seam,
`patch.catalog.resolve_for_context()` ->
`patch_admission.require_admission()`: its bootstrap not-ready result is
currently `admissible=True` and does not itself raise. That existing behavior
must not be described as the PA21 G7 blocker; the gate evaluator's explicit
mapping is the documented BUILD admission contract.

## Final handoff

The handoff must identify the patch/plan/contract IDs, implementation and
validation digests, upstream tag/SHA, source compositions, model/workload/
metric, architecture/hardware/toolchain/topology, every named check and
artifact digest, activation/correctness method, measured effect and
uncertainty, blockers/errors, exact lifecycle decision, evidence/raw-artifact
paths, review, and ledger event.

For patch mechanics, use [PATCH_SYSTEM.md](../patches/PATCH_SYSTEM.md) and
[PATCH_AUTHORING.md](../patches/PATCH_AUTHORING.md). For host commands, use
[TEST.md](TEST.md). For refactor/rebase dispositions, use
[PATCH_REFACTOR_RUNBOOK.md](../patches/PATCH_REFACTOR_RUNBOOK.md). For the
contract schema, use
[EXPERIMENT_CONTRACT.md](../experiments/EXPERIMENT_CONTRACT.md).
### Radiance promotion and KL quality

For qualified Radiance patches use `PYTHONPATH=tools python3 -m bigcherry --engine radiance patch-promote <id> --evidence @file [--profile-only]`. Promotion moves a patch into its configured production set (`serving-core` for Radiance), retires it from **every other patch set and experiment**, and refuses a change that would cause any source to lose that patch. A formerly experimental patch then needs no experiment flag when building the lab source; never keep an empty compatibility experiment.

For Flash-Next output quality, capture deterministic KL evidence with `tools/lab/radiance/helper-kld.json` using `PYTHONPATH=tools python3 -m bigcherry.campaign.benchmark --server-config tools/lab/radiance/helper-kld.json`. Set the model/build/device and `KLD_REF_DIR` inputs from the checked build. Record the reference **once** with `quality.record` and `quality.corpus` in the JSON, then remove those keys and reuse the unchanged reference directory for comparison runs. Preserve reference identity and the result metrics with the promotion evidence.

### Automated promotion (PA45)

After eligible lightweight/full qualification evidence is current, use `bigcherry --engine <name> patch-promote <id>... --evidence @file`. The command requires a real evidence file and, unless `--profile-only` is explicitly selected, at least two distinct `Model:`/`Model-ID:` lines. The file must also carry `Mechanics:`, `Activation:`, `Identity:` and `A/B:` lines (and `No-regression:` for a default-on patch); the command stops before creating anything when one is missing. In the promotion slice it writes the profile-evidence record, makes a rebase report for exactly that patch over production, and runs the promotion gates (G0-G5) on the still-unpromoted patch before it changes any state. It records the evidence in both the patch README under `Promotion record` and `releases/evidence/<id>-promotion.md`, changes package state and recipe membership together, removes promoted patches from experiments, runs patch-local/catalog/governance/recipe tests, `patch-lint`, evidence verification, and a production `patch-rebase-check`, then commits/pushes a short-lived slice and opens the conventional-title PR. For validated optimization patches, patch-lint still requires evidence of the native llama.cpp + BigCherry baseline + BigCherry-with-patch 3-arm comparison. A failed check restores every edited file and does not push a promotion. `--default-on` additionally requires two distinct named models and a single recognized default-off EnvDoc/runtime gate. `--release` remains resumable around the promotion PR merge.
