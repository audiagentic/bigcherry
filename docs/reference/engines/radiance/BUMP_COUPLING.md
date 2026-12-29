# Radiance bump coupling: live preflight

Radiance's pin is `engines/radiance/recipes.toml` (`pinned`,
`pinned-version`). This is a **preflight checklist**, not an independent
inventory snapshot or a semantic acceptance certificate. Read
[PIN_BUMP.md](../../build/PIN_BUMP.md) and
`.claude/skills/bump-radiance/SKILL.md` for the procedure.

## Resolve the current selection

- `engines/radiance/engine.toml` lists the owned components:
  `serving`, `moe-remote`, `libr3`, `libr2`, `libr4d-bc`.
  Each `component.toml` declares `built-against`,
  `[coupling]` source paths, header/ABI, flag/env literals, and (where
  relevant) helper wire identities. The parser and gate in
  `tools/bigcherry/core/component_coupling.py` check the *declared*
  surface against both source and consumer.
- The recipe's `[source.*]` selections, patch `requires` graphs and
  `patch.py` targets are authoritative. The patch catalog and
  `patch-footprint --out-dir <scratch dir>` describe active attachments; the unchanged retired packages and their
  evidence are indexed in `engines/radiance/patches/archive/ARCHIVE.md`.
  Do not use a copied patch-count or path table to decide applicability.
- The active wire is serving **edition 3** from the one flat
  `engines/radiance/components/serving/contract/serving.toml`.
  `bc_contract_check` must regenerate the committed v3 schema and field
  reference without a difference. Namespace names in generated C++ are
  not a second wire edition.
- The deployment authority is each
  `layouts/radiance/test/NAME.yaml`: upstream native settings plus
  a typed `x-bigcherry` subtree on the same sealed bytes. The engine
  inspector and `bc-serve explain NAME --native-config ... --json` must
  agree. Resolution root, YAML digest, parser/build identity, ordered
  devices and fresh room admission belong to the measured native v3
  owner; neither an old catalogue nor a second native-option registry
  supplies values.

## Run the gates, in this order

1. **Candidate identity:** record the exact upstream commit and
   `RAD_ABI_VERSION`; compare the exported layout fingerprint, CMake
   sources, plugin signatures and registered kernels on the same SDK.
   `pin-triage --json` is advisory. A missing ABI, broken coupling
   declaration or native rewrite is a refusal.
   For a preflight before changing the checkout, run
   `python3 -m bigcherry --engine radiance pin-triage TAG --compose --json`
   under the build lease with the ROCm toolchain available. Each named
   source gets a fresh copy of the target. Sources with no patches have
   no touched units. The other sources must apply, pass the rewrite
   check and syntax-check affected GPU units on both architectures.
   A failure in one source leaves the others available for inspection.
   A missing ABI or a possible new shadow fails composition.
   A numeric ABI change alone is advisory. The screen compares literal names in upstream row
   sources with our component sources. Conditional rows can appear,
   and generated names can be missed. Confirm with the built shadow test.
   `pin-bump` updates declared plugin ABI numbers from the target commit
   alongside `built-against`. Built plugin checks remain required.

   Before building a changed pin, set `RADIANCE_SRC` to a checkout with
   both revisions and run
   `python3 -m pytest -q tools/tests/release/test_radiance_launcher_refusals.py`.
   Check that the pin comparison ran without a skip. Review each new
   `RAD_E_*` return against the arguments our rows pass, including optional
   hints such as `no_zero_tail`. Add a host regression test for affected
   calls before advancing `REVIEWED` to the candidate commit. This scan
   covers direct, literally named launchers. Inspect refusals inside
   helpers and generated code separately.
2. **Exact attachment proof:** apply `patch-rebase-check --source NAME`
   separately for each current `[source.*]` (especially the production
   `radiance` composition and diagnostic variants), then
   `patch-rebase-check --all` for any otherwise unselected registered
   package. Resolve `--all` failures by porting a still-needed patch or
   archiving an upstream-superseded package **unchanged** with an
   `ARCHIVE.md` disposition. Re-run both. Component declarations do
   not prove patch semantics or remote wire behavior.
3. **Native rows:** use
   `libr4d/bc_kv_rows.h` as the common declaration/row/chain
   registration site: new geometry needs a matching kernel capability,
   not copied row blocks or arbitrary local-head pins.
4. **Compiled contract and bundle:** run the `pin-bump` coupling drift
   gate, `rewrite/r3_rewrite.py --check`, component builds and CTests,
   `component-plugin-abi`, `bc_contract_check`, lane build, CPU
   smoke and exact-source patch tests. All six component builds must
   match the candidate `built-against`, plugin ABI **and layout**.
   Keep the runtime Python-free; build-time generators are allowed.
5. **Model and runtime acceptance:** check every deployed YAML against
   retired weight formats and new quant scale/KV geometry. An IQ8R
   256-column scale group makes odd V-head TP splits invalid even
   though the rotation is FWHT128; the admission rule must use the
   container's declared group. Explain/preflight all YAMLs offline
   before GPU allocation. Then qualify canary, helper and mixed-rank
   start/stop, fresh/named/stored replay, KLD and interleaved paired
   performance on the *installed* exact bundle. The named-config
   store under `${BC_WORK_ROOT}/cache/named-configs/` keeps one
   measured manifest per reuse key, never fresh resource admission.

A **DECLARED** coupling gate means the corresponding source/header/option
or wire literal is checked. It does not establish end-to-end safety,
model format support, replay equivalence or performance. RUM plans own
remaining semantic acceptance; preserve prior-pin evidence as immutable
history and record newly qualified facts under the new build identity.


## Keeping patches small across bumps

Use the shortest anchor that picks exactly the intended site in the composed
source. When appending fields to a structure, use its closing line alone
when unique. If the closing line is shared, include just enough preceding
text to disambiguate it. Keep upstream whitespace and leave formatting
cleanup out of functional edits.

`patch-lint --json` reports Radiance anchors over 400 UTF-8 bytes, possible
formatting-only replacements and opportunities to use a closing line.
Literal anchors are measured after decoding regex escapes. For patterns,
the size is the regex itself. These are review hints. Shorten an existing
anchor when its patch next changes, then run the composition checks to
prove the attachment on each source.
