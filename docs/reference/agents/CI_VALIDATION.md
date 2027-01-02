# CI validation inventory

| Check | PR | Main push | Release build | Inputs or condition |
| --- | --- | --- | --- | --- |
| Title | Yes | | | PR metadata |
| Line endings | Yes | Yes | | Changed paths and tracked bytes |
| Forbidden terms and names | Yes | Yes | | Changed paths, bytes and current configured terms |
| Core, Radiance, bench, campaign, lab and shared tooling Python tests, with the undefined-name check (pinned ruff) | Core area | Same workflow | | Test/source/fixture trees, runner and dependencies. All run with pytest; `test_ci_test_coverage.py` fails when a test folder has no job |
| Documentation checks: generated pages, and the release events, planning items and instruction blocks the change touches | Always, no build; advisory, not part of ci-pass | | | `.github/scripts/docs_checks.py` |
| Docs catalog, settings and release configuration freshness | Always (advisory); core area | Core workflow | | Generated pages, generator, settings, patch registry, recipes, evidence |
| Release integration tests | Patch area | Same workflow | | Python source and fixtures, release and engine tree |
| Source compile-check unit tests | Patch area and compile-only area | Both workflows | | Same source probe module and fixture |
| Context and primary-root unit tests | Core area and patch area | Both workflows | | Shared unit modules |
| Slice and patch tooling | Patch area | Same workflow | | Slice lab/prune/commands, patch lint relative to base, and patch audit |
| Offline patch/tuning tests and generated-layout/footprint unit tests | Patch area | Same workflow | | Python and native fixtures, vendored pins, patch registry |
| Patch experiment audit | Changed experiments | Full corpus | | Different audit coverage; include the base and audit mode in identity |
| llama.cpp source compile | Compile-only area | Same workflow | | Source pin, patch overlay, compiler and configuration |
| Fork preview and freshness | Fork input area | | | Generated fork files and tooling; follower publishes separately |
| Layout graphs and parse with installed release | Layout area | | | Layouts, latest published bundle identity, validator and SDK |
| Layout-focused serving CTest | Layout area | | | Standalone configured serving build against pinned source; validate overlap with same CTest cases only if build inputs match |
| Radiance driver and jobserver tests | Radiance area | Same workflow | Yes | OCI digest, strict Ninja minimum and Python test files; core's discovery has a different runner |
| Host-only scheduler and named native cases | Radiance area | Same workflow | Yes | Attested staged source, native test harness, serving/cache/scheduling components, OCI digest and lane |
| Compiled patch composition | Radiance area | Same workflow | Yes | Pinned tree plus production patches and plugin wrappers, OCI digest, lane, required compile and architecture coverage |
| Serving session groups | Radiance area | Same workflow | Yes | Serving source/configure headers, layouts, fixtures, OCI digest and lane |
| Remaining Radiance component CTest | Radiance area | Same workflow | Yes | Declared suite, tests and dependencies, OCI digest, lane and exact staged payload bytes |
| Feature keys and layout kernel choices | Radiance area | Same workflow | Yes | Composed option schema, feature catalogue, runtime plugin metadata and layout graphs |
| Exact archive packaging and upload gates | | | Yes | Particular release tag, payload, its manifest and archive checksum; always enforce |
| Existing published-bundle acquisition and rebinding | | | On reusable bundle path | Existing archive bytes and exact target identity; always verify |

Common default trigger is the path selector or an explicit manual run. Main-to-fork docs publication remains enabled.

The strict Radiance driver lane uses a real Ninja jobserver. Its generic
campaign-discovery invocation is a repeat only for cases that execute with
the same fixture and runner. Layout checks use a standalone build and the
latest published runtime for different assertions. The release package
checker enforces a new tag even when execution tests reuse the same bytes.


## Timing

| Required check | Earlier runner time | Parallel CI |
| --- | ---: | ---: |
| Radiance build job | 31m18s | 10m07s |
| PR CI through ci-pass | 43m16s | 19m54s |
| Patch composition | 7m40s | 4m53s |
| Native scheduler main compile | 8m39s | 5m59s |
| Longest serving session CTest shard | 373s | 112s |

The comparable PR runs were [before the split](https://github.com/audiagentic/bigcherry/actions/runs/52665743203)
and [after the split](https://github.com/audiagentic/bigcherry/actions/runs/52676599302).
The previous individual validation measurements came from the
[2140.4.0 release run](https://github.com/audiagentic/bigcherry/actions/runs/52663784445).
The runtime build job in that release took 37m53s. All three independent
validators in the new PR finished before its final build job started.

Documentation-only examples [#4099](https://github.com/audiagentic/bigcherry/pull/4099),
[#4130](https://github.com/audiagentic/bigcherry/pull/4130) and
[#4084](https://github.com/audiagentic/bigcherry/pull/4084) previously waited
7m31s, 7m03s and 6m58s through ci-pass. Documentation-only changes keep the
repository scans and ci-pass; the documentation checks report without blocking. Serving manifest schemas and fixtures remain test
inputs. Generated public pages still publish to the forks.

[Docs-only run #4146](https://github.com/audiagentic/bigcherry/actions/runs/52679978275)
completed in 40 seconds from the title check through ci-pass. Build, test and
preview jobs skipped. The title, line-ending and forbidden-terms checks passed.

llama.cpp-only tests and workflows are outside this coverage. One llama.cpp source-mechanics case,
`test_split_reduce_telemetry.py::test_pristine_apply_replaces_existing_control_flow_without_duplication`, is
deselected in the tuning step. The shared tooling step deselects two HI18 probe cases and one Vulkan audit case
(llama.cpp-only) and one generated-layout case that needs the llama.cpp pin and runs in the patch job.

Release automation has its own page: [RELEASE_AUTOMATION.md](../build/RELEASE_AUTOMATION.md).
