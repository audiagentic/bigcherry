"""Canonical CLI bootstrap, argument parser, and entrypoint.

Owns argparse assembly (``build_parser``) and command dispatch
(``_legacy_main``) for every ``bigcherry`` subcommand. Each subcommand's
handler implementation lives in the sibling ``cli/<domain>.py`` module
(``source.py``, ``patch.py``, ``tuning.py``, ``build.py``, ``experiment.py``,
``diagnostics.py``); this module only wires them into the parser.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .. import __version__
from ..patch import catalog as patch_catalog
from ..source import sources
from ..release import pin as _release_pin
from ..release import ci_bundle as _ci_bundle
from ..release.patch_promote import cmd_patch_promote
from ..tuning.engine_bench import cmd_engine_bench
from . import bump_run, engine_scope, experimental_home, feature_report, kernel_reach
from .build import cmd_build_new
from .diagnostics import cmd_check, cmd_doctor, cmd_status
from .experiment import (
    cmd_experiment_list,
    cmd_experiment_plan,
    cmd_experiment_report,
    cmd_experiment_run,
    cmd_experiment_validate,
)
from .patch import (
    cmd_apply,
    cmd_patch_disposition,
    cmd_patch_doc,
    cmd_patch_explain,
    cmd_patch_graph,
    cmd_patch_gates,
    cmd_patch_lint,
    cmd_patch_rebase_check,
    cmd_patch_status,
    cmd_patch_validate,
    cmd_patch_verify_evidence,
    cmd_patches,
)
from .patch_footprint import cmd_patch_footprint
from .calibration import cmd_calibration
from .accept import cmd_accept
from .profiling import cmd_profile_campaign
from .runtime import cmd_reference_ladder, cmd_runtime_matrix
from .smoke import cmd_smoke_cpu
from .component_tests import cmd_component_tests
from .source import cmd_audit, cmd_pull
from .slice import (
    cmd_slice_finish,
    cmd_slice_prune,
    cmd_slice_start,
    cmd_slice_status,
)
from .remote_run import DEFAULT_STALL_MINUTES, cmd_remote
from .slice_lab import cmd_slice_lab
from .slice_lab_worktrees import cmd_lab_prune, cmd_lab_status
from .tuning import (
    cmd_execution_audit,
    cmd_tuning_rollup,
    cmd_generate,
    cmd_inventory,
    cmd_project_replay,
    cmd_reattest,
    cmd_replay_inspect,
    cmd_tune_campaign,
)

_CLI_DESCRIPTION = """The ``bigcherry`` command line.

One command per stage of taking a new llama.cpp release into production:

    pull -> audit -> apply -> generate -> build

Stages are idempotent, and each refuses to run on a tree that has not passed
the stage before it. That ordering is the whole point: patches are only
meaningful against a tree whose shape has been verified, and a build is only
meaningful against a manifest generated from that same tree.
"""


def _add_selection_args(parser: argparse.ArgumentParser) -> None:
    """The patch-selection flag, shared by every command that selects."""
    parser.add_argument(
        "--source",
        default=None,
        help="canonical v2 [source.*] name (e.g. 'bigcherry') -- the exact, "
        "curated patch-set this source declares. Omit to browse/select "
        "every catalog patch (patches only; apply requires --source, "
        "or --rebase-report).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bigcherry", description=_CLI_DESCRIPTION)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--llama-root",
        default=None,
        help="checkout to read instead of the engine's vendor checkout (the primary checkout's vendor directory the "
        "engine declares)",
    )
    parser.add_argument(
        "--engine",
        dest="global_engine",
        default=None,
        help="engine to act on (engines/<name>/engine.toml); which commands take it: cli/engine_scope.py",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pull = sub.add_parser("pull", help="clone or update the engine's upstream checkout (needs --engine)")
    pull.add_argument(
        "--ref",
        default=None,
        help="tag, branch or sha to check out (e.g. b1234), or 'latest' for "
        "the newest upstream release. Overrides --source.",
    )
    pull.add_argument(
        "--source",
        default=None,
        help="take the ref from this canonical v2 [source.*] name (e.g. 'bigcherry')",
    )
    pull.add_argument(
        "--full",
        action="store_true",
        help="full clone instead of depth-1 (needed to check out "
        "arbitrary older revisions)",
    )
    pull.set_defaults(func=cmd_pull)

    audit = sub.add_parser("audit", help="verify upstream invariants")
    audit.add_argument(
        "--strict",
        action="store_true",
        default=True,
        help="treat warnings as failures (default)",
    )
    audit.add_argument("--no-strict", dest="strict", action="store_false")
    audit.add_argument("-v", "--verbose", action="store_true")
    audit.set_defaults(func=cmd_audit)

    check_cmd = sub.add_parser("check", help="run deterministic local CI gates")
    check_tier = check_cmd.add_mutually_exclusive_group()
    check_tier.add_argument("--quick", action="store_const", const="quick", dest="tier")
    check_tier.add_argument(
        "--default", action="store_const", const="default", dest="tier"
    )
    check_tier.add_argument("--full", action="store_const", const="full", dest="tier")
    check_cmd.add_argument("--fail-fast", action="store_true")
    check_cmd.add_argument("--json", metavar="PATH", default=None)
    check_cmd.set_defaults(func=cmd_check, tier="default")

    remote_cmd = sub.add_parser(
        "remote",
        help="run, track and wait for detached bigcherry runs on a configured GPU host (MEN18)",
    )
    remote_sub = remote_cmd.add_subparsers(dest="remote_action", required=True)

    def _remote_common(parser, *, stall=True):
        parser.add_argument(
            "--host", default=None,
            help="configured [host.*] name; defaults to environment.local.toml default-host",
        )
        if stall:
            parser.add_argument(
                "--stall-minutes", type=float, default=DEFAULT_STALL_MINUTES,
                help="report 'stalled' when the log has not grown for this long (default %(default)s)",
            )
        parser.set_defaults(func=cmd_remote)

    remote_run = remote_sub.add_parser(
        "run", help="preflight the host tree, check out --ref detached and launch `-- <bigcherry args>` detached"
    )
    _remote_common(remote_run, stall=False)
    remote_run.add_argument("--ref", required=True, help="git ref (branch, tag or sha) to check out detached")
    remote_run.add_argument(
        "--allow-busy", action="store_true",
        help="skip only the busy-GPU process check (the tree lease and clean checkout are still required)",
    )
    remote_run.add_argument("argv", nargs=argparse.REMAINDER, help="-- <bigcherry args> (carry their own --engine)")

    remote_status = remote_sub.add_parser("status", help="running / done / failed / stalled for one run")
    _remote_common(remote_status)
    remote_status.add_argument("run_id")

    remote_wait = remote_sub.add_parser("wait", help="block until a run is done/failed/stalled, then print its log tail")
    _remote_common(remote_wait)
    remote_wait.add_argument("run_id")
    remote_wait.add_argument("--timeout", type=float, default=None, help="seconds; exit 124 if still running")
    remote_wait.add_argument("--poll", type=float, default=15.0, help="seconds between status polls")
    remote_wait.add_argument("--tail", type=int, default=40, help="log lines to print")

    remote_list = remote_sub.add_parser("list", help="recent runs on the host, newest first")
    _remote_common(remote_list)
    remote_list.add_argument("--limit", type=int, default=10)

    slice_cmd = sub.add_parser(
        "slice", help="manage short-lived branches used by the trunk workflow"
    )
    slice_sub = slice_cmd.add_subparsers(dest="slice_command", required=True)
    slice_start = slice_sub.add_parser(
        "start", help="create a slice branch and linked worktree from origin/main"
    )
    slice_start.add_argument("branch")
    slice_start.add_argument("--remote", default="origin")
    slice_start.add_argument("--base", default="main")
    slice_start.add_argument("--why", required=True, help="what the branch is for (recorded in WORKTREE.md)")
    slice_start.add_argument(
        "--carry",
        action="store_true",
        help="move tracked uncommitted primary-checkout changes into the new worktree",
    )
    slice_start.set_defaults(func=cmd_slice_start)

    slice_finish = slice_sub.add_parser(
        "finish", help="remove a completed slice worktree and branch"
    )
    slice_finish.add_argument("branch")
    slice_finish.add_argument("--remote", default="origin")
    slice_finish.add_argument("--base", default="main")
    slice_finish.set_defaults(func=cmd_slice_finish)

    slice_status_cmd = slice_sub.add_parser(
        "status", help="show slice worktrees, pull requests and main divergence"
    )
    slice_status_cmd.add_argument("--remote", default="origin")
    slice_status_cmd.add_argument("--base", default="main")
    slice_status_cmd.add_argument(
        "--lab",
        action="store_true",
        help="show the configured lab host's worktrees instead of the local checkout",
    )
    slice_status_cmd.add_argument(
        "--host",
        default=None,
        help="with --lab: configured [host.*] name; defaults to environment.local.toml default-host",
    )
    slice_status_cmd.set_defaults(
        func=lambda a: cmd_lab_status(a) if a.lab else cmd_slice_status(a)
    )

    slice_lab = slice_sub.add_parser(
        "lab", help="run a detached slice worktree on a configured lab host"
    )
    slice_lab.add_argument("branch")
    slice_lab.add_argument(
        "--host",
        default=None,
        help="configured [host.*] name; defaults to environment.local.toml default-host",
    )
    slice_lab.add_argument("--dry-run", action="store_true")
    slice_lab.add_argument("script", nargs="+")
    slice_lab.set_defaults(func=cmd_slice_lab)

    slice_prune = slice_sub.add_parser(
        "prune",
        help="list merged branches and orphaned worktrees; remove them with --apply",
    )
    slice_prune.add_argument("--remote", default="origin")
    slice_prune.add_argument("--base", default="main")
    slice_prune.add_argument("--stale-days", type=int, default=14)
    slice_prune.add_argument(
        "--apply",
        action="store_true",
        help="delete eligible merged branches and clean orphaned worktrees",
    )
    slice_prune.add_argument(
        "--lab",
        action="store_true",
        help="prune the configured lab host's removable worktrees instead of the local checkout",
    )
    slice_prune.add_argument(
        "--host",
        default=None,
        help="with --lab: configured [host.*] name; defaults to environment.local.toml default-host",
    )
    slice_prune.set_defaults(
        func=lambda a: cmd_lab_prune(a) if a.lab else cmd_slice_prune(a)
    )

    apply_cmd = sub.add_parser("apply", help="apply the overlay and patches")
    apply_cmd.add_argument(
        "--dry-run", action="store_true", help="report what would change, write nothing"
    )
    apply_cmd.add_argument(
        "--force", action="store_true", help="patch even without a passing audit"
    )
    apply_cmd.add_argument(
        "--rebase-report",
        metavar="PATH",
        default=None,
        help=(
            "PA16 patch-rebase-check report authorizing an exact known-good "
            "subset; requires --known-good, and must not be combined with "
            "--source"
        ),
    )
    apply_cmd.add_argument(
        "--known-good",
        action="store_true",
        help=(
            "apply only the dependency-closed known-good subset proven by "
            "--rebase-report; a stale report (any bound identity mismatch) "
            "fails closed"
        ),
    )
    _add_selection_args(apply_cmd)
    apply_cmd.set_defaults(func=cmd_apply)

    patch_rebase_check_cmd = sub.add_parser(
        "patch-rebase-check",
        help=(
            "PA16: probe patch applicability against the current upstream "
            "revision in an isolated detached worktree; observational, "
            "never advances release stage"
        ),
    )
    rebase_selection = patch_rebase_check_cmd.add_mutually_exclusive_group(
        required=True
    )
    rebase_selection.add_argument(
        "--source",
        default=None,
        help="probe the exact logical patch selection for this canonical "
        "v2 [source.*] name (e.g. 'bigcherry')",
    )
    rebase_selection.add_argument(
        "--all",
        dest="all_patches",
        action="store_true",
        help="probe every non-rejected logical patch in the registry",
    )
    rebase_qualifier = patch_rebase_check_cmd.add_mutually_exclusive_group()
    rebase_qualifier.add_argument(
        "--experiment",
        default=None,
        help="named [experiment.*] selection layered over --source (PA34)",
    )
    rebase_qualifier.add_argument(
        "--focal-overlay",
        dest="focal_overlay",
        metavar="PATCH_ID",
        default=None,
        help=(
            "layer exactly one focal patch's REQUIRES closure over --source "
            "(PA34); never an arbitrary user patch list"
        ),
    )
    patch_rebase_check_cmd.add_argument(
        "--json",
        metavar="PATH",
        default=None,
        help="atomically write the structured patch-rebase report here",
    )
    patch_rebase_check_cmd.add_argument(
        "--context-lines",
        type=int,
        default=3,
        help="bounded reconciliation context lines around a failed anchor (default: 3)",
    )
    patch_rebase_check_cmd.set_defaults(func=cmd_patch_rebase_check)

    feature_report.register(sub)
    kernel_reach.register(sub)
    bump_run.register(sub)
    experimental_home.register(sub)
    patch_footprint_cmd = sub.add_parser(
        "patch-footprint",
        help="report the lexical footprint of composed engine patch definitions",
    )
    patch_footprint_cmd.add_argument("--out-dir", type=Path, required=True, help="directory to write the report into")
    patch_footprint_cmd.set_defaults(func=cmd_patch_footprint)

    patch_doc_cmd = sub.add_parser(
        "patch-doc",
        help=(
            "merge the selected patches' SUMMARY.md into one release doc, "
            "alongside the llama.cpp/bigcherry revisions it was built against"
        ),
    )
    patch_doc_selection = patch_doc_cmd.add_mutually_exclusive_group(required=True)
    patch_doc_selection.add_argument(
        "--source",
        default=None,
        help="document the exact logical patch selection for this "
        "canonical v2 [source.*] name (e.g. 'bigcherry')",
    )
    patch_doc_selection.add_argument(
        "--all",
        dest="all_patches",
        action="store_true",
        help="document every non-rejected/superseded logical patch in the registry",
    )
    patch_doc_cmd.add_argument(
        "--out",
        metavar="PATH",
        default=None,
        help="write the merged release doc here (default: print to stdout)",
    )
    patch_doc_cmd.set_defaults(func=cmd_patch_doc)

    patches_cmd = sub.add_parser(
        "patches",
        help="list patches with group, state and upstream status",
    )
    patches_cmd.add_argument("--llama-root", default=None)
    _add_selection_args(patches_cmd)
    patches_cmd.add_argument(
        "--kind",
        default=None,
        choices=patch_catalog.KINDS,
        help="filter to engines/llamacpp/patches/catalog.toml's kind (framework|upstream-backport|"
        "enhancement) -- the metadata substitute for a physical folder split "
        "(RE41: browsability metadata instead of a directory split; "
        "patch-system PA02 keeps it metadata-first)",
    )
    patches_cmd.add_argument(
        "--backend",
        default=None,
        choices=patch_catalog.BACKENDS,
        help="filter to engines/llamacpp/patches/catalog.toml's backend (hip|vulkan|agnostic)",
    )
    patches_cmd.add_argument(
        "--origin",
        default=None,
        choices=patch_catalog.ORIGINS,
        help="filter to engines/llamacpp/patches/catalog.toml's origin (local|upstream-commit|"
        "upstream-pr|external-fork)",
    )
    patches_cmd.set_defaults(func=cmd_patches)

    patch_status_cmd = sub.add_parser(
        "patch-status",
        help="EC19: computed plan/patch/contract lifecycle status, not "
        "hand-maintained prose -- source-pinned/materialized/build-state/"
        "contracted per RD/EX/HI plan item",
    )
    patch_status_cmd.add_argument(
        "--item",
        default=None,
        help="show only this plan-item (e.g. RD21) instead of every item "
        "with any signal",
    )
    patch_status_cmd.set_defaults(func=cmd_patch_status)

    patch_explain_cmd = sub.add_parser(
        "patch-explain",
        help="RE43: everything known about one patch -- source, plan, "
        "requires/conflicts, which sources/experiments select it, "
        "state, content hash, files touched",
    )
    patch_explain_cmd.add_argument(
        "patch_id", help="e.g. 1217_rd44_graph_opt_default_rdna35"
    )
    patch_explain_cmd.set_defaults(func=cmd_patch_explain)

    patch_graph_cmd = sub.add_parser(
        "patch-graph",
        help="RE43: textual REQUIRES/CONFLICTS dependency topology",
    )
    patch_graph_cmd.add_argument(
        "--roots",
        action="append",
        default=None,
        help="restrict to this patch's real dependency closure (repeatable); "
        "omit to show every patch with any requires/conflicts edge",
    )
    patch_graph_cmd.set_defaults(func=cmd_patch_graph)

    patch_verify_evidence_cmd = sub.add_parser(
        "patch-verify-evidence",
        help="HI83: verify that every STATE='validated' patch has current "
        "matching validation evidence (observational only -- not wired "
        "into apply/build)",
    )
    patch_verify_evidence_cmd.add_argument(
        "patch_id",
        nargs="?",
        default=None,
        help="check only this patch instead of every patch in the catalog",
    )
    patch_verify_evidence_cmd.add_argument("--json", action="store_true")
    patch_verify_evidence_cmd.add_argument(
        "--no-legacy-grandfather",
        action="store_true",
        help="require real HI83 evidence; do not accept the one-time legacy baseline",
    )
    patch_verify_evidence_cmd.set_defaults(func=cmd_patch_verify_evidence)

    patch_lint_cmd = sub.add_parser(
        "patch-lint", help="lint patch metadata without mutation"
    )
    patch_lint_cmd.add_argument("--json", action="store_true")
    patch_lint_cmd.set_defaults(func=cmd_patch_lint)

    compose_cmd = sub.add_parser(
        "patch-compose-check",
        help="materialise a patch composition and check the native rewrites (gate 1) and the compile of the units it touches (gate 2)",
    )
    compose_cmd.add_argument("--source", default=None, help="the source whose patches form the base (default: the engine's promotion source; '' for none)")
    compose_cmd.add_argument("--experiment", help="an experiment of recipes.toml to add to the source")
    compose_cmd.add_argument("--patch", action="append", help="an extra patch id (repeat; dependencies must be listed)")
    compose_cmd.add_argument("--only-patch", action="append",
                             help="compile only the units these patches touch (the whole composition is still applied)")
    compose_cmd.add_argument("--arch", default="gfx1100,gfx1201", help="comma list of architectures to compile for")
    compose_cmd.add_argument("--compile", choices=("none", "syntax", "full"), default="syntax",
                             help="gate 2: none, 2a (syntax only, host and device passes) or 2b (real compile)")
    compose_cmd.add_argument("--tree", help="check an already materialised source tree instead of building one")
    compose_cmd.add_argument("--touched", action="append", help="with --tree: a file the patches edit (relative to the source root)")
    compose_cmd.add_argument("--keep", action="store_true", help="keep the materialised tree")
    compose_cmd.add_argument("--require-compile", action="store_true", help="fail when gate 2 compiled nothing (no compiler or cmake), for CI")
    compose_cmd.add_argument("--jobs", type=int, default=1, help="maximum concurrent compiler invocations")
    compose_cmd.add_argument("--json", action="store_true")
    compose_cmd.set_defaults(func=lambda args: __import__("bigcherry.patch.compose_check", fromlist=["main"]).main(args))

    patch_promote_cmd = sub.add_parser(
        "patch-promote",
        help="PA45: promote qualified patches and open the slice pull request",
    )
    patch_promote_cmd.add_argument("patch_ids", nargs="+")
    patch_promote_cmd.add_argument(
        "--evidence",
        required=True,
        help="qualification evidence file, specified as @path",
    )
    patch_promote_cmd.add_argument(
        "--default-on",
        action="store_true",
        help="flip one declared default-off runtime flag; requires two named models",
    )
    patch_promote_cmd.add_argument(
        "--profile-only",
        action="store_true",
        help="allow profile-scoped promotion evidence without a second model line",
    )
    patch_promote_cmd.add_argument(
        "--diagnostic",
        action="store_true",
        help="qualify diagnostics on mechanics and activation only, without production admission",
    )
    patch_promote_cmd.add_argument(
        "--diagnostic-source",
        metavar="SOURCE",
        help="with --diagnostic: the diagnostic source a patch joins when it is only in an experiment today",
    )
    patch_promote_cmd.add_argument(
        "--release",
        action="store_true",
        help="finish the release-please release when its PR exists; otherwise report pending",
    )
    patch_promote_cmd.set_defaults(func=cmd_patch_promote)

    engine_bench_cmd = sub.add_parser(
        "engine-bench",
        help="MEN03: launch a declared engine's server, measure prefill and decode per depth, write one result record",
    )
    engine_bench_cmd.add_argument("--engine", required=True, help="engine name (engines/<name>/engine.toml)")
    engine_bench_cmd.add_argument("--binary", required=True, help="the engine's server binary")
    engine_bench_cmd.add_argument("--model", required=True, help="model file, directory or repository id")
    engine_bench_cmd.add_argument("--out", required=True, help="output directory")
    engine_bench_cmd.add_argument("--depth", nargs="+", required=True, help="prompt depths in tokens")
    engine_bench_cmd.add_argument("--corpus", default=None, help="accepted for compatibility; the bench reads its corpus from bench.server_completion --corpus")
    engine_bench_cmd.add_argument("--label", default="run", help="names the log and result files")
    engine_bench_cmd.add_argument("--reps", type=int, default=2)
    engine_bench_cmd.add_argument("--decode", type=int, default=512)
    engine_bench_cmd.add_argument(
        "--port", type=int, default=None,
        help="server port; default: the host's test-port, or a free port if none is configured",
    )
    engine_bench_cmd.add_argument("--health-timeout", type=int, default=2400)
    engine_bench_cmd.add_argument(
        "--shutdown", choices=("http", "sigint"), default=None,
        help="default: as the engine declares; sigint for a build without the engine's shutdown route",
    )
    engine_bench_cmd.add_argument("--env", action="append", help="NAME=VALUE for the server process; repeatable")
    engine_bench_cmd.add_argument("--unset", action="append", help="environment name the server must not inherit")
    engine_bench_cmd.add_argument(
        "server_args", nargs="*", help="after --: further server flags, passed through unchanged"
    )
    engine_bench_cmd.set_defaults(func=cmd_engine_bench)

    patch_gates_cmd = sub.add_parser(
        "patch-gates",
        help="evaluate the shared PA21 patch gates for one exact composition",
    )
    patch_gates_cmd.add_argument("patch_id", help="canonical patch ID to evaluate")
    patch_gates_cmd.add_argument(
        "--intent",
        required=True,
        choices=("validate", "promote", "build", "rebase"),
        help="operation whose PA21 gate applicability should be evaluated",
    )
    patch_gates_cmd.add_argument(
        "--source",
        default=None,
        help="canonical v2 source name; required for build and rebase",
    )
    gates_qualifier = patch_gates_cmd.add_mutually_exclusive_group()
    gates_qualifier.add_argument(
        "--experiment",
        default=None,
        help="named [experiment.*] selection layered over --source (PA34)",
    )
    gates_qualifier.add_argument(
        "--focal-overlay",
        dest="focal_overlay",
        action="store_true",
        help=(
            "evaluate the --source composition with the focal patch's own "
            "REQUIRES closure layered over it (PA34)"
        ),
    )
    patch_gates_cmd.add_argument(
        "--rebase-report",
        metavar="PATH",
        help="PA16 report used by G2 when the intent includes rebase freshness",
    )
    patch_gates_cmd.add_argument(
        "--all-report",
        metavar="PATH",
        help="all-patches PA16 report used by the G6 disposition-coverage gate",
    )
    patch_gates_cmd.add_argument(
        "--diagnostic",
        action="store_true",
        help="evaluate PROMOTE for diagnostic rather than validated lifecycle target",
    )
    patch_gates_cmd.add_argument(
        "--no-legacy-grandfather",
        action="store_true",
        help="require a qualifying evidence record instead of the one-time legacy baseline",
    )
    patch_gates_cmd.add_argument(
        "--json",
        action="store_true",
        help="emit stable machine-readable output",
    )
    patch_gates_cmd.add_argument(
        "--llama-root",
        default=argparse.SUPPRESS,
        help="llama.cpp checkout (also accepted as the global option)",
    )
    patch_gates_cmd.set_defaults(func=cmd_patch_gates)

    patch_disposition_cmd = sub.add_parser(
        "patch-disposition",
        help="record/list/clear a revision-bound known_broken disposition (HI152)",
    )
    disposition_sub = patch_disposition_cmd.add_subparsers(
        dest="disposition_action", required=True
    )
    disposition_set = disposition_sub.add_parser(
        "set", help="record a known_broken disposition for one patch"
    )
    disposition_set.add_argument("--patch-id", required=True)
    disposition_set.add_argument(
        "--failure-status",
        required=True,
        help="e.g. FAILED_NEEDS_RECONCILIATION, QUARANTINED",
    )
    disposition_set.add_argument("--reason", required=True)
    disposition_set.add_argument("--owner", required=True)
    disposition_set.add_argument("--tracking-item", required=True)
    disposition_sub.add_parser("list", help="list recorded dispositions").add_argument(
        "--json", action="store_true"
    )
    disposition_clear = disposition_sub.add_parser("clear", help="remove a disposition")
    disposition_clear.add_argument("--patch-id", required=True)
    patch_disposition_cmd.set_defaults(func=cmd_patch_disposition)

    patch_validate_cmd = sub.add_parser(
        "patch-validate",
        help="PA33: execute declared validation through PA34+PA36 authorities",
    )
    patch_validate_cmd.add_argument("patch_id", nargs="?", default=None)
    patch_validate_cmd.add_argument("--json", action="store_true")
    patch_validate_cmd.add_argument("--no-legacy-grandfather", action="store_true")
    # PA33: selector arguments (PA34 canonical selector resolver)
    patch_validate_cmd.add_argument("--source", default=None,
        help="PA34: canonical source selector")
    patch_validate_cmd.add_argument("--experiment", default=None,
        help="PA34: experiment qualifier (requires --source)")
    patch_validate_cmd.add_argument("--focal-overlay", action="store_true",
        help="PA34: focal overlay qualifier (requires --source)")
    # PA33: producer arguments (PA36 patch-local producer)
    patch_validate_cmd.add_argument("--validation-producer", default=None,
        metavar="PATCH/PRODUCER_ID",
        help="PA36: select one patch-local validation producer")
    patch_validate_cmd.add_argument("--producer-input", action="append",
        default=[], metavar="NAME=VALUE",
        help="PA36: repeatable producer input (NAME=VALUE)")
    patch_validate_cmd.add_argument("--producer-corpus", default=None,
        metavar="PATH",
        help="PA36: text corpus for ProducerContext.corpus")
    # PA33: platform/device arguments
    patch_validate_cmd.add_argument("--amdgpu-targets", default=None,
        help="PA36: AMD GPU targets (e.g., gfx1100;gfx1201;gfx1030)")
    patch_validate_cmd.add_argument("--device-map", default=None,
        help="PA36: device map (e.g., gfx1100=0,1)")
    patch_validate_cmd.add_argument("--hip-path", default=None,
        help="PA36: HIP path")
    # PA33: model/corpus arguments
    patch_validate_cmd.add_argument("--model", default=None,
        help="PA36: model path")
    # PA33: workdir/worktree arguments
    patch_validate_cmd.add_argument("--workdir", default=None,
        help="PA36: workdir path")
    patch_validate_cmd.add_argument("--worktree-root", default=None,
        help="PA36: worktree root path")
    patch_validate_cmd.add_argument("--baseline-source", default=None,
        help="PA36: baseline source (e.g., bigcherry-tuning)")
    patch_validate_cmd.set_defaults(func=cmd_patch_validate)

    from . import workload
    workload.register(sub)
    from . import results as results_cli
    results_cli.register(sub)

    sources.register(sub)

    repin = sub.add_parser(
        "repin", help="move the engine's recipes pin to the newest upstream release (needs --engine)"
    )
    repin.add_argument(
        "--ref",
        default=None,
        help="pin to this ref instead of querying for the newest release",
    )
    repin.set_defaults(func=cmd_repin)

    pin_status_cmd = sub.add_parser(
        "pin-status",
        help=(
            "name the pin state of this tree (and configured remotes): "
            "consistent / mid-rebase / drift; --strict = pipeline preflight, "
            "--complete = bump-completion gate"
        ),
    )
    mode = pin_status_cmd.add_mutually_exclusive_group()
    mode.add_argument(
        "--strict",
        action="store_true",
        help="pipeline preflight: fail on drift/unavailable/"
        "unresolvable-pin/uncommitted-transition of the "
        "gated tree",
    )
    mode.add_argument(
        "--complete",
        action="store_true",
        help="bump-completion gate: every required tree "
        "reachable, converged and consistent",
    )
    pin_status_cmd.add_argument(
        "--json", action="store_true", help="machine-readable report"
    )
    remotes = pin_status_cmd.add_mutually_exclusive_group()
    remotes.add_argument(
        "--remote", default=None, help="probe only this configured tree"
    )
    remotes.add_argument(
        "--all-remotes", action="store_true", help="probe every configured tree"
    )
    pin_status_cmd.set_defaults(func=cmd_pin_status)

    from ..release import engine_fork
    fork = sub.add_parser("engine-fork", help="generate a local Radiance release repository")
    actions = fork.add_subparsers(dest="action", required=True)
    generate = actions.add_parser("generate")
    generate.add_argument("tag")
    generate.add_argument("--output", required=True)
    generate.add_argument("--github", required=True, help="public owner/repository for source tag links")
    generate.add_argument("--title", required=True)
    generate.add_argument("--upstream", help="full local Radiance clone")
    generate.add_argument("--receipt", help="runtime asset receipt JSON")
    generate.add_argument("--packaging", action="store_true",
                          help="also edit upstream's packaging files for BigCherry's image (engines/radiance/fork)")
    generate.set_defaults(func=engine_fork.run)
    from ..release import engine_fork_sync
    for action in ("status", "reconcile"):
        sync = actions.add_parser(action)
        sync.add_argument("--upstream", help="full local Radiance clone")
        sync.add_argument("--github", default="audiagentic/bigcherry-radiance", help="public owner/repository for source tag links")
        sync.add_argument("--dry-run", action="store_true", help="retain a local preview without pushing")
        sync.set_defaults(func=engine_fork_sync.run)
    from ..release import engine_fork_follow
    follow = actions.add_parser("follow", help="add a generated main commit to each fork's version branch")
    follow.add_argument("--generated", required=True, help="the bare repository `generate` wrote")
    follow.add_argument("--commit", required=True, help="the BigCherry commit it was generated from")
    follow.add_argument("--dry-run", action="store_true")
    follow.set_defaults(func=engine_fork_follow.run)
    needs = actions.add_parser("needs-build", help="say whether a generated commit changes more than the fork's pages")
    needs.add_argument("--generated", required=True, help="the bare repository `generate` wrote")
    needs.add_argument("--against", required=True, help="a local copy of the fork")
    needs.set_defaults(func=engine_fork_follow.run_needs_build)
    mirror = actions.add_parser("sync-upstream", help="copy new upstream releases to each fork host")
    mirror.add_argument("--source", help="upstream copy to read (default: engine.toml's upstream)")
    mirror.add_argument("--upstream", help="full local Radiance clone")
    mirror.add_argument("--dry-run", action="store_true", help="list what would be pushed and push nothing")
    mirror.set_defaults(func=engine_fork_sync.run)

    from ..release import engine_fork_protect
    guard = actions.add_parser("check-protection", help="read the fork host's branch and tag rules (changes nothing)")
    guard.set_defaults(func=engine_fork_protect.run)

    from ..release import engine_fork_default
    head = actions.add_parser("default-branch", help="set the new fork host's default branch to its newest bc/<tag>")
    head.add_argument("--dry-run", action="store_true", help="say what would be set and change nothing")
    head.set_defaults(func=engine_fork_default.run)

    pin_triage_cmd = sub.add_parser(
        "pin-triage",
        help="read-only pin diff, managed-patch exposure, rewrite drift and verified anchor repairs",
    )
    pin_triage_cmd.add_argument("--compose", action="store_true", help="apply each source and syntax-check touched GPU units on target copies")
    pin_triage_cmd.add_argument("target", help="upstream tag or commit to assess")
    pin_triage_cmd.add_argument("--json", action="store_true", help="machine-readable report")
    pin_triage_cmd.add_argument(
        "--no-repair", dest="repair", action="store_false",
        help="exposure and drift only: skip proposing and verifying anchor repairs",
    )
    pin_triage_cmd.set_defaults(func=cmd_pin_triage)

    pin_bump_cmd = sub.add_parser(
        "pin-bump",
        help="single-tree pin-bump orchestrator (HI153): repin -> pull -> "
        "audit -> patch-lint -> coverage -> apply -> compile -> lane-build -> cpu-smoke -> reaudit, stopping "
        "with a structured JSON failure envelope on anything not "
        "provably safe to auto-proceed past. Multi-tree sequencing is "
        "still manual -- run `pin-status --complete --all-remotes` "
        "afterward on each required tree.",
    )
    pin_bump_cmd.add_argument(
        "target", help="upstream ref/tag to bump to (e.g. b10680)"
    )
    pin_bump_cmd.add_argument(
        "--source",
        default=None,
        help="canonical v2 [source.*] selector for this run (default: "
        "'bigcherry' on a fresh run). A --resume with no selector "
        "reuses the run's original one.",
    )
    pin_bump_cmd.add_argument(
        "--platform",
        default=None,
        help="recipe [platform.*] the compile gate configures its build with (compilers, options, GPU targets), the same "
        "platform `bigcherry build --lane` uses. Required by engines whose compile gate builds (radiance); a --resume "
        "with none reuses the run's saved one.",
    )
    pin_bump_cmd.add_argument(
        "--build",
        dest="build_profile",
        default=None,
        help="recipe [build.*] profile of the lane-build phase (MEN16): the bumped engine is built through the lane "
        "<--source>:<--build>:<--platform> and the cpu-smoke phase runs on that build. No default; required (with "
        "--platform) unless --cpu-smoke-build or --skip-cpu-smoke is given. A --resume with none reuses the saved one.",
    )
    pin_bump_cmd.add_argument("--resume", action="store_true")
    pin_bump_cmd.add_argument(
        "--skip-compile",
        action="store_true",
        help="explicitly skip the source compile phase; the skip is recorded in the release record",
    )
    pin_bump_cmd.add_argument(
        "--cpu-smoke-build",
        default=None,
        help="explicit override: smoke this build directory of the bumped engine instead of building the lane. The "
        "lane-build phase is skipped and recorded as skipped-by-override in the resume state",
    )
    pin_bump_cmd.add_argument(
        "--skip-cpu-smoke",
        action="store_true",
        help="explicitly skip the cpu-smoke phase; the skip is recorded in the resume state",
    )
    pin_bump_cmd.add_argument(
        "--accept",
        action="store_true",
        help="after cpu-smoke, run the engine's hardware acceptance (`accept`, MEN17) against its stored baselines and "
        "record the result in the release record. Needs the GPUs and the environment the acceptance configs name; "
        "not the default",
    )
    pin_bump_cmd.add_argument("--report-dir", default=None)
    pin_bump_cmd.add_argument("--through-build", action="store_true",
                              help="pause at the saved lane before smoke and hardware checks, resume to finish")
    pin_bump_cmd.add_argument("--experiment", help="candidate experiment for the Radiance lane")
    pin_bump_cmd.set_defaults(func=cmd_pin_bump)

    accept_cmd = sub.add_parser(
        "accept",
        help="post-bump hardware acceptance (MEN17): run the engine's declared acceptance configs through the server "
        "comparison, compare against its stored baselines and exit non-zero on any regression",
    )
    accept_cmd.add_argument(
        "--only", action="append", default=None, metavar="ENTRY",
        help="run only this acceptance entry (engine.toml [[acceptance]] name); may repeat. Default: every entry",
    )
    accept_cmd.add_argument("--output", required=True, help="new directory for the runs and the evidence (acceptance.json)")
    accept_cmd.add_argument("--candidate-state-dir", type=Path, default=None,
                            help="existing pin-bump report directory containing the verified candidate lane receipt")
    accept_cmd.set_defaults(func=cmd_accept)

    smoke_cpu_cmd = sub.add_parser(
        "smoke-cpu",
        help="RAM-only engine smoke (MEN15): serve the engine's declared tiny model on the CPU with no GPU visible, "
        "run 3 greedy completions twice (non-empty, identical), record wall time and peak RSS, shut down gracefully",
    )
    smoke_cpu_cmd.add_argument("--build", required=True, help="the engine's build directory (holds bin/ and the runtime)")
    smoke_cpu_cmd.add_argument(
        "--model-root", default=None,
        help="directory the [smoke.cpu] model path is relative to (default: $BC_MODEL_ROOT, then the host's model-root)",
    )
    smoke_cpu_cmd.add_argument("--out", default=None, help="result directory (default: <work>/cpu-smoke/<engine>)")
    smoke_cpu_cmd.add_argument(
        "--shutdown", choices=("http", "sigint"), default=None,
        help="default: as the engine declares; sigint for a build without the engine's shutdown route",
    )
    smoke_cpu_cmd.set_defaults(func=cmd_smoke_cpu)

    component_tests_cmd = sub.add_parser(
        "component-tests",
        help="card-free component tests: build each component's declared [test] targets in a lane build's component "
        "trees and run exactly those with ctest, one log per component (the run the pin-bump gate makes)",
    )
    component_tests_cmd.add_argument("--build", required=True, help="the lane's build directory (holds components/)")
    component_tests_cmd.add_argument("--suite", choices=("all", "session", "without-session"), default="all",
                                     help="select all tests or one side of the serving-session split")
    component_tests_cmd.set_defaults(func=cmd_component_tests)

    release_notes_cmd = sub.add_parser(
        "release-notes",
        help="per-bump release notes: write docs/releases/notes/<prefix><llama tag>.md "
        "from the ledger, the patch registry and the bump's release record "
        "(config/release.toml). release-please publishes them with the release.",
    )
    release_notes_cmd.add_argument("llama_tag", help="upstream release tag of the completed bump (e.g. b11402)")
    release_notes_cmd.add_argument("--ref", default="HEAD", help="release commit (default: HEAD)")
    release_notes_cmd.add_argument("--stdout", action="store_true", help="print the notes instead of writing the file")
    release_notes_cmd.add_argument("--version", default=None, help="release version <llama build>.<minor>.<patch> (default: <build>.0.0)")
    release_notes_cmd.set_defaults(func=cmd_release_notes)

    pin_release_cmd = sub.add_parser(
        "pin-release",
        help="release a completed pin bump in one resumable command: completion gate "
        "(pin-status --complete --all-remotes) -> release record + transition marker -> "
        "release notes + package release-as -> checked work-branch PR -> release-please PR -> "
        "wait for the bc-llamacpp-<version> tag -> clear release-as by PR -> sync the work branch.",
    )
    pin_release_cmd.add_argument("llama_tag", help="upstream release tag of the completed bump (e.g. b11474)")
    pin_release_cmd.add_argument(
        "--evidence", default="",
        help="hardware evidence that makes the bump releasable (build, smoke, A/B result); text, or @file. "
        "Recorded verbatim in the release record; required until the record carries it",
    )
    pin_release_cmd.add_argument(
        "--summary", default="",
        help="Radiance public release summary in Markdown, or @file. Required for an initial release record; "
             "internal --evidence is kept out of the GitHub release description",
    )
    pin_release_cmd.add_argument(
        "--through", default="sync", choices=("gate", "record", "notes", "main", "release", "unpin", "sync"),
        help="stop after this phase (default: sync, the whole release)",
    )
    pin_release_cmd.add_argument(
        "--bump", choices=("minor", "patch"), default=None,
        help="a further release on a pin that is already released: raise minor (features) or patch (fixes)",
    )
    pin_release_cmd.add_argument("--version", default=None, help="state the version (<llama build>.<minor>.<patch>) instead of deriving it")
    pin_release_cmd.add_argument("--dry-run", action="store_true", help="print concrete read-only actions and release versions")
    pin_release_cmd.add_argument(
        "--yes", action="store_true",
        help="confirm the release (the tag is produced by merging release-please's PR) without asking. Without it a terminal is asked "
        "once before that phase, and with no terminal the command stops before tagging, finished phases recorded",
    )
    pin_release_cmd.set_defaults(func=cmd_pin_release)

    _ci_bundle.add_parser(sub)

    replay_inspect_cmd = sub.add_parser(
        "replay-inspect",
        help=(
            "HI15/HI16: inspect the registry and a replay cache through the "
            "real C++ loader; --manifest adds catalog<->registry agreement"
        ),
    )
    replay_inspect_cmd.add_argument(
        "cache",
        nargs="?",
        default=None,
        help="replay cache to inspect (omit for registry only)",
    )
    replay_inspect_cmd.add_argument(
        "--manifest",
        default=None,
        help="build manifest JSON; check catalog<->registry agreement",
    )
    replay_inspect_cmd.add_argument(
        "--tool",
        default=None,
        help="path to the hip-autotune-inspect binary "
        "(default: $BIGCHERRY_INSPECT_TOOL, then build dirs)",
    )
    replay_inspect_cmd.add_argument(
        "--tool-interpreter",
        nargs="*",
        default=None,
        metavar="ARG",
        help="command prefix for invoking the tool (e.g. a python script "
        "stand-in); the tool path is appended to it",
    )
    replay_inspect_cmd.add_argument(
        "--json", action="store_true", help="machine-readable report"
    )
    replay_inspect_cmd.set_defaults(func=cmd_replay_inspect)

    execution_audit_cmd = sub.add_parser(
        "execution-audit",
        help=(
            "per-promoted-key execution audit: does a tuned kernel actually "
            "launch? An exact replay cache hit proves compatibility, not "
            "tuned execution -- see tools/bigcherry/tuning/execution_audit.py"
        ),
    )
    execution_audit_cmd.add_argument(
        "--promoted",
        required=True,
        help="promoted.jsonl from a tune campaign",
    )
    execution_audit_cmd.add_argument(
        "--hit-log",
        default=None,
        help="GGML_HIP_DISPATCH_HIT_LOG output from a "
        "GGML_HIP_REPLAY_DIAGNOSTICS build; omit if no diagnostic run exists "
        "yet -- every promoted key will then classify as NOT_EXECUTED, which "
        "is the honest answer, not an error",
    )
    execution_audit_cmd.add_argument(
        "--e2e-verdicts",
        default=None,
        help="optional JSON object {dispatch_digest: 'improved'|'regressed'} "
        "transcribed from a real end-to-end comparison (e.g. a HI168-style "
        "baseline); never inferred by this command",
    )
    execution_audit_cmd.add_argument(
        "--output",
        required=True,
        help="write hip-tuning-execution-audit.jsonl here",
    )
    execution_audit_cmd.add_argument(
        "--json",
        action="store_true",
        help="print the summary as JSON",
    )
    execution_audit_cmd.set_defaults(func=cmd_execution_audit)

    tuning_rollup_cmd = sub.add_parser(
        "tuning-rollup",
        help=(
            "consolidated, derived, read-only rollup of promoted.jsonl (+ "
            "execution-audit classification, if present) across multiple "
            "tune campaigns -- not a cache merge; see "
            "tools/bigcherry/tuning/rollup.py for why a merged binary "
            "replay cache is the wrong packaging abstraction"
        ),
    )
    tuning_rollup_cmd.add_argument(
        "--campaign-dir",
        dest="campaign_dirs",
        action="append",
        required=True,
        help="a tune-campaign directory (containing promoted.jsonl and "
        "tune-campaign-receipt.json); repeat for each campaign to roll up",
    )
    tuning_rollup_cmd.add_argument(
        "--output",
        required=True,
        help="write the consolidated rollup JSONL here",
    )
    tuning_rollup_cmd.add_argument(
        "--json",
        action="store_true",
        help="print the summary as JSON",
    )
    tuning_rollup_cmd.set_defaults(func=cmd_tuning_rollup)

    project_replay_cmd = sub.add_parser(
        "project-replay",
        help=(
            "HI121 M4: filter a measurements JSONL to the rows a specific "
            "target HIP build's verified producer capabilities can safely "
            "reuse -- offline only, does not touch replay.py's own reader/"
            "writer or the production C++ resolver"
        ),
    )
    project_replay_cmd.add_argument("measurements", help="source measurements JSONL")
    project_replay_cmd.add_argument(
        "--dispatch-db",
        required=True,
        help="dispatch_db carrying the source build's "
        "verified producer_capabilities attestation",
    )
    project_replay_cmd.add_argument(
        "--source-build-id",
        required=True,
        type=int,
        help="build_id (in --dispatch-db) the measurements were produced by",
    )
    project_replay_cmd.add_argument(
        "--source-manifest",
        required=True,
        help="hip-autotune-manifest.json the source build was produced against "
        "(used to verify candidate-implementation equivalence against the target)",
    )
    project_replay_cmd.add_argument(
        "--target-manifest",
        required=True,
        help="hip-autotune-manifest.json for the target build",
    )
    project_replay_cmd.add_argument(
        "--vendor-root",
        required=True,
        help="materialized llama.cpp source root for the TARGET build "
        "(its own producer_capabilities declaration is read from here)",
    )
    project_replay_cmd.add_argument(
        "--output", required=True, help="projected measurements JSONL to write"
    )
    project_replay_cmd.add_argument(
        "--json", action="store_true", help="machine-readable summary"
    )
    project_replay_cmd.set_defaults(func=cmd_project_replay)

    # RE21/RE23: `build` is the multi-lane planner/runner (RE18) and nothing
    # else -- a canonical-v2 interface only, never a translation layer for
    # the retired mutable-checkout recipe model (--recipe/--groups/--states/
    # --variant-set/--force/--target selected compat recipes and mutated
    # patch-selection axes on one shared checkout; canonical v2 sources
    # instead name exact patch sets directly, each build isolated by
    # content-addressed identity). Any such flag is simply not defined on
    # this parser, so argparse itself rejects it with exit 2 ("unrecognized
    # arguments") -- fail closed, never silent routing anywhere.
    # --inventory/--winners DO translate (they distribute to whichever
    # standard lanes declare that need, per Build.needs), since they are
    # canonical v2 concepts (CampaignLaneExecutionSpec.inputs), not legacy
    # ones. The `legacy-build` compatibility/diagnostic command that used
    # to exist alongside this was deleted in RE23 once the cutover's
    # objective compatibility gates (RE15's real-hardware acceptance chain,
    # both platform suites, RE24's adversarial matrix) were all satisfied.
    new_build_cmd = sub.add_parser(
        "build",
        help="build via the multi-lane campaign engine (canonical v2 identities only)",
    )
    new_build_cmd.add_argument("--llama-root", default=None)
    new_build_cmd.add_argument("--source", default="bigcherry")
    new_build_cmd.add_argument(
        "--profile",
        default=None,
        help="named campaign profile from config/recipes.toml's [campaign.<name>] "
        "(e.g. 'standard')",
    )
    new_build_cmd.add_argument(
        "--lane",
        action="append",
        default=None,
        metavar="SOURCE:BUILD:PLATFORM",
        help="explicit lane selector (repeatable); alternative to --profile, "
        "not combinable with it",
    )
    new_build_cmd.add_argument(
        "--all",
        action="store_true",
        help="build the canonical standard profile -- shorthand for --profile standard",
    )
    new_build_cmd.add_argument(
        "--arch",
        default=None,
        help="comma-separated architectures, overriding each lane's "
        "platform.targets (must be a non-empty subset)",
    )
    new_build_cmd.add_argument(
        "--inventory",
        default=None,
        help="signature inventory JSON, distributed to any planned lane "
        'whose build declares needs = ["inventory", ...]',
    )
    new_build_cmd.add_argument(
        "--winners",
        default=None,
        help="promoted-winners JSONL, distributed to any planned lane whose "
        'build declares needs including "promoted-winners"',
    )
    new_build_cmd.add_argument(
        "--model",
        default=None,
        help="gguf model path -- if given, every planned lane runs a real "
        "runtime-smoke validation against it",
    )
    new_build_cmd.add_argument(
        "--hip-visible-devices",
        default="0",
        help="only meaningful together with --model",
    )
    new_build_cmd.add_argument(
        "--binary-relative-path",
        default=None,
        help="which binary each planned lane builds/publishes as its "
        "primary artifact (default: the engine's [build] binary in engine.toml) "
        "primary artifact, e.g. 'bin/llama-server' for a real "
        "production/deployment build -- matches campaign-build's own "
        "flag of the same name (re14_real_run.py); every lane in the "
        "request gets the same value, there is no per-lane override",
    )
    new_build_cmd.add_argument("--build-scope", choices=("runtime", "converter"), default="runtime",
                               help="converter: build only native Radiance conversion targets")
    new_build_cmd.add_argument("--converter-plugin", action="append", default=[],
                               help="exact native plugin kind/target, repeatable (converter scope only)")
    new_build_cmd.add_argument("--c-compiler", default=None)
    new_build_cmd.add_argument("--cxx-compiler", default=None)
    new_build_cmd.add_argument("--run-id", default=None)
    new_build_cmd.add_argument(
        "--experiment",
        default=None,
        help="name of a [experiment.<name>] entry in config/recipes.toml (an exact "
        "extra patch list) -- for benching one experimental patch in "
        "isolation against the source's normal patch-set, e.g. "
        "'--source bigcherry-tuning --experiment rd19-only'",
    )
    new_build_cmd.set_defaults(func=cmd_build_new)

    # HI130: the full record->tune->correctness->promote->replay pipeline
    # as one command -- see tuning/workflow.py for the actual orchestration.
    tune_campaign_cmd = sub.add_parser(
        "tune-campaign",
        help="run the full record->tune->correctness->promote->replay pipeline as one command",
    )
    tune_campaign_cmd.add_argument("--llama-root", default=None)
    tune_campaign_cmd.add_argument("--source", default="bigcherry")
    tune_campaign_cmd.add_argument("--platform", required=True, help="e.g. linux-multi")
    tune_campaign_cmd.add_argument("--model", required=True, help="gguf model path")
    tune_campaign_cmd.add_argument(
        "--devices", required=True, help="HIP_VISIBLE_DEVICES value, e.g. '0,1'"
    )
    tune_campaign_cmd.add_argument(
        "--runtime-profile",
        required=True,
        help="named profile from config/recipes.toml's [runtime-profile.<name>] "
        "(e.g. 'production-dual-xtx', 'production-safe-single')",
    )
    tune_campaign_cmd.add_argument(
        "--workdir", default=None, help="defaults to work_root/tune-campaigns/<run_id>"
    )
    tune_campaign_cmd.add_argument("--run-id", default=None)
    tune_campaign_cmd.add_argument("--tune-screen-samples", type=int, default=3)
    tune_campaign_cmd.add_argument("--tune-final-samples", type=int, default=15)
    tune_campaign_cmd.add_argument("--correctness-seeds", default="1,2,3")
    tune_campaign_cmd.add_argument("--q", type=float, default=0.05)
    tune_campaign_cmd.add_argument("--threshold-pct", type=float, default=1.0)
    tune_campaign_cmd.add_argument("--resamples", type=int, default=10_000)
    tune_campaign_cmd.add_argument(
        "--json",
        action="store_true",
        help="print the WorkflowReceipt as JSON to stdout",
    )
    tune_campaign_cmd.set_defaults(func=cmd_tune_campaign)

    runtime_matrix_cmd = sub.add_parser(
        "runtime-matrix",
        help=(
            "RHA06: resolve and optionally run a declarative model/GPU runtime "
            "matrix through configured existing worker commands"
        ),
    )
    runtime_matrix_cmd.add_argument(
        "--config", required=True, help="matrix JSON document"
    )
    runtime_matrix_cmd.add_argument(
        "--output",
        required=True,
        help="directory for resolved cells, status and events",
    )
    runtime_matrix_cmd.add_argument(
        "--environment",
        default=None,
        help="host environment TOML (default: config/environment.local.toml)",
    )
    runtime_matrix_cmd.add_argument(
        "--models",
        default=None,
        help="model registry TOML (default: config/models.toml)",
    )
    runtime_matrix_cmd.add_argument(
        "--recipes",
        default=None,
        help="recipe registry TOML (default: config/recipes.toml)",
    )
    runtime_matrix_cmd.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve and write the immutable matrix without launching workers",
    )
    runtime_matrix_cmd.set_defaults(func=cmd_runtime_matrix)

    reference_ladder_cmd = sub.add_parser(
        "reference-ladder",
        help="order-rotated llama-bench comparison of named build arms (e.g. stock vs patched) over registered models",
    )
    reference_ladder_cmd.add_argument(
        "--arm", action="append", required=True, metavar="NAME=BIN_DIR",
        help="build arm; repeatable; one must be named 'stock' (the shared, cached baseline)",
    )
    reference_ladder_cmd.add_argument(
        "--model-id", action="append", required=True,
        help="config/models.toml id; repeatable; topology sets the required device count and -sm args",
    )
    reference_ladder_cmd.add_argument("--devices", required=True, help="HIP_VISIBLE_DEVICES, e.g. '0,1'")
    reference_ladder_cmd.add_argument("--output", required=True)
    reference_ladder_cmd.add_argument("--model-root", default=None, help="default: the default host's model-root")
    reference_ladder_cmd.add_argument("--cache-dir", default=None)
    reference_ladder_cmd.add_argument("--rounds-per-arm", type=int, default=3)
    reference_ladder_cmd.set_defaults(func=cmd_reference_ladder)

    # PROF01/HI132: repeatable rocprofv3-based GPU/runtime deep-profiling
    # campaign -- see profiling/workflow.py for the actual orchestration.
    # CPU call-graph profiling (perf) is reserved for HI133.
    profile_campaign_cmd = sub.add_parser(
        "profile-campaign",
        help="run a repeatable rocprofv3-based deep-profiling campaign "
        "(GPU/runtime; CPU call-graph via perf is a separate future item)",
    )
    profile_campaign_cmd.add_argument("--llama-root", default=None)
    profile_campaign_cmd.add_argument("--source", default="bigcherry-tuning")
    profile_campaign_cmd.add_argument(
        "--build",
        default="control",
        dest="build",
        help="build name from the selected source (default 'control')",
    )
    profile_campaign_cmd.add_argument(
        "--platform", required=True, help="e.g. linux-multi"
    )
    profile_campaign_cmd.add_argument("--model", required=True, help="gguf model path")
    profile_campaign_cmd.add_argument(
        "--devices", required=True, help="HIP_VISIBLE_DEVICES value, e.g. '0,1'"
    )
    profile_campaign_cmd.add_argument(
        "--runtime-profile",
        required=True,
        help="named profile from config/recipes.toml's [runtime-profile.<name>]",
    )
    profile_campaign_cmd.add_argument(
        "--workload", default="default", help="free-text label for the report/receipt"
    )
    profile_campaign_cmd.add_argument(
        "--experiment",
        default=None,
        help="named [experiment.<name>] patch set from config/recipes.toml "
        "(e.g. 'rd33-only') to build with, in addition to the lane's own patches",
    )
    profile_campaign_cmd.add_argument(
        "--workdir",
        default=None,
        help="defaults to work_root/profile-campaigns/<run_id>",
    )
    profile_campaign_cmd.add_argument("--run-id", default=None)
    profile_campaign_cmd.add_argument(
        "--control-reps",
        type=int,
        default=10,
        help="unprofiled reps per control block (default 10, matching this "
        "project's own measured noise floor -- see HI132)",
    )
    profile_campaign_cmd.add_argument(
        "--profile-passes",
        type=int,
        default=2,
        help="number of rocprofv3 GPU passes (default 2, checks pass-to-pass "
        "reproducibility rather than statistical power)",
    )
    profile_campaign_cmd.add_argument(
        "--json", action="store_true", help="print the ProfileReport as JSON to stdout"
    )
    profile_campaign_cmd.set_defaults(func=cmd_profile_campaign)

    from ..tuning import schema as _schema

    generate = sub.add_parser(
        "generate", help="generate the candidate catalog and its artifacts"
    )
    generate.add_argument(
        "--variant-set", default="inventory", choices=_schema.VARIANT_SETS
    )
    generate.add_argument(
        "--arch",
        default="all",
        help="comma-separated architectures or group names "
        f"({', '.join(sorted(_schema.ARCHITECTURE_GROUPS))})",
    )
    generate.add_argument(
        "--inventory",
        default=None,
        help="inventory JSON from a record-mode run (required for workload-max)",
    )
    generate.add_argument(
        "--winners",
        default=None,
        help="measurements JSONL from a tuning run (required for replay-slim)",
    )
    generate.add_argument(
        "--generated-root",
        default=None,
        help="build-local directory for generated compile inputs",
    )
    generate.add_argument("--dry-run", action="store_true")
    generate.add_argument(
        "--force", action="store_true", help="generate even against an unpatched tree"
    )
    generate.set_defaults(func=cmd_generate)

    # MRC04: platform view of native calibration TOML or generic v1 JSON store.
    calibration = sub.add_parser("calibration", help="inspect/validate calibration records (read-only)")
    cal_sub = calibration.add_subparsers(dest="calibration_action", required=True)
    for action in ("list", "show", "validate"):
        command = cal_sub.add_parser(action, help=f"{action} calibration evidence")
        command.add_argument("--store", type=Path, help="native TOML cache or v1 JSON store directory")
        if action == "show":
            command.add_argument("--kind", required=True)
            command.add_argument("--key", required=True)
        command.set_defaults(func=cmd_calibration)

    status = sub.add_parser("status", help="show checkout, release and native feature states")
    status.add_argument("--run-dir", type=Path, help="observed native owner run directory")
    status.add_argument("--strict-production-features", action="store_true",
                        help="nonzero exit when a production-required feature is inactive")
    status.set_defaults(func=cmd_status)

    experiment_cmd = sub.add_parser(
        "experiment-contract",
        help="Experiment Contract validate/list/plan/run/report (EC01-EC11) -- "
        "not to be confused with `experiment`, HI47's managed bundle runner",
    )
    experiment_sub = experiment_cmd.add_subparsers(
        dest="experiment_command", required=True
    )

    def _add_contracts_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--contracts",
            default=None,
            help="path to the contract registry TOML (default: config/experiment-contracts.toml)",
        )

    def _add_lane_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--config",
            default=None,
            help="path to recipes.toml (default: config/recipes.toml)",
        )
        p.add_argument(
            "--source",
            required=True,
            help="config.Source name to expand the contract against",
        )
        p.add_argument("--build", required=True, help="config.Build name")
        p.add_argument("--platform", required=True, help="config.Platform name")

    experiment_validate = experiment_sub.add_parser(
        "validate",
        help="schema-check a contract (or every contract) without running anything",
    )
    _add_contracts_arg(experiment_validate)
    experiment_validate.add_argument("contract_id", nargs="?", default=None)
    experiment_validate.set_defaults(func=cmd_experiment_validate)

    experiment_list = experiment_sub.add_parser(
        "list", help="list every registered contract"
    )
    _add_contracts_arg(experiment_list)
    experiment_list.set_defaults(func=cmd_experiment_list)

    experiment_plan = experiment_sub.add_parser(
        "plan", help="show the campaign lanes a contract would expand into (dry-run)"
    )
    _add_contracts_arg(experiment_plan)
    _add_lane_args(experiment_plan)
    experiment_plan.add_argument("contract_id")
    experiment_plan.set_defaults(func=cmd_experiment_plan)

    experiment_run = experiment_sub.add_parser(
        "run", help="execute a contract's full lane set through run_campaign()"
    )
    _add_contracts_arg(experiment_run)
    _add_lane_args(experiment_run)
    experiment_run.add_argument("contract_id")
    experiment_run.set_defaults(func=cmd_experiment_run)

    experiment_report = experiment_sub.add_parser(
        "report", help="render a contract's report from a stored evidence JSON file"
    )
    _add_contracts_arg(experiment_report)
    experiment_report.add_argument("contract_id")
    experiment_report.add_argument(
        "--evidence-file",
        required=True,
        help="JSON with correctness_gate/aggregated_effects/generalisation_result "
        "(and optionally promotion_gate) keys",
    )
    experiment_report.set_defaults(func=cmd_experiment_report)

    from . import gfxoff_cmd
    gfxoff_cmd.register(sub)

    doctor_cmd = sub.add_parser(
        "doctor", help="audit migration assumptions and identity inputs"
    )
    doctor_cmd.add_argument("--json", action="store_true")
    doctor_cmd.add_argument("--gfxoff-sys-root", type=Path, default=Path("/sys"))
    doctor_cmd.add_argument("--gfxoff-bdf", action="append")
    doctor_cmd.add_argument("--gfxoff-floor", type=Path)
    doctor_cmd.add_argument("--gfxoff-idle-context", action="store_true",
                            help="attest a loaded but idle HIP/KFD context on selected cards")
    doctor_cmd.set_defaults(func=cmd_doctor)

    tune_journal_cmd = sub.add_parser(
        "tune-journal", help="crash-safe tuning journal status/compaction (HI48)"
    )
    tune_journal_cmd.set_defaults(
        func=lambda args: _tune_journal_main(args.tune_journal_args)
    )
    tune_journal_cmd.add_argument("tune_journal_args", nargs=argparse.REMAINDER)

    tune_promote_cmd = sub.add_parser(
        "tune-promote",
        help="apply experiment-wide BH promotion to fresh-confirmation evidence (HI34)",
    )
    tune_promote_cmd.add_argument("measurements")
    tune_promote_cmd.add_argument("--output", required=True)
    tune_promote_cmd.add_argument(
        "--dispatch-db",
        required=True,
        help="dispatch database (schema 6+) this measurements file was ingested "
        "into, e.g. via `bigcherry inventory tuning` -- required so a "
        "non-native winner's CPU-reference correctness evidence (HI67) "
        "can be checked as a hard AND with the statistical promotion "
        "criteria",
    )
    tune_promote_cmd.add_argument("--q", type=float, default=0.05)
    tune_promote_cmd.add_argument("--threshold-pct", type=float, default=1.0)
    tune_promote_cmd.add_argument("--resamples", type=int, default=10_000)
    tune_promote_cmd.set_defaults(
        func=lambda args: _tune_promote_main(
            [
                args.measurements,
                "--output",
                args.output,
                "--dispatch-db",
                args.dispatch_db,
                "--q",
                str(args.q),
                "--threshold-pct",
                str(args.threshold_pct),
                "--resamples",
                str(args.resamples),
            ]
        )
    )

    tune_null_fdr_cmd = sub.add_parser(
        "tune-null-fdr",
        help="deterministic global-null BH simulation, for auditing the promotion gate",
    )
    tune_null_fdr_cmd.add_argument("--output", required=True)
    tune_null_fdr_cmd.add_argument("--experiments", type=int, default=5000)
    tune_null_fdr_cmd.add_argument("--hypotheses", type=int, required=True)
    tune_null_fdr_cmd.add_argument("--q", type=float, default=0.05)
    tune_null_fdr_cmd.add_argument("--seed", type=int, required=True)
    tune_null_fdr_cmd.set_defaults(
        func=lambda args: _tune_null_fdr_main(
            [
                "--output",
                args.output,
                "--experiments",
                str(args.experiments),
                "--hypotheses",
                str(args.hypotheses),
                "--q",
                str(args.q),
                "--seed",
                str(args.seed),
            ]
        )
    )

    experiment_cmd = sub.add_parser(
        "experiment", help="managed experiment bundle: run or validate (HI47)"
    )
    experiment_cmd.set_defaults(
        func=lambda args: _experiment_main(args.experiment_args)
    )
    experiment_cmd.add_argument("experiment_args", nargs=argparse.REMAINDER)

    # RE14: the new, content-addressed, isolated-worktree campaign path,
    # registered as a real subcommand rather than remaining only a
    # standalone script -- not yet the default execution path (that flip
    # is RE14 step 7, gated on further negative-case coverage). Legacy
    # `build` above is completely untouched by this and remains the normal
    # path until that flip happens.
    campaign_build_cmd = sub.add_parser(
        "campaign-build",
        help="RE14: build via the new isolated/content-addressed campaign "
        "path (not yet the default -- see `build` for the normal path)",
    )
    campaign_build_cmd.set_defaults(
        func=lambda args: _campaign_build_main(args.campaign_build_args)
    )
    campaign_build_cmd.add_argument("campaign_build_args", nargs=argparse.REMAINDER)

    from ..analysis import compare_tunes as _compare_tunes

    compare = sub.add_parser(
        "compare-tunes", help="compare two current tuning runs by signature"
    )
    compare.add_argument("before")
    compare.add_argument("after")
    compare.add_argument(
        "--record", default=None, help="record JSONL for call-weighted impact"
    )
    compare.add_argument("--output", default=None, help="JSON report path")

    def _run_compare(args):
        try:
            result = _compare_tunes.compare(
                Path(args.before),
                Path(args.after),
                record=Path(args.record) if args.record else None,
            )
        except (OSError, ValueError, _compare_tunes.CompareError) as exc:
            print(f"invalid: {exc}", file=sys.stderr)
            return 1
        rendered = json.dumps(result, indent=2, sort_keys=True)
        if args.output:
            Path(args.output).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0

    compare.set_defaults(func=_run_compare)

    ab = sub.add_parser(
        "ab-benchmark",
        help="paired, interleaved native-versus-replay end-to-end benchmark",
    )
    ab.add_argument(
        "--inspect-build",
        help="read-only compiler/diagnostic inventory; no hardware execution",
    )
    ab.add_argument(
        "--server-config",
        help="local JSON configuration for balanced server-bench capture; no performance admission",
    )
    ab.add_argument("--cache")
    ab.add_argument("--output")
    ab.add_argument("--pairs", type=int, default=3)
    ab.add_argument("--schedule-seed", type=int, default=0)
    ab.add_argument("--structured", action="store_true")
    ab.add_argument("--practical-threshold-pct", type=float, default=1.0)
    ab.add_argument("--decision-grade", action="store_true")
    ab.add_argument("--settle-seconds", type=float, default=20.0)
    ab.add_argument("--cwd", default=None)
    ab.add_argument("--metric", action="append", default=[])
    ab.add_argument("--lower-is-better", action="append", default=[])
    ab.add_argument("--stock-binary", default=None)
    ab.add_argument("--stock-cmake-cache", default=None)
    ab.add_argument("--patched-cmake-cache", default=None)
    ab.add_argument("command", nargs=argparse.REMAINDER)
    # nargs=argparse.REMAINDER does not reliably gobble option-like tokens
    # when nested under a parent parser that itself has optionals (a real,
    # longstanding CPython argparse limitation, confirmed live: `bigcherry
    # completion-bench --server-url ...` was rejected by the OUTER parser
    # before even reaching this subparser). Compose via `parents=` instead
    # -- reuses server_completion's own flag definitions directly, so the
    # two can never drift apart, and normal argparse validation/--help work.
    from ..bench.server_completion import _build_parser as _completion_bench_parser

    completion_bench = sub.add_parser(
        "completion-bench",
        parents=[_completion_bench_parser()],
        help=(
            "repeated-completion MTP speculative-decode benchmark against "
            "an already-running llama-server (see bigcherry/bench/server_completion.py)"
        ),
    )

    def _completion_bench_main(args: argparse.Namespace) -> int:
        from ..bench import server_completion

        return server_completion.run_from_namespace(args)

    completion_bench.set_defaults(func=_completion_bench_main)

    from ..bench.stream_bench import build_parser as _stream_bench_parser

    stream_bench = sub.add_parser(
        "stream-bench",
        parents=[_stream_bench_parser(add_help=False)],
        help=(
            "N concurrent streaming completions against an already-running OpenAI-compatible server: "
            "aggregate and per-stream tokens/s, TTFT and inter-token latency (see bigcherry/bench/stream_bench.py)"
        ),
    )

    def _stream_bench_main(args: argparse.Namespace) -> int:
        from ..bench import stream_bench as stream_bench_module

        return stream_bench_module.run_from_namespace(args)

    stream_bench.set_defaults(func=_stream_bench_main)

    from ..bench.accept_bench import build_parser as _accept_bench_parser

    accept_bench = sub.add_parser(
        "accept-bench",
        parents=[_accept_bench_parser(add_help=False)],
        help=(
            "draft acceptance by prompt kind (RAD23's five prompts, temperature 0) against an already-running "
            "radiance server, with prompt and text digests (see bigcherry/bench/accept_bench.py)"
        ),
    )

    def _accept_bench_main(args: argparse.Namespace) -> int:
        from ..bench import accept_bench as accept_bench_module

        return accept_bench_module.run_from_namespace(args)

    accept_bench.set_defaults(func=_accept_bench_main)

    from .workspace_cmds import register as _register_workspace

    _register_workspace(sub)

    from .power_cmds import register as _register_power

    _register_power(sub)
    from .ai_probe_cmds import register as _register_ai_probe

    _register_ai_probe(sub)

    from .layout_cmds import register as _register_layout

    _register_layout(sub)

    from .host_check import register as _register_host_check

    _register_host_check(sub)

    ab.set_defaults(
        func=lambda args: _ab_benchmark_main(
            [
                *(
                    ["--inspect-build", args.inspect_build]
                    if args.inspect_build
                    else []
                ),
                *(
                    ["--server-config", args.server_config]
                    if args.server_config
                    else []
                ),
                *(["--cache", args.cache] if args.cache else []),
                *(["--output", args.output] if args.output else []),
                "--pairs",
                str(args.pairs),
                "--schedule-seed",
                str(args.schedule_seed),
                "--practical-threshold-pct",
                str(args.practical_threshold_pct),
                *(["--structured"] if args.structured else []),
                *(["--decision-grade"] if args.decision_grade else []),
                "--settle-seconds",
                str(args.settle_seconds),
                *(["--cwd", args.cwd] if args.cwd else []),
                *(item for spec in args.metric for item in ["--metric", spec]),
                *(
                    item
                    for name in args.lower_is_better
                    for item in ["--lower-is-better", name]
                ),
                *(["--stock-binary", args.stock_binary] if args.stock_binary else []),
                *(
                    ["--stock-cmake-cache", args.stock_cmake_cache]
                    if args.stock_cmake_cache
                    else []
                ),
                *(
                    ["--patched-cmake-cache", args.patched_cmake_cache]
                    if args.patched_cmake_cache
                    else []
                ),
                *(["--", *args.command] if args.command else []),
            ]
        )
    )

    validate_release_cmd = sub.add_parser(
        "probe-release",
        help="probe patch compatibility against a ref in an isolated checkout (HI46)",
    )
    validate_release_cmd.add_argument("--run-id", required=True)
    validate_release_cmd.add_argument("--staging-root", default=None)
    validate_release_cmd.add_argument("--ref", default="master")
    validate_release_cmd.add_argument(
        "--source",
        required=True,
        help="canonical v2 [source.*] name (e.g. 'bigcherry')",
    )
    validate_release_cmd.add_argument(
        "--platform",
        required=True,
        help="canonical v2 [platform.*] name (e.g. 'linux-multi')",
    )
    validate_release_cmd.add_argument(
        "--build",
        action="append",
        required=True,
        dest="builds",
        help="canonical v2 [build.*] name to run -- repeat for multiple",
    )
    validate_release_cmd.add_argument("--inventory", default=None)
    validate_release_cmd.set_defaults(
        func=lambda args: _validate_release_main(
            [
                "--run-id",
                args.run_id,
                "--ref",
                args.ref,
                "--source",
                args.source,
                "--platform",
                args.platform,
                *sum((["--build", b] for b in args.builds), []),
                *(["--inventory", args.inventory] if args.inventory else []),
                *(["--staging-root", args.staging_root] if args.staging_root else []),
            ]
        )
    )

    validate_ref_cmd = sub.add_parser(
        "validate-ref",
        help="alias for the isolated patch/build compatibility probe (HI46)",
    )
    validate_ref_cmd.add_argument("--run-id", required=True)
    validate_ref_cmd.add_argument("--staging-root", default=None)
    validate_ref_cmd.add_argument("--ref", default="master")
    validate_ref_cmd.add_argument(
        "--source",
        required=True,
        help="canonical v2 [source.*] name (e.g. 'bigcherry')",
    )
    validate_ref_cmd.add_argument(
        "--platform",
        required=True,
        help="canonical v2 [platform.*] name (e.g. 'linux-multi')",
    )
    validate_ref_cmd.add_argument(
        "--build",
        action="append",
        required=True,
        dest="builds",
        help="canonical v2 [build.*] name to run -- repeat for multiple",
    )
    validate_ref_cmd.add_argument("--inventory", default=None)
    validate_ref_cmd.add_argument("--promoted-winners", default=None)
    validate_ref_cmd.set_defaults(
        func=lambda args: _validate_release_main(
            [
                "--run-id",
                args.run_id,
                "--ref",
                args.ref,
                "--source",
                args.source,
                "--platform",
                args.platform,
                *sum((["--build", b] for b in args.builds), []),
                *(["--inventory", args.inventory] if args.inventory else []),
                *(
                    ["--promoted-winners", args.promoted_winners]
                    if args.promoted_winners
                    else []
                ),
                *(["--staging-root", args.staging_root] if args.staging_root else []),
            ]
        )
    )

    rank_replay_cmd = sub.add_parser(
        "rank-replay",
        help="report/replay ranking-policy decisions recorded in a measurements file (HI50)",
    )
    rank_replay_cmd.add_argument("measurements")
    rank_replay_cmd.add_argument(
        "--dispatch", help="full per-policy candidate detail for one dispatch"
    )
    rank_replay_cmd.add_argument(
        "--verify-parity",
        action="store_true",
        help="assert the production policy's pick matches provisional_winner",
    )
    rank_replay_cmd.add_argument(
        "--policy-module",
        help="registry name, dotted module path, or .py file of a "
        "not-yet-installed policy to replay alongside the recorded ones",
    )
    rank_replay_cmd.add_argument("--output", help="write the JSON report here too")
    rank_replay_cmd.add_argument(
        "--json", action="store_true", help="print JSON instead of a text summary"
    )
    rank_replay_cmd.set_defaults(
        func=lambda args: _rank_replay_main(
            [
                args.measurements,
                *(["--dispatch", args.dispatch] if args.dispatch else []),
                *(["--verify-parity"] if args.verify_parity else []),
                *(
                    ["--policy-module", args.policy_module]
                    if args.policy_module
                    else []
                ),
                *(["--output", args.output] if args.output else []),
                *(["--json"] if args.json else []),
            ]
        )
    )

    resource = sub.add_parser(
        "resource-report", help="parse and policy-check a compiler resource stream"
    )
    resource.add_argument("raw")
    resource.add_argument("--symbol-map", required=True)
    resource.add_argument("--output", required=True)
    resource.add_argument("--compiler-family", default="clang")
    resource.add_argument("--compiler-major", type=int, required=True)
    resource.add_argument("--compiler-version", required=True)
    resource.add_argument("--architecture", required=True)
    resource.add_argument("--source-revision", required=True)
    resource.add_argument("--manifest-hash", required=True)
    resource.add_argument("--reject-lds-gt", type=int, default=None)
    resource.add_argument("--warn-occupancy-lt", type=float, default=None)
    resource.set_defaults(
        func=lambda args: _resource_report_main(
            [
                args.raw,
                "--symbol-map",
                args.symbol_map,
                "--output",
                args.output,
                "--compiler-family",
                args.compiler_family,
                "--compiler-major",
                str(args.compiler_major),
                "--compiler-version",
                args.compiler_version,
                "--architecture",
                args.architecture,
                "--source-revision",
                args.source_revision,
                "--manifest-hash",
                args.manifest_hash,
                *(
                    ["--reject-lds-gt", str(args.reject_lds_gt)]
                    if args.reject_lds_gt is not None
                    else []
                ),
                *(
                    ["--warn-occupancy-lt", str(args.warn_occupancy_lt)]
                    if args.warn_occupancy_lt is not None
                    else []
                ),
            ]
        )
    )

    binsize = sub.add_parser(
        "candidate-binary-size",
        help="per-candidate device .text size from a built HIP library",
    )
    binsize.add_argument("library")
    binsize.add_argument("--manifest", required=True)
    binsize.add_argument("--output", required=True)
    binsize.add_argument("--workdir", default=None)
    binsize.add_argument("--symbol-map-dir", default=None)
    binsize.add_argument("--objdump", default=None)
    binsize.add_argument("--readelf", default=None)
    binsize.add_argument("--allow-unresolved", action="store_true")
    binsize.set_defaults(
        func=lambda args: _candidate_binary_size_main(
            [
                args.library,
                "--manifest",
                args.manifest,
                "--output",
                args.output,
                *(["--workdir", args.workdir] if args.workdir else []),
                *(
                    ["--symbol-map-dir", args.symbol_map_dir]
                    if args.symbol_map_dir
                    else []
                ),
                *(["--objdump", args.objdump] if args.objdump else []),
                *(["--readelf", args.readelf] if args.readelf else []),
                *(["--allow-unresolved"] if args.allow_unresolved else []),
            ]
        )
    )

    from ..analysis import report as _report

    _report.build_parser(sub)

    from ..analysis import impact as _impact
    from ..analysis import kernel_fraction as _kernel_fraction

    _impact.build_parser(sub)
    _kernel_fraction.build_parser(sub)

    # Inventory: convert record JSONL → SQLite + inventory JSON, or load tuning measurements.
    inventory = sub.add_parser(
        "inventory",
        help="Convert record JSONL to inventory/DB, or load tuning measurements",
    )
    inv_sub = inventory.add_subparsers(dest="inv_subcommand")

    # Record mode: JSONL → SQLite + inventory JSON (existing behavior)
    inv_record = inv_sub.add_parser(
        "record", help="Convert record-mode JSONL to inventory + DB"
    )
    inv_record.add_argument("record", help="JSONL written by GGML_HIP_DISPATCH_DB")
    inv_record.add_argument(
        "--inventory",
        default=None,
        help="inventory JSON to write (default: alongside)",
    )
    inv_record.add_argument(
        "--database",
        default=None,
        help="SQLite database to write (default: alongside)",
    )
    inv_record.set_defaults(func=lambda args: cmd_inventory(args, subcmd="record"))

    # Tuning mode: measurements JSONL → SQLite with winners/measurements/candidates
    inv_tuning = inv_sub.add_parser(
        "tuning", help="Load tuning measurements into SQLite"
    )
    inv_tuning.add_argument(
        "measurements",
        help="JSONL written by GGML_HIP_DISPATCH_DB (the .measurements.jsonl file)",
    )
    inv_tuning.add_argument(
        "--database",
        default=None,
        help="SQLite database path (default: alongside measurements, .sqlite extension)",
    )
    inv_tuning.add_argument(
        "--manifest",
        default=None,
        help="Manifest JSON for full candidate data (artifacts/<rev>/hip-autotune-manifest.json)",
    )
    inv_tuning.add_argument(
        "--signature-source",
        action="append",
        default=[],
        help="JSONL record/replay diagnostics file containing canonical shapes; may be repeated",
    )
    # HI125 close-out step 6: opt-in C++-authoritative digest verification
    # for the manual inventory-tuning path -- omitted, this preserves
    # today's exact unverified-ingest behavior. Supplying it creates
    # HI127 winner_verification attestations, same as the campaign path.
    inv_tuning.add_argument(
        "--signature-verifier-binary",
        default=None,
        help="compiled test-backend-ops binary built with GGML_HIP_AUTOTUNE_RECORD=ON "
        "-- enables real C++ digest verification (requires --signature-verifier-vendor-root "
        "and --manifest too)",
    )
    inv_tuning.add_argument(
        "--signature-verifier-vendor-root",
        default=None,
        help="source root the signature-verifier-binary was built from",
    )
    inv_tuning.add_argument(
        "--signature-verifier-seed",
        type=int,
        default=1,
        help="test-backend-ops --seed",
    )
    inv_tuning.set_defaults(func=lambda args: cmd_inventory(args, subcmd="tuning"))

    # Hot list: rank observed signatures by estimated time contribution
    # (HI24 steps 5-6), consumed by GGML_HIP_TUNE_HOT_SIGNATURES.
    inv_hot = inv_sub.add_parser(
        "hot-list", help="Rank observed signatures by estimated time contribution"
    )
    inv_hot.add_argument("record", help="JSONL written by GGML_HIP_DISPATCH_DB")
    inv_hot.add_argument(
        "--measurements",
        default=None,
        help="a previous tune's .measurements.jsonl; upgrades the ranking "
        "from calls x est_bytes to calls x native_median_us",
    )
    inv_hot.add_argument(
        "--output", default=None, help="hot list to write (default: alongside)"
    )
    inv_hot.set_defaults(func=lambda args: cmd_inventory(args, subcmd="hot-list"))

    # Workload overlap: how much of a record's workload has a tuned winner,
    # call-weighted (HI37 Part 2). The tuned signature set comes either from
    # a measurements JSONL's winners or (HI101) from a binary v5 replay cache
    # via replay_cache.read_cache() -- the union of entry signatures, which
    # is the same hardware-agnostic semantics as the measurements path
    # (v5 entries carry no separate hardware field; it is folded into the
    # portable dispatch digest).
    inv_workload = inv_sub.add_parser(
        "workload-check",
        help="Report call-weighted signature coverage of a measurements file "
        "or a v5 replay cache against a record",
    )
    inv_workload.add_argument("record", help="JSONL written by GGML_HIP_DISPATCH_DB")
    tuned_source = inv_workload.add_mutually_exclusive_group(required=True)
    tuned_source.add_argument(
        "--measurements",
        default=None,
        help="a .measurements.jsonl file whose winners define the tuned set",
    )
    tuned_source.add_argument(
        "--cache",
        default=None,
        help="a binary v5 replay cache whose entry signatures define the tuned set",
    )
    inv_workload.set_defaults(
        func=lambda args: cmd_inventory(args, subcmd="workload-check")
    )

    # HI128: positive re-attestation of an existing winner against its
    # original measurements/manifest -- never replays load_measurements().
    inv_reattest = inv_sub.add_parser(
        "reattest",
        help="Re-verify an existing schema-8 winner against its original "
        "measurements/manifest and attest it if it genuinely passes",
    )
    inv_reattest.add_argument(
        "--database", required=True, help="schema-8 dispatch SQLite database"
    )
    inv_reattest.add_argument(
        "--source-build-id",
        type=int,
        required=True,
        help="build_id these measurements belong to",
    )
    inv_reattest.add_argument(
        "--measurements",
        required=True,
        help="the ORIGINAL measurements JSONL (not a projection)",
    )
    inv_reattest.add_argument(
        "--manifest", required=True, help="the ORIGINAL manifest for source-build-id"
    )
    inv_reattest.add_argument(
        "--signature-verifier-binary",
        required=True,
        help="compiled test-backend-ops binary built with GGML_HIP_AUTOTUNE_RECORD=ON",
    )
    inv_reattest.add_argument(
        "--signature-verifier-vendor-root",
        required=True,
        help="source root the signature-verifier-binary was built from",
    )
    inv_reattest.add_argument(
        "--signature-source",
        action="append",
        default=[],
        help="JSONL record/replay diagnostics file to recover canonical shapes "
        "for rows lacking inline canonical; may be repeated",
    )
    inv_reattest.add_argument(
        "--seed", type=int, default=1, help="test-backend-ops --seed"
    )
    inv_reattest.add_argument(
        "--dry-run",
        action="store_true",
        help="run every check (including the real hardware verifier) but write nothing",
    )
    inv_reattest.add_argument(
        "--json", action="store_true", help="machine-readable summary"
    )
    inv_reattest.set_defaults(func=cmd_reattest)

    # The subcommand's own name for cli/engine_scope.py: some subcommands reuse `command` for an argument.
    for name, subparser in sub.choices.items():
        subparser.set_defaults(subcommand=name)
    return parser


def _tune_journal_main(argv: list[str]) -> int:
    from ..tuning import journal as tune_journal

    return tune_journal.main(argv)


def _tune_promote_main(argv: list[str]) -> int:
    from ..tuning import tune_promotion

    return tune_promotion.main(argv)


def _tune_null_fdr_main(argv: list[str]) -> int:
    from ..tuning import tune_promotion

    return tune_promotion.null_fdr_main(argv)


def _experiment_main(argv: list[str]) -> int:
    from ..experiment import bundle as experiment_bundle

    return experiment_bundle.main(argv)


def _ab_benchmark_main(argv: list[str]) -> int:
    from ..campaign import benchmark as ab_benchmark

    return ab_benchmark.main(argv)


def _campaign_build_main(argv: list[str]) -> int:
    from .. import re14_real_run

    # REMAINDER captures a leading "--" (needed so the outer parser doesn't
    # try to consume flags like --upstream-repo itself) literally as part
    # of argv -- strip it before forwarding, same as ab_benchmark.main()
    # already does for its own REMAINDER-captured command.
    if argv[:1] == ["--"]:
        argv = argv[1:]
    return re14_real_run.main(argv)


def _resource_report_main(argv: list[str]) -> int:
    from ..analysis import resource_report

    return resource_report.main(argv)


def _validate_release_main(argv: list[str]) -> int:
    from .. import release_validate

    return release_validate.main(argv)


def _rank_replay_main(argv: list[str]) -> int:
    from .. import rank_replay

    return rank_replay.main(argv)


def _candidate_binary_size_main(argv: list[str]) -> int:
    from ..analysis import binary_size as candidate_binary_size

    return candidate_binary_size.main(argv)


# TR03 compatibility facades: the canonical pin handlers now live in
# bigcherry.release.pin while these names remain stable for existing callers.


def cmd_repin(args: argparse.Namespace) -> int:
    return _release_pin.cmd_repin(args)


def cmd_pin_status(args: argparse.Namespace) -> int:
    return _release_pin.cmd_pin_status(args)


def cmd_release_notes(args: argparse.Namespace) -> int:
    import sys as _sys

    from ..core import paths as _paths
    from ..release import notes as _notes

    repo_root = _paths.REPO_ROOT
    try:
        config = _notes.load_config(repo_root, args.engine)
        if args.stdout:
            _sys.stdout.write(_notes.render(repo_root, config, args.llama_tag, args.ref, args.version))
        else:
            out = _notes.write_notes(repo_root, config, args.llama_tag, args.ref, args.version)
            print(f"release-notes: wrote {out}")
            print("  `bigcherry pin-release` pins the package version in release-please-config.json and takes it through PRs")
    except _notes.ReleaseNotesError as exc:
        print(f"release-notes: {exc}", file=_sys.stderr)
        return 1
    return 0


def cmd_pin_release(args: argparse.Namespace) -> int:
    import sys as _sys

    from ..core import paths as _paths
    from ..release import pin_release as _pin_release

    evidence = args.evidence
    if evidence.startswith("@"):
        try:
            evidence = open(evidence[1:], encoding="utf-8").read()
        except OSError as exc:
            print(f"pin-release: cannot read the evidence file: {exc}", file=_sys.stderr)
            return 2
    public_summary = args.summary
    if public_summary.startswith("@"):
        try:
            public_summary = open(public_summary[1:], encoding="utf-8").read()
        except OSError as exc:
            print(f"pin-release: cannot read the summary file: {exc}", file=_sys.stderr)
            return 2
    try:
        return _pin_release.run(_paths.REPO_ROOT, args.engine, args.llama_tag, evidence, through=args.through, dry_run=args.dry_run,
                                version=args.version, bump=args.bump, yes=args.yes, public_summary=public_summary)
    except _pin_release.PinReleaseError as exc:
        print(f"pin-release: STOPPED at phase {exc.phase!r}: {exc}", file=_sys.stderr)
        print("  fix the cause and run the same command again; finished phases are skipped", file=_sys.stderr)
        return 1


def cmd_pin_triage(args: argparse.Namespace) -> int:
    from ..release import pin_triage

    try:
        report = pin_triage.run(engine=args.engine, target_ref=args.target, repair=args.repair, compose=args.compose)
    except (pin_triage.PinTriageError, OSError, ValueError) as exc:
        print(f"pin-triage: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(pin_triage.format_report(report))
    return int(not report.get("composition", {}).get("ok", True))


def cmd_pin_bump(args: argparse.Namespace) -> int:
    import json as _json
    import sys as _sys
    from pathlib import Path as _Path

    from ..core import paths as _paths
    from ..core.context import ProjectContext
    from ..core.tree_activity import TreeActivityError
    from ..release import pin_bump as _pin_bump
    from ..release.pin_bump import PinBumpStop

    report_dir = (
        _Path(args.report_dir)
        if args.report_dir
        else _pin_bump.default_report_dir(args.engine, args.target)
    )
    try:
        result = _pin_bump.run(
            engine=args.engine,
            target_ref=args.target,
            source_name=args.source,
            resume=args.resume,
            report_dir=report_dir,
            through_build=getattr(args, "through_build", False),
            experiment=getattr(args, "experiment", None),
            skip_compile=args.skip_compile,
            cpu_smoke_build=_Path(args.cpu_smoke_build) if args.cpu_smoke_build else None,
            skip_cpu_smoke=args.skip_cpu_smoke,
            accept=args.accept,
            platform_name=args.platform,
            build_name=args.build_profile,
        )
    # The `or` coalesces in this handler are legitimate (exc.run_id is None
    # until run() assigns a run_id, and target/tree are None before the first
    # phase). no-boolean-in-except's stopBy:end scans the except BODY, not
    # just the header, so it false-positives on them -- suppress inline.
    except PinBumpStop as exc:  # pi-lens-ignore: no-boolean-in-except
        envelope = _pin_bump.failure_envelope(
            exc.run_id or "unresolved",
            exc.target or {"from_ref": "?", "to_ref": args.target},
            exc.transition_commit,
            exc.tree or {"name": "local", "path": str(ProjectContext.resolve(engine=args.engine).vendor_root)},
            exc,
        )
        out = report_dir / "failure.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            _json.dumps(envelope, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            f"pin-bump: STOPPED at phase {exc.phase!r} ({exc.code}): {exc.summary}",
            file=_sys.stderr,
        )
        print(f"  failure envelope: {out}", file=_sys.stderr)
        for action in exc.recommended_actions:
            print(f"  - {action}", file=_sys.stderr)
        return 1
    except TreeActivityError as exc:
        print(f"pin-bump: TREE_IN_USE: {exc}", file=_sys.stderr)
        return 1

    if getattr(args, "through_build", False):
        print(f"pin-bump: saved lane {result.state.lane_build_dir}, resume to complete the gates")
        return 0
    print(
        f"pin-bump: PASS -- {result.state.from_ref} -> {result.state.to_ref} "
        f"({result.state.to_sha[:12]})"
    )
    if result.state.compile_status == "passed":
        print("  compile: PASS (clang++)")
    elif result.state.compile_status == "skipped":
        print("  compile: SKIPPED explicitly (--skip-compile; recorded in release notes)")
    elif "complete" in result.state.completed_phases:
        print("  compile: not recorded (this bump completed before the compile phase existed)")
    if result.state.lane_build_status == "passed":
        print(f"  lane-build: PASS ({result.state.lane_build_lane}, build_plan_id={result.state.lane_build_plan_id})")
    elif result.state.lane_build_status == "skipped-by-override":
        print(f"  lane-build: SKIPPED by --cpu-smoke-build override ({result.state.lane_build_dir})")
    if result.state.cpu_smoke_status == "passed":
        print("  cpu-smoke: PASS (RAM-only tiny model, no GPU visible)")
    elif result.state.cpu_smoke_status == "skipped":
        print("  cpu-smoke: SKIPPED explicitly (--skip-cpu-smoke; recorded in the run state)")
    if result.state.accept_status == "passed":
        print("  accept: PASS (hardware acceptance against the stored baselines; recorded in the release record)")
    outstanding = result.coverage.get("outstanding", [])
    collisions = result.coverage.get("composition_only_patch_ids", [])
    if collisions:
        print(f"  {len(collisions)} patch(es) only collide in the all-patches probe (clean over the build): "
              + ", ".join(collisions))
    if outstanding:
        print(f"pin-bump: {len(outstanding)} patch(es) outside the build need reconciliation "
              f"({report_dir / 'patch-failures.json'}):")
        for failure in outstanding:
            print(f"  {failure['patch_id']}  {failure['status']}  probe={failure['probe']}")
            for edit in failure["failed_edits"]:
                print(f"      {edit['path']}  {edit['edit_id']}  {edit['reason_code']} "
                      f"(matches {edit['actual_matches']}, expected {edit['expect_matches']})")
    test_failures = result.coverage.get("test_failures", [])
    if test_failures:
        print(f"pin-bump: {len(test_failures)} patch test(s) fail against the pristine new revision:")
        for test_id in test_failures:
            print(f"  {test_id}")
    if not outstanding and not test_failures:
        print("pin-bump: no patch failures")
    print(
        f"next: run `bigcherry --engine {args.engine} pin-status --complete --all-remotes` once every "
        "required tree has been bumped the same way"
    )
    return 0


def _legacy_main(argv: list[str] | None = None) -> int:
    _configure_output()
    parser = build_parser()
    args = parser.parse_args(argv)
    engine_scope.resolve(args, parser)
    return int(args.func(args))


def _configure_output() -> None:
    """Keep diagnostic output printable on Windows' legacy code pages.

    Reports intentionally use a few Unicode layout glyphs.  Preserve the
    console's selected encoding, but replace characters it cannot represent
    instead of allowing a diagnostic command to fail while printing it.
    Captured/test streams may not implement ``reconfigure``; those are left
    untouched.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


def main(argv: list[str] | None = None) -> int:
    """Run the existing parser/handler implementation through the new entrypoint."""
    # bc-serve reads a config from its native YAML: its children read BIGCHERRY_CONFIGS. Unset, it is the repository's
    # layouts/radiance/ folders, which a site or a run replaces by pointing it at its own files.
    import os
    from ..engine_adapters import radiance_layout
    if not os.environ.get("BIGCHERRY_CONFIGS"):
        os.environ.update(radiance_layout.bc_serve_env())
    return int(_legacy_main(argv))
