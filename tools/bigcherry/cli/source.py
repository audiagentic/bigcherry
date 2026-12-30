"""CLI presentation handlers for source lifecycle workflows."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from argparse import Namespace

from ..core import paths
from ..core.context import ProjectContext
from ..release import records as releases
from ..release import pin as pin_release
from .. import pin_transition, recipes
from ..source import audit as source_audit
from ..source import upstream
from .engine_scope import checkout_root


def _run(
    args: list[str], cwd=None, *, check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run one source CLI subprocess, preserving the legacy contract."""
    return subprocess.run(args, cwd=cwd, text=True, check=check)


# A remote git operation that fails (a gateway error, a dropped connection) is retried a few times with a growing wait:
# the hosted upstream mirror answers 5xx now and then, which must not fail a whole pull or a CI job. Local failures and
# the last attempt's failure still raise.
NETWORK_ATTEMPTS = 4
NETWORK_BACKOFF_SECONDS = 5


def _run_network(args: list[str], cwd=None) -> subprocess.CompletedProcess[str]:
    """`_run` for a git command that talks to the remote: retried on failure, the final failure raised."""
    for attempt in range(1, NETWORK_ATTEMPTS + 1):
        try:
            return _run(args, cwd=cwd)
        except subprocess.CalledProcessError as exc:
            if attempt == NETWORK_ATTEMPTS:
                raise
            wait = NETWORK_BACKOFF_SECONDS * attempt
            print(f"git {args[1] if len(args) > 1 else ''} failed (exit {exc.returncode}); retry {attempt}/{NETWORK_ATTEMPTS - 1} in {wait}s",
                  file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def cmd_audit(args: Namespace) -> int:
    root = checkout_root(args)
    if not (root / ".git").exists():
        print(
            f"audit: no {args.engine} checkout at {root}; run 'python -m bigcherry --engine {args.engine} pull' first",
            file=sys.stderr,
        )
        return 2
    report = source_audit.audit(root, engine=args.engine)
    report["strict"] = args.strict
    out = paths.artifact_dir(report["source_revision"]) / "source-audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    good = source_audit.passed(report, strict=args.strict)
    print(f"source audit of {root}")
    print(
        f"  revision {report['source_revision'][:12]}{' (dirty)' if report['source_dirty'] else ''}"
    )
    print(source_audit.format_report(report, verbose=args.verbose))
    print(f"  report: {out}")
    print("  RESULT: " + ("PASS" if good else "FAIL"))
    record = releases.record_for_checkout(root)
    record.audit = releases.summarise_audit(report, strict=args.strict)
    if not good:
        record.advance_to("broken")
    elif record.stage == "pulled":
        record.advance_to("audited")
    if not good:
        record.notes = "source audit failed: " + ", ".join(
            record.audit["failed_checks"]
        )
    elif record.notes.startswith("source audit failed:"):
        record.notes = ""
    record.save()
    return 0 if good else 1


def cmd_pull(args: Namespace) -> int:
    root = checkout_root(args)
    context = ProjectContext.resolve(engine=args.engine)
    recipes_file = context.layout.recipes
    marker_path = pin_transition.marker_path(args.engine)

    # RE48: never move the checkout over an uncommitted pin change.
    uncommitted_pin = pin_release.uncommitted_pin_change(args.engine)
    if uncommitted_pin is not None and args.ref:
        print(
            f"refusing: the pin in {recipes_file} is uncommitted "
            f"(working tree pins {uncommitted_pin!r}).",
            file=sys.stderr,
        )
        print(
            "commit the pin move (and the repin transition marker, if one "
            "was written) first, then pull -- or revert the pin change.",
            file=sys.stderr,
        )
        return 2

    # RE48: never move the checkout while a pin-transition marker exists
    # but is uncommitted (the bump's declaration commit is still missing).
    if (
        marker_path.is_file()
        and pin_transition.committed_state(marker_path) != "committed-clean"
    ):
        print(
            f"refusing: {marker_path.relative_to(paths.REPO_ROOT).as_posix()} (the pin-transition "
            "marker) is uncommitted.",
            file=sys.stderr,
        )
        print(
            f"commit it together with {recipes_file} first (see "
            "docs/reference/build/PIN_BUMP.md), then pull -- or delete it if the "
            "bump was abandoned.",
            file=sys.stderr,
        )
        return 2

    # Ref resolution order: explicit --ref, else --source's, else stay put.
    # `latest` resolves against the remote here so what gets recorded is
    # the tag that was actually built, not a moving alias.
    ref = args.ref
    source_name = getattr(args, "source", None)
    if ref is None and source_name:
        from ..core import config as campaign_config  # noqa: PLC0415

        try:
            cfg = campaign_config.load(context.layout.recipes_path(paths.REPO_ROOT))
            source = cfg.sources[source_name]
        except (campaign_config.ConfigError, KeyError) as exc:
            print(f"pull: unknown source {source_name!r}: {exc}", file=sys.stderr)
            return 2
        ref = cfg.pinned if source.ref == "pinned" else source.ref
    elif ref is None:
        # No ref and no source: the pin, never the upstream branch head (a release record for an unpinned revision
        # is noise the bump then has to clean up).
        ref = recipes.pinned(context.layout.recipes_path(paths.REPO_ROOT))
    try:
        if ref:
            resolved = upstream.resolve_ref(ref, context.upstream_url)
            if resolved != ref:
                print(f"{ref} -> {resolved}")
            ref = resolved
    except upstream.UpstreamError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if getattr(args, "mirror_only", False):
        try:
            commit = upstream.prepare_pin(context.upstream_repo, ref, context.upstream_url)
        except upstream.UpstreamError as exc:
            print(f"pull: {exc}", file=sys.stderr)
            return 1
        print(f"{args.engine} {commit} available in {context.upstream_repo}")
        return 0

    if not (root / ".git").exists():
        root.parent.mkdir(parents=True, exist_ok=True)
        print(f"cloning {context.upstream_url} -> {root}")
        depth = [] if args.full else ["--depth", "1"]
        _run_network(["git", "clone", *depth, context.upstream_url, str(root)])
        # Upstream is LF throughout. Letting git rewrite line endings in the
        # working tree would make every generated diff unreviewable.
        _run(["git", "-C", str(root), "config", "core.autocrlf", "false"])
    else:
        # A lock left by a killed git process (a prior timeout, an
        # interrupted step) blocks every ref write that touches it, silently
        # or with a hang depending on the codepath -- see upstream.py's
        # `clear_stale_locks` docstring for the incident this fixes. Not
        # calling this unconditionally elsewhere: it is only safe when we are
        # about to run the one git operation ourselves, i.e. right here.
        stale = upstream.clear_stale_locks(root)
        if stale:
            print(
                f"cleared {len(stale)} stale git lock(s) from an earlier "
                "interrupted run"
            )

        pin = recipes.pinned(context.layout.recipes_path(paths.REPO_ROOT))
        if not ref or not upstream.pinned_locally(root, ref, pin):
            print(f"fetching into {root}")
            fetch = ["git", "-C", str(root), "fetch", "--no-tags"]
            if not args.full:
                fetch += ["--depth", "1"]
            fetch += [context.upstream_url, ref or "HEAD"]
            _run_network(fetch)

    checkout_target = ref
    if ref:
        # A shallow checkout cannot reach a tag it never fetched, and plain
        # `fetch --tags` does not bring one down under a master-only refspec.
        # Fetch exactly this ref rather than making everyone unshallow.
        try:
            checkout_target = upstream.ensure_ref(
                root, ref, deepen=not args.full, remote=context.upstream_url
            )
        except upstream.UpstreamError as exc:
            print(f"could not make {ref} available: {exc}", file=sys.stderr)
            return 1
        label = ref if checkout_target == ref else f"{ref} ({checkout_target})"
        print(f"checking out {label}")
        _run(["git", "-C", str(root), "checkout", "--force", checkout_target])

    record = releases.record_for_checkout(root)
    if ref:
        warning = upstream.sync_mirror_ref(context.upstream_repo, ref, record.revision, remote=context.upstream_url)
        if warning:
            print(f"pull: WARNING {warning}", file=sys.stderr)
    # Like a repeated audit, re-pulling a revision must not demote a record
    # that already reached a later stage for it.
    if record.stage in ("pulled", "broken"):
        record.advance_to("pulled")
    record.save()
    print(
        f"at {record.revision[:12]}"
        f"{' (' + record.release_tag + ')' if record.release_tag else ''}"
    )
    return 0
