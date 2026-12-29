"""Radiance bump-run CLI."""
import os
import re
import subprocess
import sys
from pathlib import Path

from ..core import paths
from ..release import notes
from ..release.bump_run import Journal, Stop, acceptances
from ..release.bump_steps import RadianceBump


def register(sub):
    parser = sub.add_parser("bump-run", help="Qualify a reviewed Radiance port and publish through pin-release")
    parser.add_argument("target", help="upstream tag, e.g. v2.15.0")
    parser.add_argument("--old", type=Path, required=True, help="installed release directory")
    parser.add_argument("--summary", required=True, help="reviewed public Markdown summary, or @file")
    parser.add_argument("--reviewed", help="commit reviewed by the second agent, required for a live run")
    parser.add_argument("--reviewer", help="name of the agent that reviewed the port and public summary")
    parser.add_argument("--format-changed", action="store_true", help="weight or cache arithmetic changed")
    parser.add_argument("--experiment", help="reviewed bump experiment in engines/radiance/recipes.toml")
    parser.add_argument("--record-step", action="append", default=[], metavar="ITEM/NUMBER",
                        help="tick this plan step after the candidate passes the gates")
    parser.add_argument("--accept", action="append", default=[], metavar="LAYOUT/CHECK=PLAN-ID")
    parser.add_argument("--accepted-by", action="append", default=[], metavar="LAYOUT/CHECK=NAME")
    parser.add_argument("--health-checked", action="store_true", help="the lead cleared the cards after a GPU fault")
    parser.add_argument("--through", choices=("record", "gate-e"), default="gate-e")
    parser.add_argument("--dry-run", action="store_true", help="print phases, leases and reusable receipts")
    parser.set_defaults(func=run)


def run(args):
    try:
        if not re.fullmatch(r"v\d+\.\d+\.\d+", args.target):
            raise Stop("NOT_REVIEWED", "expected an upstream version tag")
        if not args.dry_run and not (args.reviewed and (args.reviewer or "").strip()):
            raise Stop("NOT_REVIEWED", "supply --reviewed COMMIT and --reviewer NAME")
        summary = Path(args.summary[1:]).read_text() if args.summary.startswith("@") else args.summary
        summary = notes.radiance_public_summary({"public_summary": summary})
        directory = paths.ARTIFACTS / "bump-run" / args.target
        workflow = RadianceBump(paths.REPO_ROOT, directory, args, summary,
                                 acceptances(args.accept, args.accepted_by))
        Journal(directory).run(workflow, dry_run=args.dry_run, through=args.through,
                               health_checked=args.health_checked)
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        message = f"bump-run {getattr(exc, 'code', 'STOP')} {exc}"
        print(message, file=sys.stderr)
        if not args.dry_run and os.environ.get("AGENT_INSTANCE"):
            try:
                subprocess.run(["agent-msg", "send", os.environ.get("BC_BUMP_LEAD", "bigcherry-1"),
                                "Radiance bump stopped", message], check=True, timeout=20)
            except (OSError, subprocess.SubprocessError) as failure:
                print(f"Could not notify lead ({failure})", file=sys.stderr)
        return 1
    return 0
