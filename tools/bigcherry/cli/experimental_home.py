"""Test home and row check for an experimental Radiance kernel library (KSR11)."""
import sys
from pathlib import Path

from ..engine_adapters import radiance_experimental as experimental


def register(sub):
    parser = sub.add_parser("experimental-home", help="Test one experimental Radiance kernel library (KSR11)")
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="Make a runtime home that holds the experimental library")
    prepare.add_argument("--build", type=Path, required=True)
    prepare.add_argument("--library", required=True, help="for example libr3d-exp")
    prepare.add_argument("--out", type=Path, required=True, help="empty directory outside the build")
    prepare.add_argument("--helper-card", help="the library serves a helper: also write one archs.yaml per arm")
    prepare.add_argument("--layout", type=Path, help="write before.yaml and after.yaml from this layout and print the commands that list them")
    prepare.add_argument("--model-root", type=Path, help="with --layout")
    check = commands.add_parser("check", help="Refuse a test run in which anything but the named rows changed")
    check.add_argument("--library", required=True)
    check.add_argument("--row", action="append", required=True)
    check.add_argument("--before", type=Path, action="append", required=True, help="listing(s) with the production list")
    check.add_argument("--after", type=Path, action="append", required=True, help="listing(s) with the library in front")
    check.add_argument("--new-operation", action="append", default=[], help="an operation only the library declares")
    parser.set_defaults(func=run)


def layout_cards(args):
    """Checked before the home is made, so a refused layout leaves the output folder untouched."""
    if not args.model_root:
        raise experimental.ExperimentError("--layout needs --model-root")
    return experimental.engine_cards(args.build.resolve(), args.layout, args.model_root)


def listing_commands(args, homes, cards):
    configs, environment = experimental.write_configs(args.layout, args.library, args.model_root, args.out, cards)
    lines = [f"# run both under a lease of {', '.join(cards)}; the engine declares every rank and loads nothing"]
    for arm, config in configs.items():
        lines.append(experimental.listing_command(homes.get(arm, homes.get("both")), config, args.out / f"{arm}.txt", environment))
    return lines


def check(args):
    def graphs(paths):
        result = {}
        for path in paths:
            for graph in experimental.read_graphs(path.read_text(encoding="utf-8", errors="replace")):
                if graph.rank in result:
                    raise experimental.ExperimentError(f"two listings of rank {graph.rank}")
                result[graph.rank] = graph
        return result

    before, after = graphs(args.before), graphs(args.after)
    if before.keys() != after.keys() or set(before) != set(range(next(iter(before.values())).world)):
        raise experimental.ExperimentError("one listing of every rank is needed on both sides")
    changed = 0
    for rank in sorted(before):
        changes = experimental.compare(before[rank], after[rank], args.library, args.row, args.new_operation)
        changed += len(changes)
        print(f"rank {rank}: {len(changes)} change(s)")
        for line in changes:
            print(f"  {line}")
    if not changed:
        raise experimental.ExperimentError("nothing changed: the candidate would not run")
    experimental.require_selected(after.values(), args.library, args.row)


def run(args):
    try:
        if args.action == "prepare":
            cards = layout_cards(args) if args.layout else None
            homes = experimental.prepare(args.build, args.library, args.out, args.helper_card)
            for arm, home in homes.items():
                print(experimental.describe(arm, home))
            if args.layout:
                print("\n".join(listing_commands(args, homes, cards)))
        else:
            check(args)
    except (OSError, ValueError) as exc:
        print(f"experimental-home: {exc}", file=sys.stderr)
        return 1
    return 0
