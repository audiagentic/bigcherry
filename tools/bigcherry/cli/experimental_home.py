"""Test home and row check for an experimental Radiance kernel library (KSR11)."""
import shlex
import sys
from pathlib import Path

from ..engine_adapters import radiance_experimental as experimental
from ..engine_adapters.radiance_kernel_reach import read_layout


def register(sub):
    parser = sub.add_parser("experimental-home", help="Test one experimental Radiance kernel library (KSR11)")
    commands = parser.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="Make a runtime home that holds the experimental library")
    prepare.add_argument("--build", type=Path, required=True)
    prepare.add_argument("--library", required=True, help="for example libr3d-exp")
    prepare.add_argument("--out", type=Path, required=True, help="empty directory outside the build")
    prepare.add_argument("--helper-card", help="the library serves a helper: also write one archs.yaml per arm")
    prepare.add_argument("--layout", type=Path, help="print each arm's kernel list and listing commands for this layout")
    prepare.add_argument("--model-root", type=Path, help="with --layout")
    check = commands.add_parser("check", help="Refuse a test run in which anything but the named rows changed")
    check.add_argument("--library", required=True)
    check.add_argument("--row", action="append", required=True)
    check.add_argument("--before", type=Path, action="append", required=True, help="listing per rank, production list")
    check.add_argument("--after", type=Path, action="append", required=True, help="listing per rank, library in front")
    check.add_argument("--new-operation", action="append", default=[], help="an operation only the library declares")
    parser.set_defaults(func=run)


def listing_commands(args, homes):
    layout = read_layout(args.layout, "local")
    library = args.library.removesuffix(".so")
    model = layout.model["model"]
    if args.model_root:
        model = str(args.model_root / model)
    lines = []
    for arm, kernels in (("before", layout.kernels), ("after", f"{library},{layout.kernels}")):
        home = homes.get(arm, homes.get("both")) / "radiance_home"
        lines.append(f"# {arm}: kernels: {kernels}")
        for rank, card in enumerate(layout.ranks):
            command = [f"RADIANCE_HOME={home}", str(args.build.resolve() / "bin" / "rad-kbench"), "-m", model,
                       "--kernels", kernels, "--world", str(len(layout.ranks)), "--rank", str(rank),
                       "--graph", f"{arm}-rank{rank}.txt"]
            lines.append(f"# rank {rank} on a {card}, under its lease\n" + " ".join(shlex.quote(c) for c in command))
    return lines


def check(args):
    def graphs(paths):
        result = {}
        for path in paths:
            graph = experimental.read_graph(path.read_text(encoding="utf-8", errors="replace"))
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
            homes = experimental.prepare(args.build, args.library, args.out, args.helper_card)
            for arm, home in homes.items():
                print(experimental.describe(arm, home))
            if args.layout:
                print("\n".join(listing_commands(args, homes)))
        else:
            check(args)
    except (OSError, ValueError) as exc:
        print(f"experimental-home: {exc}", file=sys.stderr)
        return 1
    return 0
