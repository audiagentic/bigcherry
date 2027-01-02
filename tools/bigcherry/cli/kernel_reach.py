"""Offline Radiance kernel reach inventory and saved trace verification."""
from dataclasses import asdict
import json
import subprocess
import sys
from pathlib import Path

from ..core.paths import REPO_ROOT
from ..engine_adapters import radiance_kernel_reach as reach
from ..engine_adapters.radiance_kernel_code import load

ROOT = REPO_ROOT / "engines/radiance"
NEEDS = ROOT / "reference/kernel_needs.json"
LAYOUTS = REPO_ROOT / "layouts/radiance"


def register(sub):
    parser = sub.add_parser("kernel-reach", help="Inspect Radiance weight formats and captured kernel selections")
    commands = parser.add_subparsers(dest="action", required=True)
    collect = commands.add_parser("collect", help="Read all configured weight directories without a GPU")
    collect.add_argument("--info", type=Path, required=True, help="rad-info executable")
    collect.add_argument("--model-root", type=Path, required=True)
    collect.add_argument("--extra-config", type=Path, action="append", default=[])
    collect.add_argument("--out", type=Path, default=NEEDS)
    trace = commands.add_parser("trace", help="Inspect saved declarations and trace symbols without a GPU")
    trace.add_argument("--layout", type=Path, required=True, help="native YAML file")
    trace.add_argument("--card", required=True)
    trace.add_argument("--rank", type=int, required=True)
    trace.add_argument("--graph", type=Path, required=True, help="saved rad-kbench graph listing")
    trace.add_argument("--trace", type=Path, required=True, help="corresponding recorder TSV")
    trace.add_argument("--library", required=True, help="plugin filename")
    check = commands.add_parser("check", help="Compare a library with recorded kernels and dense IQR formats")
    check.add_argument("--library", type=Path, required=True)
    check.add_argument("--needs", type=Path, default=NEEDS)
    check.add_argument("--card", required=True)
    check.add_argument("--llvm-bin", required=True, type=Path)
    check.add_argument("--trace", type=Path, nargs="+", required=True)
    check.add_argument("--baseline", action="store_true", help="report excess formats before pruning")
    parser.set_defaults(func=run)


def trace_report(args):
    layout = reach.read_layout(args.layout, "local")
    if args.rank not in layout.ranks_for(args.card):
        raise ValueError("rank is not on the requested card")
    library = Path(args.library).name
    if library.removesuffix(".so") not in {k.strip() for k in layout.kernels.split(",")}:
        raise ValueError("library absent from the configured search order")
    with args.graph.open(encoding="utf-8") as stream:
        bands = reach.device_bands(stream, args.rank, len(layout.ranks))
    return {"bands": [asdict(band) for band in bands if band.library == library.removesuffix(".so")],
            "observed": sorted(reach.trace_symbols([args.trace], library))}


def check_library(args):
    needs = json.loads(args.needs.read_text())
    if needs["declarations"] != reach.declaration_digest(reach.layouts(LAYOUTS)):
        raise ValueError("configured layouts changed, run kernel-reach collect")
    library = args.library.name
    groups = needs["engines"][args.card][library.removesuffix(".so")]
    dense = {encoding for group in groups for encoding in group["dense"]}
    symbols = {name[:-3] for card, name in load(str(args.library), args.llvm_bin)
               if card == args.card and name.endswith(".kd")}
    return reach.inspect_dense_iqr(symbols, reach.trace_symbols(args.trace, library), dense)


def run(args):
    try:
        if args.action == "collect":
            inputs = reach.layouts(LAYOUTS, args.extra_config)
            result = reach.collect_needs(inputs, args.info, args.model_root)
            args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        elif args.action == "trace":
            print(json.dumps(trace_report(args), indent=2))
        else:
            result = check_library(args)
            print(json.dumps(result, indent=2))
            if result["outside"] and not args.baseline:
                return 1
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        print(f"kernel-reach: {exc}", file=sys.stderr)
        return 1
    return 0
