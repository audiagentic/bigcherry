"""Offline catalogue, profile review and cross-config comparison."""

import datetime
import json
import sys
import tomllib
import zoneinfo
from pathlib import Path

from .. import serving_layouts
from ..analysis import radiance_features as features
from ..core import engines, feature_registry, feature_states, paths


def register(sub):
    parser = sub.add_parser("feature-report", help="Review Radiance capabilities without opening a GPU")
    parser.add_argument("configs", nargs="*", type=Path, help="native YAML files, in comparison order")
    parser.add_argument("--all", action="store_true", help="include every shipped and candidate config")
    parser.add_argument("--model-root", type=Path, help="inspect RAD headers below this directory")
    parser.add_argument("--container", type=Path, help="inspect one pack without a preset")
    parser.add_argument("--diff", action="store_true", help="compare two profiles by feature ID")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--snapshot", type=Path, help="show an independent MRC03 admission snapshot")
    parser.add_argument("--inventory", action="store_true", help="list BC patch and component providers")
    parser.add_argument("--run-dir", type=Path, help="read paired, verified native /diagnostics receipts")
    parser.add_argument("--page", action="store_true", help="write the generated feature page")
    parser.add_argument("--public-pages", action="store_true", help="write the generated blocks of the public fork pages")
    parser.add_argument("--check", action="store_true", help="with --public-pages: check them and write nothing")
    parser.add_argument("--release-figures", action="store_true",
                        help="write the front-page tables from the release test's result")
    parser.add_argument("--from", dest="source", type=Path, help="with --release-figures: the gate-e.sh result file; without it the kept result is used")
    parser.add_argument("--run", type=Path, help="say what one run folder's logs and metrics.prom show acted")
    parser.add_argument("--record", metavar="RELEASE", help="with --run and one config: add its proof records")
    parser.set_defaults(func=run)


def collect(args):
    recipes = engines.load(paths.REPO_ROOT, args.engine).recipes_path(paths.REPO_ROOT)
    root = recipes.parent
    files = args.configs
    if args.all:
        if files or args.container:
            raise ValueError("--all cannot be combined with individual inputs")
        files = list(serving_layouts.layout_files(paths.REPO_ROOT))
    if args.container and (files or args.model_root):
        raise ValueError("use --container alone for a pack without a config")
    profiles = []
    if args.container:
        profiles.append(features.review(args.container.name, {}, features.metadata(args.container)))
    cache = {}
    for path in files:
        config = features.read_config(path)
        meta = {}
        status = "not inspected"
        if args.model_root:
            base = args.model_root.resolve()
            pack = (base / config["model"]).resolve()
            if not pack.is_relative_to(base):
                raise ValueError(f"{path}: model outside model root")
            status = "missing"
            if pack.is_file():
                if pack not in cache:
                    cache[pack] = features.metadata(pack)
                meta = cache[pack]
                status = "metadata only"
        profile = features.review(path.stem, config, meta)
        profile["container"] = status
        profiles.append(profile)
    recipe = tomllib.loads(recipes.read_text())
    data = features.report(profiles, recipe["pinned"])
    data["recipe_version"] = recipe["pinned-version"]
    if args.inventory:
        data["inventory"] = features.inventory(args.engine, recipe)
    if args.run_dir:
        from ..bench.radiance_lab_records import tuning_report

        run = tuning_report(args.run_dir)
        run["observed"] = features.native_options(run["observed"])
        data["native_run"] = run
    if args.snapshot:
        # v1 has no config identity. Never attribute this to a profile or count
        # a positive speculative depth as proof of a particular draft method.
        states = feature_registry.require_coverage(args.engine, feature_states.read_feature_states(args.snapshot))
        data["unbound_admission"] = {
            s["feature_id"]: {**s, "interpretation": "speculative depth only" if s["feature_id"] == "mtp"
                              else "admitted setting only"} for s in states
        }
    if args.diff:
        if len(profiles) != 2:
            raise ValueError("--diff needs two profiles")
        left, right = (p["features"] for p in profiles)
        data["changes"] = {k: [left[k], right[k]] for k in left if left[k] != right[k]}
    return data


def render(data):
    if "inventory" in data:
        inventory = data["inventory"]
        print("Recipe", data["recipe_version"], data["recipe_pin"])
        for name, patch in inventory["patches"].items():
            print(name, patch["state"], "production" if patch["production_recipe"] else "outside production",
                  ", ".join(patch["features"]) or "unmapped")
        for name, component in inventory["components"].items():
            print(name, ", ".join(component["targets"]), ", ".join(component["features"]) or "unmapped")
            for key, setting in component["settings"].items():
                print(" ", key, setting["status"], setting["summary"])
        for name in inventory["unresolved_patch_references"]:
            print(name, "no active package, review replacement")
    if "native_run" in data:
        run = data["native_run"]
        print("Verified native run", run["run_id"], run["identity"])
        for flag, row in run["observed"].items():
            print(flag, ", ".join(row["features"]) or "unmapped", row["value"], row["source"])
    for fid, state in data.get("unbound_admission", {}).items():
        print("Unbound snapshot", fid, state["interpretation"], state["state"], state["reason_code"])
    if not data["profiles"]:
        for f in data["catalog"]:
            print(f"{f['feature_id']:24} {f['plan']} {f['maturity']} ({f['provider']}) "
                  f"requires={f['requires'] or 'review'} {f['controls']}  {f['trial']}")
        return
    if "changes" in data:
        print(" -> ".join(p["name"] for p in data["profiles"]))
        for p in data["profiles"]:
            print(p["name"], p["model"], p["container"], "unclassified", p["unclassified"])
        for fid, pair in data["changes"].items():
            print(fid, " -> ".join(json.dumps(row, sort_keys=True) for row in pair))
        return
    print("Offline review only. Confirm admission, dispatch and quality separately.")
    for p in data["profiles"]:
        print(p["name"], p.get("container", "metadata only"), p["metadata"].get("architecture", ""))
        if p["unclassified"]:
            print("  unclassified:", ", ".join(p["unclassified"]))
        if len(data["profiles"]) == 1:
            for fid, row in p["features"].items():
                print(f"  {fid:24} {row['state']:14} {row['reason']} {row['settings'] or ''}")
    trials = {f["feature_id"]: f["trial"] for f in data["catalog"]}
    for gap in data["gaps"]:
        fid = gap["feature_id"]
        print(f"{fid} ({gap['state']}, {len(gap['profiles'])}): {gap['reason']}. {trials[fid]}")
        if len(data["profiles"]) > 1:
            print("  " + ", ".join(gap["profiles"]))


def public_pages_command(args):
    from ..analysis import public_pages

    if not args.check:
        for name in public_pages.write():
            print(public_pages.PAGES / name)
    errors, notes = public_pages.check()
    for line in notes:
        print("note:", line)
    for line in errors:
        print("error:", line)
    return 1 if errors else 0


def release_figures_command(args):
    from ..analysis import release_figures

    if args.source is None:
        # rewrite the tables from the kept result, for example after a layout changed
        for name in release_figures.write(paths.REPO_ROOT):
            print(name)
        return 0
    # the project dates its records in Australian eastern time
    today = datetime.datetime.now(zoneinfo.ZoneInfo("Australia/Sydney")).date().isoformat()
    for name in release_figures.record(paths.REPO_ROOT, args.source, today):
        print(name)
    return 0


def write_page(args):
    from ..analysis import feature_page

    root = engines.load(paths.REPO_ROOT, args.engine).recipes_path(paths.REPO_ROOT).parent
    files = serving_layouts.packed_files(paths.REPO_ROOT)
    proofs = feature_page.read_proofs(paths.REPO_ROOT / feature_page.PROOFS)
    for page, kernels in ((feature_page.PAGE, False), (feature_page.KERNEL_PAGE, True)):
        text = feature_page.render(files, proofs, kernels=kernels)
        (paths.REPO_ROOT / page).write_text(text, encoding="utf-8")
        print(page)
    return 0


def report_run(args):
    from ..analysis import feature_page, feature_run

    if len(args.configs) > 1:
        raise ValueError("--run takes at most one config")
    config = features.read_config(args.configs[0]) if args.configs else None
    rows = feature_run.answers_for_run(args.run, config)
    for fid, row in rows.items():
        print(f"{fid:24} {row['answer']:14} {row['reason']}")
    if args.record:
        if not args.configs:
            raise ValueError("--record needs the run's config, for the model name")
        import yaml

        model = next(iter(yaml.safe_load(args.configs[0].read_text(encoding="utf-8"))["models"]))
        path = paths.REPO_ROOT / feature_page.PROOFS
        old = feature_page.read_proofs(path)
        new = feature_run.records(rows, model, args.record)
        same = {(p["feature_id"], p["model"], p["release"]) for p in new}
        old = [p for p in old if (p["feature_id"], p["model"], p["release"]) not in same]
        path.write_text(json.dumps(old + new, indent=1) + "\n",
                        encoding="utf-8")
        print("recorded in", feature_page.PROOFS, "- regenerate the page with --page")
    return 0


def run(args):
    try:
        if args.run:
            return report_run(args)
        if args.release_figures:
            return release_figures_command(args)
        if args.public_pages:
            return public_pages_command(args)
        if args.page:
            return write_page(args)
        data = collect(args)
        if args.json:
            print(json.dumps(data, indent=2, sort_keys=True))
        else:
            render(data)
    except (OSError, ImportError, TypeError, ValueError) as exc:
        print(f"feature-report: {exc}", file=sys.stderr)
        return 1
    return 0
