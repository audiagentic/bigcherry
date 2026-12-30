"""The pages the public Radiance forks show (RUM81): hand-written text with blocks made from layouts and records.

`docs/public/radiance/` holds the pages as the fork shows them: README.md goes to the root of a release branch, the
rest to `bigcherry/docs/`. A block `<!-- generated:NAME -->` ... `<!-- /generated -->` is written here. Which layout
stands behind which model is in public_pages.toml, which is not published: a public page never names a layout.
"""

from __future__ import annotations

import datetime
import importlib.util
import posixpath
import re
import tomllib
from pathlib import Path

import yaml

from ..core.paths import REPO_ROOT
from . import feature_page
from .radiance_catalog import CATALOG, TEXT

PAGES = Path("docs/public/radiance")
MODELS = Path(__file__).with_name("public_pages.toml")
LAYOUTS = Path("layouts/radiance")
RECORDS = Path("tools/lab/radiance/comparison_gate.jsonl")
FEATURES = "BIGCHERRY_FEATURES.md"
BLOCK = re.compile(r"(<!-- generated:(\w+) -->\n)(.*?)(<!-- /generated -->)", re.S)
# Blocks that follow the records. A new record must not turn an unrelated change red: the check only reports them.
FROM_RECORDS = ("figures", "models")
NOT_MEASURED = "Not measured yet with today's settings.\n"
FRONT_DROPPED = ("description", "variant-of", "differs", "recommended", "min-release", "power")


def models(root: Path = REPO_ROOT) -> list[dict]:
    return tomllib.loads(MODELS.read_text(encoding="utf-8"))["model"]


def _records_module(root: Path):
    spec = importlib.util.spec_from_file_location("comparison_records", root / RECORDS.with_name("comparison_records.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def layout_path(root: Path, name: str) -> Path:
    return root / LAYOUTS / "production" / f"{name}.yaml"


def record(root: Path, name: str) -> dict | None:
    """The newest passed speed record taken with the settings the layout file has today."""
    data = _records_module(root)
    key = data.layout_key(layout_path(root, name).read_bytes(),
                          lambda ref: (root / LAYOUTS / "heat" / Path(ref).name).read_bytes())
    found = [r for r in data.records(root / RECORDS)
             if r.get("check") == "speed" and r.get("passed") and r["layout"] == name and r["settings"] == key]
    return max(enumerate(found), key=lambda item: (item[1]["date"], item[0]))[1] if found else None


def measured_on(row: dict) -> str:
    day = datetime.date.fromisoformat(row["date"])
    # A comparison run records the build's hash; public_pages.toml says which hashes are releases.
    released = tomllib.loads(MODELS.read_text(encoding="utf-8")).get("builds", {}).get(row["build"], row["build"])
    build = (f"BC Radiance {released}" if re.fullmatch(r"\d+\.\d+\.\d+", released)
             else "A BC Radiance build before its release")
    return f"{build}, {day.day} {day:%B %Y}, stock power"


def figures(root: Path, model: dict) -> str | None:
    row = record(root, model["layout"])
    if row is None:
        return None
    v = row["values"]
    return (
        "| Measured | One client | Eight clients together |\n| --- | ---: | ---: |\n"
        f"| Everyday prompts, tokens a second | {v['real1_tps']:.0f} | {v['real8_tps']:.0f} |\n"
        f"| Repetitive text, tokens a second | {v['easy1_tps']:.0f} | {v['easy8_tps']:.0f} |\n"
        f"| Time for one decode step, everyday prompts | {v['real1_ms_step']:.1f} ms | {v['real8_ms_step']:.1f} ms |\n\n"
        "A new long prompt that joins four running replies gets its first token after "
        f"{v['mixed_first_s']:.1f} s.\n\n"
        f"{measured_on(row)}. One run. Tokens a second include drafting and depend on the text.\n"
    )


def _shareable(value):
    if isinstance(value, dict):
        return {k: _shareable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_shareable(v) for v in value]
    return feature_page.shareable(value)


def settings(root: Path, model: dict) -> str:
    doc = yaml.safe_load(layout_path(root, model["layout"]).read_text(encoding="utf-8"))
    (_, entry), = doc["models"].items()
    x = {k: v for k, v in doc["x-bigcherry"].items() if k not in FRONT_DROPPED}
    # bc-serve requires a description and a loopback address
    x = {"description": f"{model['title']} on {model['cards']}", **x}
    if "heat" in x.get("handoff", {}):
        x["handoff"] = {**x["handoff"], "heat": feature_page.OWN_HEAT}
    server = {"host": "127.0.0.1", "port": 8000, **{k: v for k, v in doc["server"].items() if k == "kernels"}}
    out = {"cards": doc["cards"], "server": server,
           "models": {"mymodel": {**entry, "model": "/path/to/model.rad"}}, "x-bigcherry": x}
    return "```yaml\n" + yaml.safe_dump(_shareable(out), sort_keys=False, width=110) + "```\n"


def model_file(model: dict) -> str:
    """Where to get the file the settings load. The link names a fixed revision."""
    f = model["file"]
    return (f"The model file is [{f['name']}](https://huggingface.co/{f['repo']}/blob/{f['revision']}/{f['name']}), "
            f"{f['gib']} GiB on Hugging Face, {f['by']}: {f['format']}.\n")


def features(root: Path, model: dict) -> str:
    config = feature_page.read_config(layout_path(root, model["layout"]))
    on: dict[str, list[str]] = {}
    for feature in CATALOG:
        if feature_page.settings(feature, config):
            title, what = TEXT[feature.feature_id]
            on.setdefault(feature.group, []).append(f"- **{title}**: {what}")
    return "\n".join(f"### {group}\n\n" + "\n".join(on[group]) + "\n"
                     for group in feature_page.GROUPS if group in on)


def front_table(root: Path, present: str = "") -> str | None:
    """The table of the front page. A model without a record says so, unless that would replace published figures."""
    found = [(model, record(root, model["layout"])) for model in models(root)]
    if present and any(row is None for _, row in found):
        return None
    when = sorted({measured_on(row) for _, row in found if row})
    # One caption when every row was measured on the same build and day, else each row says its own.
    own = len(when) > 1
    lines = ["| Model | Cards | One client, t/s | Eight clients together, t/s |" + (" Measured on |" if own else ""),
             "| --- | --- | ---: | ---: |" + (" --- |" if own else "")]
    for model, row in found:
        cells = [f"[{model['title']}](bigcherry/docs/models/{model['slug']}.md)", model["cards"]]
        cells += ([f"{row['values']['real1_tps']:.0f}", f"{row['values']['real8_tps']:.0f}"] if row
                  else ["not measured yet", "not measured yet"])
        if own:
            cells.append(measured_on(row) if row else "-")
        lines.append("| " + " | ".join(cells) + " |")
    caption = "Tokens a second on everyday prompts." + ("" if own or not when else f" {when[0]}.")
    return "\n".join(lines) + f"\n\n{caption}\n"


def render(root: Path = REPO_ROOT) -> dict[str, tuple[str, list[str]]]:
    """Page path -> (text with its blocks written, names of the blocks that differ). A block with no record stays."""
    by_page = {f"models/{m['slug']}.md": m for m in models(root)}
    out = {}
    for path in sorted((root / PAGES).rglob("*.md")):
        name = path.relative_to(root / PAGES).as_posix()
        changed: list[str] = []

        def write(match):
            block = match[2]
            if block == "models":
                from . import release_figures
                kept = release_figures.data(root)
                body = release_figures.fork_table(root, kept) if kept else front_table(root, match[3])
            else:
                made = {"figures": figures, "settings": settings, "features": features,
                        "file": lambda _root, model: model_file(model)}
                body = made[block](root, by_page[name])
            if body is None and block == "figures" and not match[3]:
                body = NOT_MEASURED
            if body is None or body == match[3]:
                return match[0]
            changed.append(block)
            return match[1] + body + match[4]

        out[name] = (BLOCK.sub(write, path.read_text(encoding="utf-8")), changed)
    return out


def private_names(root: Path = REPO_ROOT) -> re.Pattern:
    """Layout, plan and patch names and our paths. The private-term scan of the publisher comes on top."""
    layouts = {path.stem for path in (root / LAYOUTS).rglob("*.yaml")}
    plans = {path.stem for path in (root / "docs/planning").rglob("*.md") if re.fullmatch(r"[A-Z]+\d+", path.stem)}
    words = "|".join(sorted(map(re.escape, layouts | plans), key=len, reverse=True))
    return re.compile(rf"(?<![\w-])(?:{words})(?![\w-])|\brad\d{{4}}\b|(?<![\w.])/(?:work|home|mnt|vault)/")


def broken_links(pages: dict[str, str]) -> list[str]:
    """Relative links as they resolve in the fork: README.md at the root, everything else under bigcherry/docs/."""
    published = {("README.md" if n == "README.md" else f"bigcherry/docs/{n}"): text for n, text in pages.items()}
    # Made by the publisher or part of upstream's tree.
    known = set(published) | {f"bigcherry/docs/{FEATURES}", "bigcherry/README.md", "LICENSE", "NOTICE"}
    bad = []
    for source, text in published.items():
        targets = re.findall(r"\]\(([^)\s]+)\)", text)
        # a page names another once, whatever the section of it
        pages_named = [target.split("#")[0] for target in targets if not target.startswith("#")]
        bad += [f"{source}: {page} is linked more than once"
                for page in sorted({p for p in pages_named if pages_named.count(p) > 1})]
        for target in targets:
            if re.match(r"https?:|#|UPSTREAM_DOCS$", target):
                continue
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(source), target.split("#")[0]))
            if resolved not in known:
                bad.append(f"{source}: broken link {target}")
    return bad


def check(root: Path = REPO_ROOT) -> tuple[list[str], list[str]]:
    """(errors, notes)."""
    errors, notes = [], []
    rendered = render(root)
    for model in models(root):
        if f"models/{model['slug']}.md" not in rendered:
            errors.append(f"models/{model['slug']}.md: page missing")
        if record(root, model["layout"]) is None:
            notes.append(f"models/{model['slug']}.md: no record with today's settings; the figures need a run")
    from . import release_figures
    errors += release_figures.check(root)
    released = release_figures.data(root) is not None
    private = private_names(root)
    for name, (_, changed) in rendered.items():
        text = (root / PAGES / name).read_text(encoding="utf-8")
        for block in changed:
            command = "--release-figures" if block == "models" and released else "--public-pages"
            line = f"{name}: the {block} block is out of date; run feature-report {command}"
            (notes if block in FROM_RECORDS and not (block == "models" and released) else errors).append(line)
        errors += [f"{name}: private name {found!r}" for found in sorted(set(private.findall(text)))]
    errors += broken_links({name: (root / PAGES / name).read_text(encoding="utf-8") for name in rendered})
    return errors, notes


def write(root: Path = REPO_ROOT) -> list[str]:
    written = []
    for name, (text, changed) in render(root).items():
        if changed:
            (root / PAGES / name).write_text(text, encoding="utf-8")
            written.append(name)
    return written
