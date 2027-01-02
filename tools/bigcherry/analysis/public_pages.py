"""The pages the public Radiance forks show (RUM81): hand-written text with blocks made from layouts and results.

`docs/public/radiance/` holds the pages as the fork shows them: README.md goes to the root of a release branch, the
rest to `bigcherry/docs/`. A block `<!-- generated:NAME -->` ... `<!-- /generated -->` is written here. Which layout
stands behind which model is in public_pages.toml, which is not published: a public page never names a layout.
"""

from __future__ import annotations

import posixpath
import re
import tomllib
from pathlib import Path

import yaml

from ..core.paths import REPO_ROOT
from ..release import comparison_records
from . import feature_page, model_diagrams
from .radiance_catalog import CATALOG, TEXT

PAGES = Path("docs/public/radiance")
MODELS = Path(__file__).with_name("public_pages.toml")
LAYOUTS = Path("layouts/radiance")
COMPARISON = Path("tools/lab/radiance/comparison_gate.toml")   # data only: the settings recorded as equivalent
FEATURES = "BIGCHERRY_FEATURES.md"
# The repository's own model pages show the same drawings: each production layout and each config page that shows one.
REFERENCE = Path("docs/reference/engines/radiance/models")
BLOCK = re.compile(r"(<!-- generated:(\w+) -->\n)(.*?)(<!-- /generated -->)", re.S)
NOT_MEASURED = "Not measured yet with today's settings.\n"
FRONT_DROPPED = ("description", "variant-of", "differs", "recommended", "min-release", "power")


def models(root: Path = REPO_ROOT) -> list[dict]:
    return tomllib.loads(MODELS.read_text(encoding="utf-8"))["model"]


def layout_key(root: Path, raw: bytes, heat) -> str:
    equivalent = tomllib.loads((root / COMPARISON).read_text(encoding="utf-8")).get("equivalent", [])
    return comparison_records.layout_key(raw, heat, equivalent)


def layout_path(root: Path, name: str) -> Path:
    return root / LAYOUTS / "production" / f"{name}.yaml"


def _shareable(value):
    if isinstance(value, dict):
        return {k: _shareable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_shareable(v) for v in value]
    return feature_page.shareable(value)


def settings(root: Path, model: dict, path: Path | None = None) -> str:
    """The settings block of a model's production layout, or of the layout at `path`."""
    source = root / path if path else layout_path(root, model["layout"])
    doc = yaml.safe_load(source.read_text(encoding="utf-8"))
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


def render(root: Path = REPO_ROOT) -> dict[str, tuple[str, list[str]]]:
    """Page path -> (text with its blocks written, names of the blocks that differ)."""
    from . import release_figures, variant_pages

    by_page = {f"models/{m['slug']}.md": m for m in models(root)}
    out = {}
    whole = variant_pages.generated(root)
    for path in sorted((root / PAGES).rglob("*.md")):
        name = path.relative_to(root / PAGES).as_posix()
        if whole is not None and name.startswith("models/test/"):
            continue
        changed: list[str] = []

        def write(match):
            block = match[2]
            made = {"settings": settings, "features": features, "file": lambda _root, model: model_file(model)}
            if block == "tests":
                body = variant_pages.index(root, by_page[name])
            elif block in ("models", "figures"):
                kept = release_figures.data(root)
                body = (None if kept is None else release_figures.fork_table(root, kept) if block == "models"
                        else release_figures.model_figures(root, by_page[name], kept))
            else:
                body = made[block](root, by_page[name])
            if body is None or body == match[3]:
                return match[0]
            changed.append(block)
            return match[1] + body + match[4]

        out[name] = (BLOCK.sub(write, path.read_text(encoding="utf-8")), changed)
    for model in models(root):
        name = f"models/{model['slug']}.svg"
        drawn = model_diagrams.svg(root, model, layout_path(Path(), model["layout"]))
        path = root / PAGES / name
        current = path.read_text(encoding="utf-8") if path.exists() else None
        out[name] = (drawn, [] if drawn == current else ["diagram"])
    for name, text in (whole or {}).items():
        path = root / PAGES / name
        current = path.read_text(encoding="utf-8") if path.exists() else None
        out[name] = (text, [] if text == current else ["test layout"])
    return out


def reference_images(root: Path = REPO_ROOT) -> dict[Path, str]:
    """images/<layout>.svg of the reference model pages. A tree without those pages has none."""
    if not (root / REFERENCE).is_dir():
        return {}

    def model_key(path: Path) -> str:
        return next(iter(yaml.safe_load(path.read_text(encoding="utf-8"))["models"]))

    entries = {model_key(root / layout_path(Path(), m["layout"])): m for m in models(root)}
    production = {m["layout"] for m in entries.values()}
    out = {}
    shown = {page.stem for page in (root / REFERENCE / "configs").glob("*.md")
             if f"images/{page.stem}.svg" in page.read_text(encoding="utf-8")}
    for name in sorted(production | shown):
        found = [p for p in (root / LAYOUTS).rglob(f"{name}.yaml")]
        if found:
            out[REFERENCE / "images" / f"{name}.svg"] = model_diagrams.svg(
                root, entries[model_key(found[0])], found[0].relative_to(root), None if name in production else name)
    return out


def stale_reference_images(root: Path) -> dict[Path, str]:
    return {path: drawn for path, drawn in reference_images(root).items()
            if not (root / path).exists() or (root / path).read_text(encoding="utf-8") != drawn}


def private_names(root: Path = REPO_ROOT) -> re.Pattern:
    """Layout, plan and patch names and our paths. The private-term scan of the publisher comes on top."""
    layouts = {path.stem for path in (root / LAYOUTS).rglob("*.yaml")}
    plans = {path.stem for path in (root / "docs/planning").rglob("*.md") if re.fullmatch(r"[A-Z]+\d+", path.stem)}
    words = "|".join(sorted(map(re.escape, layouts | plans), key=len, reverse=True))
    return re.compile(rf"(?<![\w-])(?:{words})(?![\w-])|\brad\d{{4}}\b|(?<![\w.])/(?:work|home|mnt|vault)/")


def broken_links(pages: dict[str, str], known: set[str] = frozenset()) -> list[str]:
    """Relative links as they resolve in the fork: README.md at the root, everything else under bigcherry/docs/."""
    published = {("README.md" if n == "README.md" else f"bigcherry/docs/{n}"): text for n, text in pages.items()}
    # Made by the publisher or part of upstream's tree.
    known = set(published) | {f"bigcherry/docs/{n}" for n in known} | {f"bigcherry/docs/{FEATURES}",
                                                                       "bigcherry/README.md", "LICENSE", "NOTICE"}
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
    from . import release_figures, variant_pages

    errors, notes = [], []
    rendered = render(root)
    for model in models(root):
        if f"models/{model['slug']}.md" not in rendered:
            errors.append(f"models/{model['slug']}.md: page missing")
        kept = release_figures.data(root)
        if kept and kept["settings"].get(model["layout"]) != release_figures.settings_key(root, model["layout"]):
            notes.append(f"models/{model['slug']}.md: no figures with today's settings; they need a release test")
    errors += release_figures.check(root)
    errors += [f"{path.as_posix()}: the diagram is out of date; run feature-report --public-pages"
               for path in stale_reference_images(root)]
    private = private_names(root)
    whole = variant_pages.generated(root)
    if whole is not None:
        errors += [f"{path.relative_to(root / PAGES).as_posix()}: no test layout stands behind this page; "
                   "run feature-report --public-pages" for path in variant_pages.orphans(root, whole)]
    for name, (_, changed) in rendered.items():
        path = root / PAGES / name
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        for block in changed:
            command = "--release-figures" if block in ("models", "figures") else "--public-pages"
            errors.append(f"{name}: the {block} block is out of date; run feature-report {command}")
        # a link into our own source tree may name a file there; the page's words may not
        words = re.sub(re.escape(variant_pages.SOURCE) + r"[^)\s]+", "", text)
        errors += [f"{name}: private name {found!r}" for found in sorted(set(private.findall(words)))]
    errors += broken_links({name: (root / PAGES / name).read_text(encoding="utf-8")
                            for name in rendered if name.endswith(".md")}, known={n for n in rendered if n.endswith(".svg")}
                            | {p.relative_to(root / PAGES).as_posix() for p in (root / PAGES).rglob("*.svg")})
    return errors, notes


def write(root: Path = REPO_ROOT) -> list[str]:
    """Write what is stale. -> the files written, from the root."""
    from . import variant_pages

    written = []
    whole = variant_pages.generated(root)
    for path in variant_pages.orphans(root, whole) if whole is not None else []:
        path.unlink()
    for name, (text, changed) in render(root).items():
        if changed:
            (root / PAGES / name).parent.mkdir(parents=True, exist_ok=True)
            (root / PAGES / name).write_text(text, encoding="utf-8")
            written.append((PAGES / name).as_posix())
    for path, drawn in stale_reference_images(root).items():
        (root / path).write_text(drawn, encoding="utf-8")
        written.append(path.as_posix())
    return written
